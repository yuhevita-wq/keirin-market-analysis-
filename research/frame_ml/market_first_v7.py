"""Market-first frame research. Development ends 2025-06-30.
Corrected final odds; cross-market probability reconciliation; no legacy skip,
no fixed ticket count or coverage quota, no evaluation of 2025 H2 or later.
Aggregate outputs only, no live bets.
"""
import json,os,sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import final_study_v5 as v5
import train_odds_v4 as v4
import train_v1 as v1

OUT=Path("research/frame_ml/output_v7_market")
OUT.mkdir(parents=True,exist_ok=True)
CUT="2025-07-01"
def save(report):
    (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
def norm(x):return v5.norm(x)
def log(x):return np.log(np.maximum(x,1e-12))
def entropy(x):return -(x*log(x)).sum(1)
def rank(x):return np.argsort(np.argsort(-x,axis=1,kind="stable"),axis=1,kind="stable")/(x.shape[1]-1)
def aggregate_detail(p,idx,n):
    sums=v1.agg(p,idx,n)
    maxes=np.stack([p[:,idx==i].max(1) for i in range(n)],1)
    sq=v1.agg(p*p,idx,n)
    return sums,maxes/np.maximum(sums,1e-12),sq/np.maximum(sums*sums,1e-12)
def own_forecasts(rows,books):
    result={1:[],2:[]}
    for start,end in [("2023-01-01","2024-01-01"),("2024-01-01","2025-01-01"),("2025-01-01",CUT)]:
        train=[r for r in rows if r["day"]<start]
        target=sorted([r for r in rows if start<=r["day"]<end and r["rid"] in books],key=lambda r:(r["day"],r["rid"]))
        assert len(train)>=300 and len(target)>=200
        car=v5.fit_base(train,target,0)
        for k in (1,2):
            direct=v5.fit_base(train,target,k)
            result[k].append((target,car,direct))
    return {k:([r for rs,c,d in parts for r in rs],np.concatenate([c for rs,c,d in parts]),np.concatenate([d for rs,c,d in parts])) for k,parts in result.items()}
def build_features(rows,car,direct,books,k):
    # Four independently priced markets. Compare after removing overround,
    # but keep the original quote and overround as separate inputs.
    o={m:np.array([books[r["rid"]][m] for r in rows],float) for m in v4.MARKETS}
    mp={m:norm(1/x) for m,x in o.items()}
    frame="2wakutan" if k==1 else "2wakufuku"
    m=mp[frame];odds=o[frame];n=m.shape[1]
    pord=mp["2wakutan"];pun=mp["2wakufuku"]
    cord=mp["2shatan"];cun=mp["2shafuku"]
    if k==1:
        cp,cmax,cconc=aggregate_detail(cord,v1.O_IDX,n)
        own,omax,oconc=aggregate_detail(car,v1.O_IDX,n)
        # Unordered market lifted into ordered using the independent car
        # market's conditional direction probabilities, not a 50/50 split.
        car_ord=v1.agg(cord,v1.O_IDX,33)
        cond=car_ord/np.maximum(v1.agg(car_ord,v1.U_IDX,18)[:,v1.U_IDX],1e-12)
        other=pun[:,v1.U_IDX]*cond
        car_other=v1.agg(cun,v4.CAR_UN_IDX,18)[:,v1.U_IDX]*cond
        mult=np.bincount(v1.O_IDX,minlength=n)
    else:
        cp,cmax,cconc=aggregate_detail(cun,v4.CAR_UN_IDX,n)
        own,omax,oconc=aggregate_detail(car,v1.U_IDX[v1.O_IDX],n)
        other=v1.agg(pord,v1.U_IDX,n)
        car_other=v1.agg(v1.agg(cord,v1.O_IDX,33),v1.U_IDX,n)
        mult=np.bincount(v4.CAR_UN_IDX,minlength=n)
    base=.75*own+.25*direct
    b=lambda x:np.broadcast_to(np.asarray(x)[:,None],m.shape)
    raw=[log(m),log(odds),log(cp/m),log(other/m),log(car_other/m),
         cmax,cconc,rank(m),rank(cp),rank(other),
         log(np.maximum(mult,1))[None,:]+np.zeros_like(m),
         b(entropy(m)),b(entropy(cp)),b(entropy(other)),
         b(np.abs(cp-m).sum(1)),b(np.abs(other-m).sum(1)),
         b(m.max(1)),b(cp.max(1))]
    for key in v4.MARKETS:raw.append(b(np.log((1/o[key]).sum(1))))
    # Explicit interactions: market disagreement by price and by race certainty.
    raw += [log(cp/m)*log(m),log(other/m)*log(m),log(cp/m)*cconc,log(cp/m)*b(entropy(m))]
    Xmarket=np.stack(raw,2)
    Xfull=np.concatenate([Xmarket,np.stack([log(own/m),log(direct/m),log(base/m),
        log(base/cp),omax,oconc,rank(base),log(base/m)*log(m),
        log(base/m)*b(entropy(m)),log(base/m)*cconc],2)],2)
    assert np.isfinite(Xfull).all()
    return odds,m,cp,other,base,Xmarket,Xfull
def conditional(X,m,y,fit,penalty):
    # A race-level softmax uses market log probability as an offset:
    # p(j)=market(j)*exp(learned market error(j))/normalizer.
    # Optimize conditional likelihood across the entire book, not isolated tickets.
    n=X.shape[1];d=X.shape[2];sc=StandardScaler()
    Z=sc.fit_transform(X[fit].reshape(-1,d)).reshape(-1,n,d)
    offset=log(m[fit]);labels=y[fit];ii=np.arange(len(labels))
    def objective(w):
        s=offset+Z@w;lse=logsumexp(s,axis=1)
        p=np.exp(s-lse[:,None])
        loss=(lse-s[ii,labels]).mean()+penalty*np.dot(w,w)/2
        grad=(np.einsum("ij,ijk->k",p,Z)-Z[ii,labels].sum(0))/len(labels)+penalty*w
        return loss,grad
    with threadpool_limits(limits=4):
        opt=minimize(objective,np.zeros(d),jac=True,method="L-BFGS-B",options={"maxiter":250,"ftol":1e-10})
    if not opt.success:raise RuntimeError("conditional optimizer "+str(opt.message))
    allz=sc.transform(X.reshape(-1,d)).reshape(-1,n,d)
    s=log(m)+allz@opt.x
    return np.exp(s-logsumexp(s,axis=1)[:,None])
def tree(X,y,fit):
    n=X.shape[1];d=X.shape[2]
    yy=(np.arange(n)[None,:]==y[:,None])
    model=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,min_samples_leaf=120,l2_regularization=15,learning_rate=.06,early_stopping=False,random_state=42)
    with threadpool_limits(limits=4):
        model.fit(X[fit].reshape(-1,d),yy[fit].ravel())
        return norm(model.predict_proba(X.reshape(-1,d))[:,1].reshape(-1,n))
def forecast(odds,m,cp,other,base,xm,xf,y,fit):
    p={"market":m,"car_market":cp,"other_frame_market":other,"base":base,"A_blend":.75*base+.25*m}
    for a in (.15,1.):
        p["market_residual_"+str(a)]=conditional(xm,m,y,fit,a)
        p["full_residual_"+str(a)]=conditional(xf,m,y,fit,a)
    p["market_tree"]=tree(xm,y,fit)
    p["full_tree"]=tree(xf,y,fit)
    return p
def calibration(p,odds,y,mask):
    # Candidate-level reliability and actual unit returns in fixed odds bands.
    hit=np.arange(p.shape[1])[None,:]==y[:,None]
    result=[]
    for low,high in [(1,3),(3,5),(5,10),(10,20),(20,40),(40,80),(80,160),(160,np.inf)]:
        a=(odds>=low)&(odds<high)&mask[:,None]
        count=int(a.sum())
        if not count:continue
        result.append({"odds_band":[low,None if not np.isfinite(high) else high],"tickets":count,
          "hits":int(hit[a].sum()),"observed_hit_pct":100*float(hit[a].mean()),
          "mean_predicted_hit_pct":100*float(p[a].mean()),
          "actual_unit_return_pct":100*float((odds[a]*hit[a]).mean()),
          "predicted_unit_return_pct":100*float((odds[a]*p[a]).mean())})
    return result
def gap_audit(m,cp,odds,y,mask):
    hit=np.arange(m.shape[1])[None,:]==y[:,None]
    gap=log(cp/m)
    out=[]
    for lo,hi in [(-np.inf,-.5),(-.5,-.2),(-.2,0),(0,.2),(.2,.5),(.5,np.inf)]:
        a=(gap>=lo)&(gap<hi)&mask[:,None];n=int(a.sum())
        if not n:continue
        out.append({"log_car_frame_gap":[lo if np.isfinite(lo) else None,hi if np.isfinite(hi) else None],"tickets":n,"hits":int(hit[a].sum()),"frame_expected_hits":float(m[a].sum()),"car_expected_hits":float(cp[a].sum()),"actual_return_pct":100*float((odds[a]*hit[a]).mean())})
    return out
def rules(preds,odds):
    for name,p in preds.items():
        ev=p*odds
        for threshold in (.8,.9,1.,1.05,1.1,1.2,1.35,1.5,1.75,2.,2.5):
            yield (name,"ev",threshold,0.),ev>=threshold
        for penalty in (.05,.1,.2,.3):
            q=ev-penalty*odds*np.sqrt(p*(1-p))
            for threshold in (.65,.75,.85,.95,1.):
                yield (name,"risk",threshold,penalty),q>=threshold
        for power in (.25,.5,1.):
            q=(ev-1)*p**power
            for threshold in (0,.005,.015,.03):
                yield (name,"confidence",threshold,power),q>=threshold
def metrics(sel,y,cash,day,mask):
    return v5.assess(sel[mask],y[mask],cash[mask],day[mask])
def run():
    v4.selftest()
    assert os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM"),"missing archive key"
    rows=[r for r in v1.records() if r["day"]<CUT]
    assert all(r["day"]<CUT for r in rows)
    target=[r for r in rows if r["day"]>="2023-01-01"]
    books,coverage=v4.archive_join(target)
    joined=[r for r in target if r["rid"] in books]
    audit=v5.audit_orient(joined,books,v5.official_car(joined))
    assert all(a["usable"] for a in audit["chosen_using_2023"].values()),"odds audit failed"
    books=v5.corrected(books,audit)
    report={"status":"RUNNING","coverage":coverage,"orientation_audit":audit,
      "protocol":{"cutoff":"2025-06-30 inclusive; later outcomes not used",
      "stage1":"2023 OOF card forecasts; market models fit 2023, selection evaluated on 2024",
      "stage2":"same market model forms refit using 2023-24, frozen 2024 policy parameters applied to 2025 H1",
      "scope":"both frame markets; 4 market books, candidate-level price and disagreement diagnostics",
      "selection":"no fixed points or purchase ratio; report seven coverage bands as diagnostics, not quotas; select per-band by 2024 total net and report 2025 H1 without retuning",
      "no_legacy_skip":True,"final_odds_only":True},"markets":{}}
    save(report);print("V7_COVERAGE",json.dumps(coverage,ensure_ascii=False),flush=True)
    for k,(rs,car,direct) in own_forecasts(rows,books).items():
        day=np.array([r["day"] for r in rs]);y=v1.labels(rs,k);cash=np.array([r["payout"][k-1] for r in rs])
        tr=day<"2024-01-01";va=(day>="2024-01-01")&(day<"2025-01-01");dev=day>="2025-01-01"
        assert (int(tr.sum()),int(va.sum()),int(dev.sum()))==(2150,2098,1064)
        odds,m,cp,other,base,xm,xf=build_features(rs,car,direct,books,k)
        assert np.all(np.abs(odds[np.arange(len(y)),y]*100-cash)<=1)
        p24=forecast(odds,m,cp,other,base,xm,xf,y,tr)
        p25=forecast(odds,m,cp,other,base,xm,xf,y,tr|va)
        prob_scores={name:{"2024_logloss":v4.score(p24[name][va],y[va]),"2025H1_logloss":v4.score(p25[name][dev],y[dev])} for name in p24}
        rr24=list(rules(p24,odds));rr25=dict(rules(p25,odds))
        trials=[]
        for spec,sel in rr24:
            a=metrics(sel,y,cash,day,va)
            if not a["races"]:continue
            trials.append({"spec":list(spec),"2024":a,"2025H1":metrics(rr25[spec],y,cash,day,dev)})
        # Freeze each representative on 2024 alone, not after looking at H1.
        frontier=[]
        for lo,hi in [(0,5),(5,10),(10,20),(20,35),(35,50),(50,75),(75,101)]:
            subset=[z for z in trials if lo<=z["2024"]["coverage_pct"]<hi]
            if subset:
                best=max(subset,key=lambda z:(z["2024"]["net_yen"],z["2024"]["races"]))
                frontier.append({"coverage_band":[lo,hi],**best})
        # H1 is development/selection, so show candidates positive in BOTH
        # years; not claim untouched evaluation and do not run later dates.
        positive=[z for z in trials if z["2024"]["net_yen"]>0 and z["2025H1"]["net_yen"]>0]
        # Select by profit per eligible race, rather than ROI on a tiny sample.
        def combined(z):
            return z["2024"]["net_yen"]/int(va.sum())+z["2025H1"]["net_yen"]/int(dev.sum())
        positive.sort(key=combined,reverse=True)
        # Diversity by forecast and decision family: retain best variant each.
        diverse=[];seen=set()
        for z in positive:
            key=tuple(z["spec"][:2])
            if key not in seen:diverse.append(z);seen.add(key)
        best_prob=min(prob_scores,key=lambda n:prob_scores[n]["2024_logloss"])
        item={"probability_scores":prob_scores,"2024_selected_probability_model":best_prob,
              "odds_calibration":{"market_2024":calibration(m,odds,y,va),"market_2025H1":calibration(m,odds,y,dev),
                "learned_2024":calibration(p24[best_prob],odds,y,va),"learned_2025H1":calibration(p25[best_prob],odds,y,dev)},
              "cross_market_gap":{"2024":gap_audit(m,cp,odds,y,va),"2025H1":gap_audit(m,cp,odds,y,dev)},
              "frontier":frontier,"positive_both_periods_count":len(positive),
              "development_candidates":diverse[:12],"active_trials":len(trials)}
        market="2枠単" if k==1 else "2枠複";report["markets"][market]=item
        print("V7_MARKET",market,json.dumps(item,ensure_ascii=False),flush=True)
        # Aggregate trial metrics only, no raw odds or per-race selections.
        (OUT/("trials_"+str(k)+".json")).write_text(json.dumps(trials,ensure_ascii=False,allow_nan=False))
        save(report)
    report["status"]="COMPLETE";save(report);print("V7_COMPLETE",flush=True)
if __name__=="__main__":
    if "--selftest" in sys.argv:
        v4.selftest()
        m=np.array([[.4,.3,.3],[.2,.5,.3],[.3,.3,.4],[.4,.4,.2]])
        X=np.stack([log(m),rank(m)],2)
        p=conditional(X,m,np.array([0,1,2,0]),np.ones(4,bool),.15)
        assert np.allclose(p.sum(1),1)
        print("SELFTEST_OK")
    else:run()
