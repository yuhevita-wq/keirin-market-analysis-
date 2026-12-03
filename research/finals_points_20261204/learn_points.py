"""V3 contextual ticket ordering and count learning, no final odds as predictors.
Frozen V2 podium model; historical retrospective research, no live claims."""
import sys, json, math, argparse, hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"finals_only_20261203"))
import research_v2 as v

DATA=Path("finals_prepared")
CONFIG=Path("previous_config")
MODEL=Path("previous_model")
OUT=Path("points_output");OUT.mkdir(exist_ok=True)
SEED=1204
BETS=list(v.BETS)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def load():
    mf=json.loads((DATA/"manifest.json").read_text())
    assert sha(DATA/"items.joblib")==mf["items_sha256"]
    assert sha(DATA/"audit.json")==mf["audit_sha256"]
    audit=json.loads((DATA/"audit.json").read_text());v.AUDIT.clear();v.AUDIT.update(audit)
    items=joblib.load(DATA/"items.joblib")
    assert len(items)==mf["races"]
    frozen=json.loads((MODEL/"frozen.json").read_text())
    cfg=json.loads((CONFIG/"result.json").read_text())
    assert cfg["data_sha256"]==mf["items_sha256"] and cfg["record"]["id"]==frozen["id"]==15
    bundle=joblib.load(MODEL/"model.joblib")
    assert bundle["train_before"]==v.HOLD
    earlier=[];folds=[]
    for j,(start,end) in enumerate(v.FOLDS):
        a=[x for x in items if start<=x["r"]["date"]<end]
        f=joblib.load(CONFIG/f"fold-{j}.joblib")
        assert f["ids"]==[x["r"]["rid"] for x in a]
        assert len(f["logits"])==len(a)==len(f["structure"])
        # Calibrate only on preceding validation folds; first fold uncalibrated.
        t,alpha=1.,0.
        if earlier:
            best=math.inf
            for tt in (.65,.8,1.,1.25,1.6,2.):
                for aa in (0.,.25,.5,.75,1.):
                    loss=[-math.log(max(v.adjust(x,z,tt,s,aa)[x["y"]],1e-15)) for x,z,s in earlier]
                    nll=float(np.mean(loss))
                    if nll<best:best=nll;t,alpha=tt,aa
        triples=list(zip(a,f["logits"],f["structure"]))
        pp=[v.adjust(x,z,t,s,alpha) for x,z,s in triples]
        folds.append(list(zip(a,pp)));earlier.extend(triples)
        print("FOLD",j,len(a),"calibration",t,alpha,flush=True)
    hold=[x for x in items if x["r"]["date"]>=v.HOLD]
    sp=v.structure_prob(bundle["structure_model"],hold)
    hp=[v.adjust(a,z,bundle["temperature"],s,bundle["structure_mix"]) for a,z,s in zip(hold,v.logits(bundle["podium_model"],hold),sp)]
    return folds,list(zip(hold,hp)),{"prepared_sha256":mf["items_sha256"],"base_config":15,"fold_sizes":[len(f) for f in folds],"holdout":len(hold)}

def ticket_data(a,p,b):
    r=a["r"];m=v.marginals(a,p,b)
    cs=sorted(m);n=len(cs);probs=np.array([m[c] for c in cs]);idx={c:i for i,c in enumerate(cs)}
    rank=np.empty(n,int);rank[np.argsort(-probs,kind="stable")]=np.arange(n)
    # No raw final odds, payout, result, or winning combination in predictors.
    lm=r["lm"];es=r["es"];cars=sorted(es)
    sc=np.array([v.num(es[c].get("score")) for c in cars]);mean=v.safe_mean(sc)
    onehot=[float(r["group"]==g) for g in v.GROUPS]
    X=[]
    for i,c in enumerate(cs):
        ss=[v.num(es[x].get("score")) for x in c];pos=[lm[x][1] for x in c]
        history=[len(r["history"][x]) for x in c]
        X.append([len(cars),n,*onehot,probs[i],math.log(max(probs[i],1e-12)),rank[i]/max(1,n-1),
                  v.safe_mean(ss),v.safe_std(ss),v.safe_max(ss),v.safe_mean(ss)-mean,
                  len({lm[x][0] for x in c}),min(pos),max(pos),v.safe_mean(pos),v.safe_mean(history),
                  *[v.num(es[x].get("score"))-mean for x in c],
                  *[lm[x][1] for x in c],*[lm[x][2] for x in c]])
    X=np.nan_to_num(np.array(X,dtype=np.float32),nan=0.,posinf=0.,neginf=0.)
    # Coverage of at least one winning ticket, including overlapping wide events.
    k,ordered,_=v.BETS[b]
    hits=np.array([[idx[tuple(sorted(z))] for z in __import__("itertools").combinations(c,2)] if b=="wide" else [idx[v.src.key(c[:k],ordered)]] for c in a["c"]],dtype=np.int32)
    ret=np.array([r["paid"][b].get(c,0)/100 for c in cs],dtype=float)
    assert np.all(np.isfinite(probs)) and np.isclose(probs.sum(),3 if b=="wide" else 1)
    return {"race":r["rid"],"date":r["date"],"group":r["group"],"p":probs,"X":X,"ret":ret,"hits":hits,"podium_p":p,"cars":len(cars),"cs":cs}

def materialize(fold,b):
    return [ticket_data(a,p,b) for a,p in fold if b in a["r"]["paid"]]

def fit_ranker(rows):
    # Learn the conditional payout from historical winning tickets only.
    # Fit raw conditional mean and log-payout with empirical smearing correction.
    xx=np.concatenate([r["X"][r["ret"]>0] for r in rows])
    yy=np.concatenate([r["ret"][r["ret"]>0] for r in rows])
    if len(yy)<50:raise RuntimeError("insufficient positive payout examples")
    raw=HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=8,learning_rate=.04,random_state=SEED,early_stopping=False)
    log=HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=8,learning_rate=.04,random_state=SEED,early_stopping=False)
    raw.fit(xx,yy);log.fit(xx,np.log(yy))
    smear=float(np.mean(yy/np.exp(log.predict(xx))))
    return raw,log,smear

def actions(r,ranker,b):
    p=r["p"];n=len(p);raw,log,smear=ranker
    cond_raw=np.maximum(raw.predict(r["X"]),0)
    cond_log=np.exp(log.predict(r["X"]))*smear
    expected_raw=p*cond_raw;expected_log=p*cond_log
    scores=[p,expected_raw,expected_log,np.sqrt(p*np.maximum(expected_log,0))]
    allx=[];allpay=[];allhit=[];allk=[];allmode=[];allorder=[]
    k=np.arange(1,n+1,dtype=float);onehot=[float(r["group"]==g) for g in v.GROUPS]
    p_sorted=np.sort(p)[::-1]
    context=np.array([r["cars"],n,*onehot,p_sorted[0],p_sorted[:min(3,n)].sum(),p_sorted[:min(5,n)].sum(),float(np.sum(-p*np.log(np.maximum(p,1e-12))))])
    for mode,s in enumerate(scores):
        order=np.argsort(-s,kind="stable");inverse=np.empty(n,int);inverse[order]=np.arange(n)
        first_rank=inverse[r["hits"]].min(axis=1)
        coverage=np.cumsum(np.bincount(first_rank,weights=r["podium_p"],minlength=n))
        pay=np.cumsum(r["ret"][order]);hit=(pay>0).astype(float)
        xr=np.column_stack([np.repeat(context[None,:],n,axis=0),np.repeat(np.eye(len(scores))[mode][None,:],n,axis=0),
                             k,k/n,np.log1p(k),p[order],np.cumsum(p[order]),coverage,np.diff(np.r_[0.,coverage]),
                             np.cumsum(expected_raw[order])/k,np.cumsum(expected_log[order])/k,
                             expected_raw[order],expected_log[order]])
        allx.append(xr.astype(np.float32));allpay.append(pay);allhit.append(hit);allk.append(k);allmode.append(np.full(n,mode));allorder.append(order)
    return {"X":np.concatenate(allx),"pay":np.concatenate(allpay),"hit":np.concatenate(allhit),"k":np.concatenate(allk),"mode":np.concatenate(allmode),"orders":allorder,"r":r}

def action_fit(acts,kind):
    X=np.concatenate([a["X"] for a in acts])
    # The target is realized gross payout per ticket (in units of 100 yen).
    y=np.concatenate([a["pay"]/a["k"] for a in acts])
    w=np.concatenate([np.full(len(a["k"]),1/len(a["k"])) for a in acts]);w*=len(w)/w.sum()
    if kind=="ridge":
        model=make_pipeline(StandardScaler(),Ridge(alpha=100))
        model.fit(X,y,ridge__sample_weight=w)
    else:
        model=HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.045,l2_regularization=10,random_state=SEED,early_stopping=False)
        model.fit(X,y,sample_weight=w)
    return model

def estimate(model,a):
    return np.maximum(model.predict(a["X"]),0)
def pick(a,expected,rebate,objective,multi=False):
    # Include all feasible counts and the zero-ticket action.
    net=a["k"]*(expected+rebate-1)
    s=net if objective=="net" else expected+rebate-1
    if multi:s=np.where(a["k"]>=2,s,-np.inf)
    i=int(np.argmax(s))
    if s[i]<=0:return {"date":a["r"]["date"],"race":a["r"]["race"],"group":a["r"]["group"],"k":0,"mode":None,"stake":0,"payout":0,"predicted_net":0.}
    k=int(a["k"][i]);mode=int(a["mode"][i]);order=a["orders"][mode][:k]
    return {"date":a["r"]["date"],"race":a["r"]["race"],"group":a["r"]["group"],"k":k,"mode":mode,"stake":100*k,"payout":float(100*a["pay"][i]),"predicted_net":float(100*net[i]),"tickets":[list(a["r"]["cs"][j]) for j in order]}
def fixed(rows,k):
    out=[]
    for a in rows:
        n=len(a["r"]["p"]);kk=min(n,k);i=kk-1
        out.append({"date":a["r"]["date"],"race":a["r"]["race"],"group":a["r"]["group"],"k":kk,"stake":100*kk,"payout":float(100*a["pay"][i])})
    return out
def stats(rows,rebate,boot=False):
    stake=sum(x["stake"] for x in rows);pay=sum(x["payout"] for x in rows);bought=sum(x["k"]>0 for x in rows);hits=sum(x["payout"]>0 for x in rows)
    daily=defaultdict(lambda:[0.,0.]);monthly=defaultdict(lambda:[0.,0.]);counts=Counter()
    for x in rows:
        counts[str(x["k"])]+=1
        for table,key in ((daily,x["date"]),(monthly,x["date"][:7])):
            table[key][0]+=x["stake"];table[key][1]+=x["payout"]
    arr=np.array([daily[d] for d in sorted(daily)],float)
    net=arr[:,1]-(1-rebate)*arr[:,0];cum=np.r_[0.,np.cumsum(net)];dd=float(np.max(np.maximum.accumulate(cum)-cum))
    se=float(net.std(ddof=1)*math.sqrt(len(net))) if len(net)>1 else 0.
    result={"races":len(rows),"bought":bought,"hits":hits,"stake":stake,"payout":pay,"points":stake*rebate,"net":pay-(1-rebate)*stake,"roi_cash":100*pay/stake if stake else None,"roi_with_points":100*(pay/stake+rebate) if stake else None,"hit_rate":hits/bought if bought else None,"mean_points":stake/(100*bought) if bought else None,"point_distribution":dict(counts),"max_daily_drawdown_with_points":dd,"validation_net_minus_one_se":float(net.sum()-se),"monthly":{m:{"stake":s,"payout":p,"roi_with_points":100*(p/s+rebate) if s else None} for m,(s,p) in sorted(monthly.items())}}
    if boot and stake:
        rng=np.random.default_rng(SEED);values=[]
        for i in range(2000):
            a=arr[rng.integers(0,len(arr),len(arr))].sum(axis=0)
            if a[0]>0:values.append(100*(a[1]/a[0]+rebate))
        result["day_bootstrap_roi_95pct"]=list(map(float,np.quantile(values,[.025,.975]))) if values else None
    return result
def audit_actions(acts):
    for a in acts:
        n=len(a["r"]["p"])
        assert len(a["k"])==4*n
        for mode in range(4):
            assert np.array_equal(a["k"][mode*n:(mode+1)*n],np.arange(1,n+1))
            assert np.isclose(a["pay"][(mode+1)*n-1],a["r"]["ret"].sum())
            assert np.isclose(a["X"][(mode+1)*n-1,-6],1.,atol=1e-5) # coverage

def run(b):
    rebate=0. if b=="wide" else .05
    folds,hold,manifest=load()
    f0,f1,f2=[materialize(f,b) for f in folds];fh=materialize(hold,b)
    if min(map(len,(f0,f1,f2,fh)))<50:raise RuntimeError("insufficient chronological coverage")
    # Ranker trained on earlier outcomes only. First fold seeds the ranker.
    rank0=fit_ranker(f0)
    a1=[actions(r,rank0,b) for r in f1]
    rank1=fit_ranker(f0+f1)
    a2=[actions(r,rank1,b) for r in f2]
    audit_actions(a1);audit_actions(a2)
    print("ACTION TRAIN/VALIDATION",b,len(a1),len(a2),sum(len(a["k"]) for a in a1),sum(len(a["k"]) for a in a2),flush=True)
    records=[];best={}
    for kind in ("ridge","hist"):
        model=action_fit(a1,kind);ep=[estimate(model,a) for a in a2]
        for objective in ("net","roi"):
            for multi in (False,True):
                rows=[pick(a,e,rebate,objective,multi) for a,e in zip(a2,ep)]
                s=stats(rows,rebate)
                rec={"kind":kind,"objective":objective,"multi_only":multi,"validation":s}
                records.append(rec)
                # no-purchase policy is explicitly included as baseline; choose on validation only.
                key=str(multi)
                if key not in best or s["validation_net_minus_one_se"]>best[key]["validation"]["validation_net_minus_one_se"]:best[key]=rec
                print("VALIDATION",b,kind,objective,multi,s["bought"],s["net"],flush=True)
    # Freeze before evaluating historical holdout. It was already seen in V2.
    fixed_valid={str(k):stats(fixed(a2,k),rebate) for k in range(1,max(len(a["r"]["p"]) for a in a2)+1)}
    best_fixed=max(fixed_valid,key=lambda k:fixed_valid[k]["validation_net_minus_one_se"])
    dump(OUT/f"{b}_frozen.json",{"choices":best,"fixed_k":best_fixed,"validation":records,"base":manifest})
    rank_final=fit_ranker(f0+f1+f2);ah=[actions(r,rank_final,b) for r in fh];audit_actions(ah)
    results={};models={}
    for key,rec in best.items():
        model=action_fit(a1+a2,rec["kind"])
        rows=[pick(a,estimate(model,a),rebate,rec["objective"],rec["multi_only"]) for a in ah]
        results[key]={"holdout":stats(rows,rebate,True),"groups":{g:stats([x for x in rows if x["group"]==g],rebate,True) for g in sorted({x["group"] for x in rows})},"rows":rows}
        models[key]=model
    fixed_test={str(k):stats(fixed(ah,k),rebate) for k in range(1,max(len(a["r"]["p"]) for a in ah)+1)}
    report={"bet":b,"rebate":rebate,"base":manifest,"counts":{"rank_seed":len(f0),"count_train":len(f1),"count_validation":len(f2),"historical_holdout":len(fh)},"actions_train":sum(len(a["k"]) for a in a1),"actions_validation":sum(len(a["k"]) for a in a2),"rank_modes":["probability","conditional_mean_payout","conditional_log_payout","probability_return_blend"],"selected":best,"no_purchase_baseline":{"net":0,"stake":0},"validation_passes_zero_baseline":{k:rec["validation"]["validation_net_minus_one_se"]>0 for k,rec in best.items()},"adaptive":results,"fixed_validation":fixed_valid,"fixed_holdout":fixed_test,"validation_selected_fixed_k":best_fixed,"fixed_holdout_at_selected_k":stats(fixed(ah,int(best_fixed)),rebate,True),"limitations":["No pre-deadline odds; payout targets are historical outcomes only, not available prices.","V2 base config was selected using all rolling folds; this is incremental research, not a nested unbiased estimate.","2026 H2 holdout already inspected in V2; not a fresh untouched test.","Unrestricted and >=2-ticket policies are separate; no imposed upper ticket count. Zero-ticket action allowed.","All feasible prefix counts for four ranking methods, not all 2^N subsets.","Ticket selection per bet; joint portfolio not trained. G1/G2/G3 latest test coverage limited."]}
    dump(OUT/f"{b}_report.json",report)
    joblib.dump({"ranker":rank_final,"action_models":models,"selected":best,"bet":b,"rebate":rebate,"base":manifest},OUT/f"{b}_model.joblib")
    print("COMPLETE",b,{k:{x:y for x,y in val["holdout"].items() if x in ("bought","roi_with_points","mean_points","net")} for k,val in results.items()},flush=True)

def combine():
    reports={}
    for b in BETS:
        p=Path("all_points")/f"points-{b}"/f"{b}_report.json"
        r=json.loads(p.read_text());assert r["bet"]==b and r["rebate"]==(0. if b=="wide" else .05)
        reports[b]={k:r[k] for k in ("rebate","base","counts","actions_train","actions_validation","selected","validation_selected_fixed_k","fixed_holdout_at_selected_k","no_purchase_baseline","validation_passes_zero_baseline","limitations")}
        reports[b]["adaptive"]={k:{"holdout":x["holdout"],"groups":x["groups"]} for k,x in r["adaptive"].items()}
    assert len({r["base"]["prepared_sha256"] for r in reports.values()})==1
    dump(OUT/"summary.json",reports)
    print("ALL FIVE COMPLETE",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--bet",choices=BETS);p.add_argument("--combine",action="store_true");a=p.parse_args()
    if a.combine:combine()
    elif a.bet:run(a.bet)
    else:p.error("specify bet or combine")
