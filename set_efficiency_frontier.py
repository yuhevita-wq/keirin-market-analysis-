"""Offline intrinsic set efficiency research. All objectives are explicit hypotheses.
No predictor changes, no ROI filtering, no production deployment."""
import argparse,json,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import set_valued_conversion as old
import market_formulas as mf

MODELS=old.MODELS
EPS=1e-12
CRITERIA=("gap","standardized_gap","ideal_distance","market_excess","market_js")
FRONTS=("probability","relative","expected_return","coverage")

def rand_coverage(k,n,m):
    k=np.asarray(k,float)
    if m!="wide":return k/n
    return 1-np.maximum(0,(n-k)*(n-k-1)*(n-k-2))/(n*(n-1)*(n-2))

def entropy_binary(x):
    x=np.clip(x,0,1)
    return -x*np.log(np.maximum(x,EPS))-(1-x)*np.log(np.maximum(1-x,EPS))

def objective(k,n,P,Q,H,m):
    # Cost = fraction of legal combinations. Coverage = model probability of any hit.
    # Market excess and JS use normalized random-winning-ticket probabilities.
    k=np.asarray(k,float);x=k/n;baseline=rand_coverage(k,n,m)
    gap=H-baseline
    denom=np.sqrt(np.maximum(baseline*(1-baseline),EPS))
    js=entropy_binary((P+Q)/2)-(entropy_binary(P)+entropy_binary(Q))/2
    return dict(gap=gap,standardized_gap=np.where((k>0)&(k<n),gap/denom,0),
        ideal_distance=-(x*x+(1-H)**2),market_excess=P-Q,
        market_js=np.where(P>Q+EPS,js,0))

def choose(v,k):
    # Numerical ties prefer smaller size, then canonical index.
    best=np.max(v)
    i=np.flatnonzero(v>=best-1e-12)
    return int(i[np.argmin(k[i])])

def cum(x):return np.r_[0.,np.cumsum(x,dtype=float)]

def wide_joint(c,p):
    m="wide";base=mf.project(c["joint"],m,c["keys"],c["maps"])
    return mf.normalize(c["joint"]*(p/np.maximum(base,EPS))[c["maps"][m]].mean(1))

def union_curve(ix,j,maps,n):
    r=np.full(n,n,int);r[ix]=np.arange(len(ix))
    first=np.min(r[maps],axis=1)
    return np.r_[0.,np.cumsum(np.bincount(first,weights=j,minlength=n+1)[:len(ix)])]

def curves(ix,p,q,o,m,j=None,maps=None):
    P=cum(p[ix]);Q=cum(q[ix])
    H=P if m!="wide" else union_curve(ix,j,maps,len(p))
    return P,Q,np.clip(H,0,1),cum(p[ix]*o[ix]*(3 if m=="wide" else 1))

def structured_prefixes(keys,p,m):
    # All possible single anchors, not just the highest probability anchor.
    # Nested conditional pools, not exhaustive arbitrary rectangles or subsets.
    n=int(keys.max())+1;L=keys.shape[1]
    ordered=m in ("3rentan","2shatan","2wakutan")
    marginal=np.bincount(keys.ravel(),weights=np.repeat(p,L),minlength=n)
    r=old.ranks(marginal)
    yield "box",np.arange(len(p)),r[keys].max(1)
    if ordered:
        rr=[old.ranks(np.bincount(keys[:,i],weights=p,minlength=n)) for i in range(L)]
        yield "slot_equal_width",np.arange(len(p)),np.max(np.column_stack([rr[i][keys[:,i]] for i in range(L)]),axis=1)
    for a in np.unique(keys[:,0] if ordered else keys.ravel()):
        keep=keys[:,0]==a if ordered else (keys==a).any(1)
        ix=np.flatnonzero(keep)
        if not len(ix):continue
        kk=keys[ix,1:] if ordered else keys[ix]
        w=p[ix]
        rr=old.ranks(np.bincount(kk.ravel(),weights=np.repeat(w,kk.shape[1]),minlength=n))
        # The anchor is always included and does not consume a conditional rank.
        lev=rr[kk]
        if not ordered:lev=np.where(kk==a,-1,lev)
        yield "anchor_box",ix,lev.max(1)
        if ordered and L==3:
            r2=old.ranks(np.bincount(kk[:,0],weights=w,minlength=n))
            r3=old.ranks(np.bincount(kk[:,1],weights=w,minlength=n))
            # All pairs of conditional slot-prefix widths for each possible head.
            # Vectorized rectangle candidate generation through row filters.
            for b in np.unique(r2[kk[:,0]]):
                mask=r2[kk[:,0]]<=b
                yield "head_conditional_slots",ix[mask],r3[kk[mask,1]]

def evaluate_sets(c,p,m):
    n=len(p);q=c["p"][m];o=c["odds"][m][:,0];k=np.arange(n+1)
    maps=c["maps"][m] if m=="wide" else None
    j=wide_joint(c,p) if m=="wide" else None
    order={
        "probability":old.order(p),
        "relative":old.order(p/np.maximum(q,EPS)),
        "expected_return":old.order(p*o),
        "coverage":old.greedy_coverage(p,c,m) if m=="wide" else old.order(p)}
    fr={name:curves(ix,p,q,o,m,j,maps) for name,ix in order.items()}
    cv=fr["coverage"];rel=fr["relative"]
    vals=objective(k,n,*cv[:3],m)
    policies={}
    for name in ("gap","standardized_gap","ideal_distance"):
        z=choose(vals[name],k);policies["free/"+name]=(order["coverage"][:z],float(vals[name][z]),"coverage_prefix")
    # Exact maximum P(S)-Q(S) for arbitrary subset: include only positive terms.
    ix=np.flatnonzero(p>q+EPS)
    policies["free/market_excess"]=(ix,float((p[ix]-q[ix]).sum()),"positive_difference")
    v=objective(k,n,*rel[:3],m)["market_js"];z=choose(v,k)
    policies["free/market_js"]=(order["relative"][:z],float(v[z]),"likelihood_ratio_prefix")
    H=-float(p@np.log(np.maximum(p,EPS)))
    count=int(np.clip(np.rint(np.exp(H)),1,n))
    policies["free/effective_support"]=(order["probability"][:count],float(np.exp(H)),"Shannon_effective_support")
    policies["control/top1"]=(order["probability"][:1],None,"control")
    policies["control/all"]=(np.arange(n),None,"control")
    policies["control/ev1"]=(np.flatnonzero(p*o*(3 if m=="wide" else 1)>=1),None,"control")
    # Compare structured families on the same objective, with empty as candidate.
    best={name:(0. if name!="ideal_distance" else -1.,0,np.empty(0,int),"empty") for name in CRITERIA}
    keys=np.asarray(c["keys"][m],int)-1
    for form,ix,lev in structured_prefixes(keys,p,m):
        ii=np.argsort(lev,kind="stable");ix=ix[ii];lev=lev[ii]
        ends=np.r_[0,np.flatnonzero(np.r_[lev[1:]!=lev[:-1],True])+1]
        P,Q,C,R=curves(ix,p,q,o,m,j,maps)
        vo=objective(ends,n,P[ends],Q[ends],C[ends],m)
        for name in CRITERIA:
            z=choose(vo[name],ends);sz=int(ends[z]);v=float(vo[name][z]);b=best[name]
            if v>b[0]+1e-12 or (abs(v-b[0])<=1e-12 and sz<b[1]):
                best[name]=(v,sz,ix[:sz].copy(),form)
    for name,(v,sz,ix,form) in best.items():policies["structure/"+name]=(ix,v,form)
    return policies,order,fr,j

def actual_stats(ix,p,q,o,h,pay,m,j,maps):
    n=len(p);sz=len(ix);hit=int(h[ix].sum()>0);ret=float(pay[ix].sum())
    P=float(p[ix].sum());Q=float(q[ix].sum())
    if m=="wide":
        covered=np.zeros(n,bool);covered[ix]=True
        H=float(j[covered[maps].any(1)].sum())
    else:H=P
    return np.array([sz>0,sz,hit,ret,H,P,Q,float((p[ix]*o[ix]).sum()*(3 if m=="wide" else 1)),int(hit and ret<sz-1e-9),sz/n,H-float(rand_coverage(sz,n,m))],float)

def summarize(a,n,hist,forms,sc):
    r,t,h,y,H,P,Q,E,b,f,g=a
    return dict(eligible=int(n),races=int(r),participation=float(r/n),tickets=int(t),avg_points=float(t/r) if r else None,
        hit_races=int(h),hit_rate=float(h/r) if r else None,hit_rate_all=float(h/n),stake_yen=int(t*100),return_yen=int(round(y*100)),
        roi=float(y/t) if t else None,predicted_any_hit_all=float(H/n),model_ticket_mass=float(P/n),market_ticket_mass=float(Q/n),
        expected_roi_lower_quote=float(E/t) if t else None,trigami=int(b),avg_fraction=float(f/n),avg_coverage_gap=float(g/n),
        point_histogram=dict(hist),forms=dict(forms),mean_objective=float(sc/n))

def smoke():
    p=np.array([.5,.3,.2]);q=np.ones(3)/3
    k=np.arange(4);P=cum(p);Q=cum(q)
    v=objective(k,3,P,Q,P,"3rentan")
    assert choose(v["gap"],k)==1
    assert np.isclose(v["gap"][1],.5-1/3)
    assert np.isclose(rand_coverage(0,21,"wide"),0)
    assert np.isclose(rand_coverage(21,21,"wide"),1)
    assert np.isclose(rand_coverage(1,21,"wide"),3/21)
    for n in (7,9):
        keys,maps=mf.geometry(n)
        c=dict(keys=keys,maps=maps,joint=np.ones(len(keys["3rentan"]))/len(keys["3rentan"]))
        c["p"]={m:np.ones(len(ks))/len(ks) for m,ks in keys.items()}
        c["odds"]={m:np.ones((len(ks),2))*len(ks) for m,ks in keys.items()}
        for m,ks in keys.items():
            p=mf.normalize(np.arange(1,len(ks)+1,dtype=float))
            if m=="wide":p=mf.cap(p,m)
            pol,order,fr,j=evaluate_sets(c,p,m)
            assert len(pol)==14
            for ix,score,form in pol.values():assert len(np.unique(ix))==len(ix) and np.all((ix>=0)&(ix<len(ks)))
            for name,(P,Q,H,R) in fr.items():assert np.isclose(H[-1],1) and np.isclose(P[-1],1)
    print("SMOKE_OK",flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--market",choices=mf.MARKETS);ap.add_argument("--smoke",action="store_true");a=ap.parse_args()
    smoke()
    if a.smoke:return
    m=a.market;f=old.Frozen(m);counts=Counter()
    stats=defaultdict(lambda:np.zeros(11));hist=defaultdict(Counter);forms=defaultdict(Counter);scores=defaultdict(float)
    ll=defaultdict(float);front=defaultdict(lambda:None);examples=defaultdict(list);wide_resid=defaultdict(float)
    for c,h,pay,mass,day in old.rows(m,"2025-01-01","2026-10-31"):
        period=mf.PERIODS[mf.period(day)];counts[period]+=1;n=len(h);q=c["p"][m];o=c["odds"][m][:,0]
        for model,p in f.predict(c).items():
            key=(model,period);ll[key]-=float(h@np.log(np.maximum(p*mass,EPS))/mass)
            pol,order,fr,j=evaluate_sets(c,p,m);maps=c["maps"][m] if m=="wide" else None
            if m=="wide":wide_resid[key]+=float(np.abs(mf.project(j,m,c["keys"],c["maps"])-p).sum())
            for name,(ix,sc,form) in pol.items():
                z=key+(name,);stats[z]+=actual_stats(ix,p,q,o,h,pay,m,j,maps);hist[z][len(ix)]+=1;forms[z][form]+=1;scores[z]+=sc if sc is not None else 0.
                if name.startswith("free/") and len(examples[model,name])<3:
                    examples[model,name].append(dict(race_id=c["row"]["race_id"],date=day,score=sc,form=form,points=len(ix),combos=[list(c["keys"][m][i]) for i in ix]))
            # Preserve every size, separated by the legal number of combinations.
            for name,ix in order.items():
                P,Q,H,R=fr[name];z=key+(name,n)
                values=np.column_stack([np.ones(n+1),P,Q,H,R,(cum(h[ix])>0).astype(float),cum(pay[ix])])
                if front[z] is None:front[z]=values
                else:front[z]+=values
        if counts[period]%2000==0:print("READ",m,period,counts[period],flush=True)
    for period,n in counts.items():assert n==f.base["period_counts"][period],(m,period,n)
    out=dict(market=m,archive_races=83588,counts=dict(counts),models={},notes=[
        "All efficiency objectives are research hypotheses, not user-approved final objectives.",
        "Gap and standardized gap compare against uniformly random set of same size.",
        "For mutually exclusive outcomes, probability order is mathematically exact for max coverage at each size; wide greedy is not guaranteed optimal.",
        "Wide any-hit probability uses approximate tilted trifecta joint; report discrepancy from original normalized wide marginal.",
        "Market excess uses normalized winning-ticket mass, not return; JS search restricted to likelihood ratio prefixes.",
        "Structured candidate families are all anchors and nested conditional pools, not all possible formations.",
        "Equal 100 yen per ticket; actual payouts; final odds retrospective; no unseen period; no ROI or hit-rate selection.",
        "Expected-return frontier is diagnostic, not a proposed purchase rule."])
    for model in MODELS:
        item=dict(periods={},frontiers={},probability_audit={},examples={name:v for (mod,name),v in examples.items() if mod==model})
        for period,n in counts.items():
            key=(model,period);audit={"logloss":ll[key]/n}
            if model!="market":
                ref=f.f if model=="decision_focused" else f.t
                refll=ref["methods"][model]["probability"][period]["log_loss"]
                assert abs(audit["logloss"]-refll)<2e-5,(m,key,audit,refll)
                audit["reference"]=refll
            if m=="wide":audit["mean_joint_marginal_l1"]=wide_resid[key]/n
            item["probability_audit"][period]=audit
            item["periods"][period]={z[2]:summarize(v,n,hist[z],forms[z],scores[z]) for z,v in stats.items() if z[:2]==key}
            ff={}
            for z,v in front.items():
                if z[:2]!=key:continue
                size=z[3];ff[z[2]+"/"+str(size)]=dict(columns=["k","races","model_mass","market_mass","predicted_any_hit","expected_return_units","actual_hit_races","return_yen"],
                    rows=[[i,int(row[0]),float(row[1]),float(row[2]),float(row[3]),float(row[4]),int(row[5]),int(round(row[6]*100))] for i,row in enumerate(v)])
            item["frontiers"][period]=ff
        out["models"][model]=item
    Path("set-efficiency-output").mkdir(exist_ok=True)
    Path("set-efficiency-output",m+".json").write_text(json.dumps(out,ensure_ascii=False,allow_nan=False))
    print("DONE",m,dict(counts),flush=True)
if __name__=="__main__":main()
