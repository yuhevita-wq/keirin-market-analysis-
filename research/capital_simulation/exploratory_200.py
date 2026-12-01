"""Phase17: explicitly exploratory historical discovery.
Outcome model fitted only to finishing order. Scan many retrospective
subsets for 200% historical return; this is intentionally data-mined
and cannot be treated as a validated purchasing rule.
Freeze discovery choices before evaluating other periods.
No actual wagers, no production changes.
"""
from fresh_outcome_model import pack,Net,train,predictions,load,TRIP,N,I,J,K
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch,json
OUT=Path("capital-exploratory-results")
TIERS=(10,30,100,300,1000)
QUANTILES=(.05,.10,.20,.35,.50,.65,.80,.90,.95)
TARGET=2.
def feature_table(rows,data,p):
    """All features describe pre-race inputs or a frozen outcome forecast."""
    out=[];names=None
    for r,pr in zip(rows,p):
        cars,v,lines=r[3];n=len(cars)
        group={c:g for g,l in enumerate(lines) for c in l}
        ix=np.argsort(-pr,kind="stable")[:4];top=pr[ix]
        first=np.bincount(I,weights=pr,minlength=N)[:n]
        podium=np.bincount(I,weights=pr,minlength=N)+np.bincount(J,weights=pr,minlength=N)+np.bincount(K,weights=pr,minlength=N)
        g=np.array([group[c] for c in cars]+[-1]*(N-n))
        c=(g[I]==g[J]).astype(int)+2*(g[I]==g[K]).astype(int)+4*(g[J]==g[K]).astype(int)
        q=np.array([pr[c==j].sum() for j in (7,1,2,4,0)])
        linep=np.array([podium[np.array(l)-1].sum() for l in lines])
        winp=np.array([first[np.array(l)-1].sum() for l in lines])
        row={"field_size":n,"line_count":len(lines),"largest_line":max(map(len,lines)),
             "singleton_count":sum(len(l)==1 for l in lines),"top1":top[0],
             "top4_mass":top.sum(),"top1_top2_gap":top[0]-top[1],
             "top1_top4_gap":top[0]-top[-1],"outcome_entropy":-np.sum(pr*np.log(np.maximum(pr,1e-30))),
             "winner_max":first.max(),"winner_gap":np.sort(first)[-1]-np.sort(first)[-2],
             "podium_max":podium.max(),"line_podium_max":linep.max(),"line_win_max":winp.max(),
             "line_win_gap":np.sort(winp)[-1]-(np.sort(winp)[-2] if len(winp)>1 else 0),
             "same_line_top4":np.sum(top[c[ix]==7]),"different_line_top4":np.sum(top[c[ix]==0]),
             "top4_distinct_winners":len(set(I[ix]))}
        for j,z in enumerate(q):row["line_pattern_"+str(j)]=z
        for j in range(v.shape[1]):
            a=v[:,j];a=a[np.isfinite(a)]
            if len(a):
                row["raw_"+str(j)+"_mean"]=a.mean()
                row["raw_"+str(j)+"_spread"]=a.max()-a.min()
                row["raw_"+str(j)+"_std"]=a.std()
            else:
                for s in ("mean","spread","std"):row["raw_"+str(j)+"_"+s]=0.
        names=list(row) if names is None else names
        out.append([row[k] for k in names])
    return names,np.asarray(out,np.float32)
def outcomes(rows,p):
    # Realized amounts are used only in retrospective discovery and accounting,
    # never in outcome model training.
    ret=[];days=[]
    for row,pr in zip(rows,p):
        ids=np.argsort(-pr,kind="stable")[:4]
        ret.append(sum(row[4]["3連単"].get(tuple(int(c)+1 for c in TRIP[i]),0) for i in ids))
        days.append(row[0])
    return np.array(ret,np.int64),np.array(days)
def stats(paid,days,mask):
    p=paid[mask];d=days[mask];n=len(p)
    if not n:return {"races":0,"roi":None}
    path=np.r_[0,np.cumsum(p-400)];dd=np.maximum.accumulate(path)-path
    m=int(p.max());s=int(p.sum())
    run=longest=0
    for v in p:
        run=run+1 if v==0 else 0;longest=max(longest,run)
    months={}
    for k in sorted(set(x[:7] for x in d)):
        a=p[np.array([x.startswith(k) for x in d])]
        months[k]={"races":len(a),"roi":float(a.mean()/400)}
    return dict(races=n,stake=n*400,payout=s,roi=s/(n*400),net=s-n*400,
        hit_rate=float((p>0).mean()),max_drawdown_yen=int(dd.max()),
        max_cumulative_deficit_yen=int(-path.min()),longest_miss=longest,
        largest_payout=m,largest_payout_fraction=m/s if s else None,
        roi_without_largest_payout=(s-m)/(n*400),months=months)
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True);rows,audit,cov=load()
    blocks=[[r for r in rows if lo<=r[0]<hi] for lo,hi in (
      ("2025-01-01","2025-10-01"),("2025-10-01","2026-01-01"),
      ("2026-01-01","2026-07-01"),("2026-07-01","2026-11-01"))]
    print("EXPLORE_SPLITS",list(map(len,blocks)),flush=True)
    raw=np.concatenate([r[3][1] for r in blocks[0]])
    mu=np.nan_to_num(np.nanmedian(raw,axis=0));sd=np.nan_to_num(np.maximum(np.nanstd(raw,axis=0),.01),nan=1.)
    data=[pack(b,mu,sd) for b in blocks]
    # Use first 8 months for model fit, September for early stopping;
    # Q4 is held apart for retrospective condition exploration.
    fitrows=[r for r in blocks[0] if r[0]<"2025-09-01"]
    devrows=[r for r in blocks[0] if r[0]>="2025-09-01"]
    raw=np.concatenate([r[3][1] for r in fitrows])
    mu=np.nan_to_num(np.nanmedian(raw,axis=0));sd=np.nan_to_num(np.maximum(np.nanstd(raw,axis=0),.01),nan=1.)
    model,_=train("line_attention",pack(fitrows,mu,sd),pack(devrows,mu,sd),17)
    names=None;X=[];P=[];D=[]
    for b in blocks[1:]:
        d=pack(b,mu,sd);p=predictions(model,d)
        names,x=feature_table(b,d,p);X.append(x)
        P.append(p);D.append(np.array([r[0] for r in b]))
    # Enumerate conditions solely from discovery features and payouts.
    # No later-period outcomes accessed until all selected rules frozen.
    x=X[0];paid,days=outcomes(blocks[1],P[0])
    masks=[];desc=[]
    for j,name in enumerate(names):
        cuts=np.unique(np.quantile(x[:,j],QUANTILES))
        for c in cuts:
            for op in ("le","ge"):
                m=x[:,j]<=c if op=="le" else x[:,j]>=c
                if m.sum()>=TIERS[0] and m.sum()<len(x):
                    masks.append(m);desc.append((j,op,float(c)))
    # Rank by discovered ROI and by support; retain all univariate masks,
    # then scan conjunctions of the 160 strongest discovery masks.
    masks=np.stack(masks);n=masks.sum(1);s=masks@paid
    top=set()
    for k in TIERS:
        ok=np.flatnonzero(n>=k)
        order=ok[np.argsort(-(s[ok]/n[ok]),kind="stable")[:32]]
        top.update(map(int,order))
    top=sorted(top)
    best={};target_counts={str(k):0 for k in TIERS};tested=0
    def assess(rule,mask):
        nonlocal tested
        count=int(mask.sum())
        if count<TIERS[0]:return
        tested+=1;total=int(paid[mask].sum());roi=total/(400*count)
        for k in TIERS:
            if count<k:continue
            key=str(k)
            if roi>=TARGET:target_counts[key]+=1
            # Keep highest ROI at each minimum count, plus largest support
            # meeting target. Deliberately discovery-only, not validation.
            for mode,rank in (("max_roi",(roi,count)),("max_support_at_target",(count,roi))):
                if mode=="max_support_at_target" and roi<TARGET:continue
                bkey=key+"_"+mode
                if bkey not in best or rank>best[bkey][0]:
                    best[bkey]=(rank,tuple(rule),mask.copy())
    for j,m in enumerate(masks):assess((j,),m)
    for a,ii in enumerate(top):
        for jj in top[a+1:]:
            if desc[ii][0]==desc[jj][0] and desc[ii][1]==desc[jj][1]:continue
            assess((ii,jj),masks[ii]&masks[jj])
    frozen={}
    for label,(_,rule,mask) in best.items():
        spec=[{"feature":names[desc[j][0]],"op":desc[j][1],"cut":desc[j][2]} for j in rule]
        frozen[label]={"rule":spec,"discovery":stats(paid,days,mask)}
    print("EXPLORE_DISCOVERY",json.dumps({"candidate_count":tested,"target_counts":target_counts,
        "best":frozen},ensure_ascii=False),flush=True)
    # Freeze before later outcomes. These periods are reused diagnostics,
    # not pristine holdouts.
    for period,b,x,p in zip(("2026_H1","2026_H2_available"),blocks[2:],X[1:],P[1:]):
        a,day=outcomes(b,p)
        for label,record in frozen.items():
            m=np.ones(len(b),bool)
            for rule in record["rule"]:
                z=x[:,names.index(rule["feature"])]
                m&=(z<=rule["cut"]) if rule["op"]=="le" else (z>=rule["cut"])
            record[period]=stats(a,day,m)
        print("EXPLORE_TEST",period,json.dumps({k:v[period] for k,v in frozen.items()},ensure_ascii=False),flush=True)
    payload=dict(status="COMPLETE",research_only=True,real_wagers=False,target_roi=TARGET,
        outcome_model_uses_payout=False,retrospective_discovery_uses_payout=True,
        candidate_count=tested,target_counts=target_counts,results=frozen,audit=audit,
        limitations=["explicit multiple testing and selection bias: discovery ROI is not predictive evidence",
          "top4 probability diagnostic only, no odds or executable purchase policy",
          "minimum counts 10/30/100/300/1000 and quantiles chosen for exploration",
          "only two-way conjunctions among discovery-ranked univariate masks",
          "later historical periods reused; H2 partial coverage",
          "no guarantee of 200% discovery or replication, no real wagers or deployment"])
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
