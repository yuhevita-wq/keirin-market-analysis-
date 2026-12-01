"""Phase18: in-sample discovery library, deliberately not validation.
Outcome net is trained on finish order; selectors are mined on each
historical period using settled payouts. Keep distinct high-return
and high-hit subsets for later research. No real wagers or production.
"""
from fresh_outcome_model import pack,train,predictions,load,TRIP,N
from exploratory_200 import feature_table
from reach_policy import frame,MARKETS
from pathlib import Path
from sklearn.tree import DecisionTreeRegressor
from collections import defaultdict
import numpy as np
import torch,json,gzip,itertools,hashlib
OUT=Path("capital-discovery-library-results")
TIERS=(10,30,100,300,1000)
LEVELS=(1.5,2.,3.)
POINTS=(2,3,4,5)
Q=(.01,.025,.05,.1,.2,.35,.5,.65,.8,.9,.95,.975,.99)
def maps(n):
    tri=TRIP[np.all(TRIP<n,axis=1)]+1
    ix=np.flatnonzero(np.all(TRIP<n,axis=1))
    out={}
    for m in MARKETS:
        if m.startswith("2枠") and n!=9:continue
        keys=[]
        for a,b,c in tri:
            a,b,c=map(int,(a,b,c))
            if m=="3連単":t=[(a,b,c)]
            elif m=="3連複":t=[tuple(sorted((a,b,c)))]
            elif m=="2車単":t=[(a,b)]
            elif m=="2車複":t=[tuple(sorted((a,b)))]
            elif m=="ワイド":t=list(itertools.combinations(sorted((a,b,c)),2))
            elif m=="2枠単":t=[(frame(a),frame(b))]
            else:t=[tuple(sorted((frame(a),frame(b))))]
            keys.append(t)
        kk=sorted(set(k for a in keys for k in a));d={k:i for i,k in enumerate(kk)}
        a=np.array([d[k] for z in keys for k in z],int)
        out[m]=(ix,kk,a,len(keys[0]))
    return out
MAP={n:maps(n) for n in (5,6,7,8,9)}
def policies(rows,p):
    """Independent probability aggregation from full ordered podium distribution."""
    out={}
    for m in MARKETS:
        for k in POINTS:
            out[(m,k)]={"paid":np.zeros(len(rows),np.int64),"ok":np.zeros(len(rows),bool),
              "x":np.zeros((len(rows),6),np.float32),"tickets":[None]*len(rows)}
    for i,(r,pr) in enumerate(zip(rows,p)):
        n=len(r[3][0]);pay=r[4]
        for m,(ix,kk,a,reps) in MAP[n].items():
            if m not in pay:continue
            q=np.bincount(a,weights=np.repeat(pr[ix],reps),minlength=len(kk))
            if not set(pay[m])<=set(kk):raise RuntimeError("ticket map mismatch")
            order=np.argsort(-q,kind="stable")
            for k in POINTS:
                if len(kk)<k:continue
                z=out[m,k];ids=order[:k];tickets=[kk[j] for j in ids];t=q[ids]
                z["ok"][i]=True;z["paid"][i]=sum(pay[m].get(x,0) for x in tickets)
                z["x"][i]=[t[0],t.sum(),t[-1],t[0]-t[-1],q.std(),len(q)]
                z["tickets"][i]=tickets
    return out
def summary(paid,days,mask,cost):
    p=paid[mask];n=len(p);s=int(p.sum());a=np.r_[0,np.cumsum(p-cost)]
    dd=np.maximum.accumulate(a)-a;run=longest=0
    for x in p:run=run+1 if x==0 else 0;longest=max(run,longest)
    return dict(races=n,stake=n*cost,payout=s,net=s-n*cost,roi=s/(n*cost),
       hits=int((p>0).sum()),hit_rate=float((p>0).mean()),max_drawdown_yen=int(dd.max()),
       max_cumulative_deficit_yen=int(-a.min()),longest_miss=longest,
       biggest_payout=int(p.max()),roi_without_biggest=float((s-p.max())/(n*cost)),
       active_days=len(set(days[mask])))
def tree_rules(tree,names):
    t=tree.tree_
    def walk(i,path):
        if t.children_left[i]<0:
            yield i,path;return
        f=int(t.feature[i]);c=float(t.threshold[i])
        yield from walk(t.children_left[i],path+[(f,"le",c)])
        yield from walk(t.children_right[i],path+[(f,"gt",c)])
    yield from walk(0,[])
def search(X,names,paid,days,ok,cost,rng):
    # All discovery on this same historical sample. Unique race subsets
    # deduplicated per market, point count, and period.
    ids=np.flatnonzero(ok);x=X[ok];p=paid[ok];d=days[ok];n=len(p)
    if n<10:return None
    masks=[];rules=[];seedset=set()
    for j in range(x.shape[1]):
        for c in np.unique(np.quantile(x[:,j],Q)):
            for op in ("le","ge"):
                m=x[:,j]<=c if op=="le" else x[:,j]>=c
                k=int(m.sum())
                if k<10 or k==n:continue
                key=np.packbits(m).tobytes()
                if key in seedset:continue
                seedset.add(key);masks.append(m);rules.append([(j,op,float(c))])
    masks=np.stack(masks);count=masks.sum(1);s=masks@p
    roi=s/(cost*count);hit=(masks@(p>0).astype(int))/count
    tops=set()
    for k in TIERS:
        valid=np.flatnonzero(count>=k)
        for score in (roi,hit):
            tops.update(map(int,valid[np.argsort(-score[valid],kind="stable")[:12]]))
    tops=sorted(tops)
    seen=set();tested=0;levels={str(k):{str(z):0 for z in LEVELS} for k in TIERS}
    # Retain top 12 unique subsets by ROI, hit rate, and support at each target.
    # Avoid saving all low quality subsets, but count all distinct candidates.
    best=defaultdict(list)
    def keep(key,rank,record):
        a=best[key]
        if len(a)<12 or rank>a[-1][0]:
            a.append((rank,record));a.sort(key=lambda q:q[0],reverse=True)
            del a[12:]
    def assess(rule,m,source):
        nonlocal tested
        k=int(m.sum())
        if k<10:return
        key=np.packbits(m).tobytes()
        if key in seen:return
        seen.add(key);tested+=1
        pp=p[m];s=int(pp.sum());r=s/(cost*k);h=float((pp>0).mean())
        record=(rule,m.copy(),source)
        for t in TIERS:
            if k<t:continue
            for z in LEVELS:
                if r>=z:levels[str(t)][str(z)]+=1
            keep(str(t)+"_roi",(r,k,h),record)
            keep(str(t)+"_hit",(h,k,r),record)
            for z in LEVELS:
                if r>=z:keep(str(t)+"_support_"+str(z),(k,r,h),record)
    for m,rule in zip(masks,rules):assess(rule,m,"univariate")
    # Full pairs among high ROI and high hit-rate feature masks.
    for a,i in enumerate(tops):
        for j in tops[a+1:]:
            if rules[i][0][0]==rules[j][0][0] and rules[i][0][1]==rules[j][0][1]:continue
            assess(rules[i]+rules[j],masks[i]&masks[j],"pair")
    # Broader, randomized conjunction discovery; seeds are fixed.
    if len(tops)>=3:
        for _ in range(1800):
            j,k,l=rng.choice(tops,3,replace=False)
            assess(rules[j]+rules[k]+rules[l],masks[j]&masks[k]&masks[l],"triple")
    # Fit independent trees directly to realized return and hit labels.
    # This is intentionally in-sample supervised discovery, NOT a test.
    for target,y in (("return",p/cost),("hit",(p>0).astype(float))):
        for minleaf,depth in ((10,6),(30,5),(100,4)):
            if n<minleaf*2:continue
            tree=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=minleaf,random_state=18).fit(x,y)
            leaf=tree.apply(x)
            for j,rule in tree_rules(tree,names):
                assess(rule,leaf==j,"tree_"+target)
    library={};rankings={}
    for key,rr in best.items():
        rankings[key]=[]
        for rank,(rule,m,source) in rr:
            rel=np.flatnonzero(m);subset=ids[rel]
            uid=hashlib.sha256(np.packbits(m).tobytes()).hexdigest()[:24]
            if uid not in library:
                library[uid]=dict(id=uid,source=source,rule=[dict(feature=names[j],op=o,cut=c) for j,o,c in rule],
                   stats=summary(p,d,m,cost),indices=subset.tolist())
            rankings[key].append(uid)
    return dict(tested=tested,levels=levels,library=library,rankings=rankings)
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True);rows,audit,cov=load()
    fitrows=[r for r in rows if "2025-01-01"<=r[0]<"2025-09-01"]
    devrows=[r for r in rows if "2025-09-01"<=r[0]<"2025-10-01"]
    blocks={label:[r for r in rows if lo<=r[0]<hi] for label,lo,hi in (
       ("2025_Q4","2025-10-01","2026-01-01"),("2026_H1","2026-01-01","2026-07-01"),
       ("2026_H2_available","2026-07-01","2026-11-01"))}
    print("LIB_SPLITS",json.dumps({"fit":len(fitrows),"dev":len(devrows),**{k:len(v) for k,v in blocks.items()}}),flush=True)
    raw=np.concatenate([r[3][1] for r in fitrows]);mu=np.nan_to_num(np.nanmedian(raw,axis=0))
    sd=np.nan_to_num(np.maximum(np.nanstd(raw,axis=0),.01),nan=1.)
    model,_=train("line_attention",pack(fitrows,mu,sd),pack(devrows,mu,sd),17)
    rng=np.random.default_rng(18);total=0;retained=0;totals={str(k):{str(z):0 for z in LEVELS} for k in TIERS}
    reports=[];best=defaultdict(list)
    with gzip.open(OUT/"conditions.jsonl.gz","wt",encoding="utf8") as f,gzip.open(OUT/"race_portfolios.jsonl.gz","wt",encoding="utf8") as g:
        for label,rr in blocks.items():
            if not rr:continue
            data=pack(rr,mu,sd);p=predictions(model,data);names,X=feature_table(rr,data,p)
            ps=policies(rr,p);days=np.array([r[0] for r in rr])
            # Save all historical portfolio outcomes for subsequent overlap analysis.
            # No actual ticket purchase, these are historical accounting records.
            for i,r in enumerate(rr):
                g.write(json.dumps(dict(period=label,index=i,race_id=r[2],day=r[0],
                   portfolios=[dict(market=m,points=k,tickets=v["tickets"][i],payout=int(v["paid"][i]))
                     for (m,k),v in ps.items() if v["ok"][i]]),ensure_ascii=False)+"\n")
            for (m,k),v in ps.items():
                x=np.column_stack([X,v["x"]]);ns=names+["portfolio_top","portfolio_sum","portfolio_last","portfolio_gap","market_probability_std","candidate_count"]
                res=search(x,ns,v["paid"],days,v["ok"],100*k,rng)
                if res is None:continue
                total+=res["tested"];retained+=len(res["library"])
                for t,a in res["levels"].items():
                    for z,count in a.items():totals[t][z]+=count
                top={}
                for key,ids in res["rankings"].items():
                    if not ids:continue
                    a=res["library"][ids[0]]
                    slim={k:v for k,v in a.items() if k!="indices"}
                    top[key]=slim
                    best[key].append(dict(period=label,market=m,points=k,**slim))
                info=dict(period=label,market=m,points=k,eligible=int(v["ok"].sum()),
                      tested=res["tested"],retained=len(res["library"]),levels=res["levels"],
                      top=top)
                reports.append(info)
                print("LIB_GROUP",json.dumps({k:v for k,v in info.items() if k!="top"},ensure_ascii=False),flush=True)
                for a in res["library"].values():
                    f.write(json.dumps(dict(period=label,market=m,points=k,**a),ensure_ascii=False)+"\n")
            del ps,p,X,data
    leaderboard={}
    for key,a in best.items():
        if key.endswith("_roi"):fn=lambda r:(r["stats"]["roi"],r["stats"]["races"])
        elif key.endswith("_hit"):fn=lambda r:(r["stats"]["hit_rate"],r["stats"]["races"])
        else:fn=lambda r:(r["stats"]["races"],r["stats"]["roi"])
        leaderboard[key]=sorted(a,key=fn,reverse=True)[:20]
    payload=dict(status="COMPLETE",research_only=True,real_wagers=False,
       total_unique_candidates_within_group=total,retained_records=retained,levels=totals,
       leaderboard=leaderboard,groups=reports,audit=audit,
       limitations=["All three periods used as discovery, not validation. Intentional outcome-dependent selection and multiple testing.",
          "Same race subset can occur across market/point/period groups; counts not independent.",
          "Only probability-ranked tickets, 2-5 points; no odds input; no live quote evidence.",
          "Wide probabilities sum to three and multiple tickets can pay; frame markets only nine riders.",
          "Top 12 records per ranking retained per group, not all qualifying subsets.",
          "Selected statistics are descriptive historical accounting, not evidence of future returns.",
          "No actual wagers, no production changes."])
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
    print("LIB_TOTAL",json.dumps({"tested":total,"retained":retained,"levels":totals,
          "top":{k:v[:3] for k,v in leaderboard.items()}},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
