"""Phase19: cross-period audit of archived Phase18 discovery library.
All periods have previously been inspected; no pristine holdout claim.
Forward-only and all-period descriptive results reported separately.
Research only, no live purchases or deployment.
"""
from discovery_library import policies,summary,feature_table,pack,train,predictions,load
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch,json,gzip,itertools
SRC=Path("phase18-archive")
OUT=Path("capital-recurrence-results")
PERIODS=("2025_Q4","2026_H1","2026_H2_available")
def readlines(name):
    with gzip.open(SRC/name,"rt",encoding="utf8") as f:
        return [json.loads(l) for l in f]
def evaluate(v,days,mask,k):
    if not mask.any():return dict(races=0,roi=None)
    return summary(v["paid"],days,mask,100*k)
def safe_roi(r):
    return r["roi"] if r["roi"] is not None else 0.
def direction_signature(r):
    # Discard redundant nested comparisons with same feature/direction.
    return tuple(sorted(set((x["feature"],"low" if x["op"]=="le" else "high") for x in r["rule"])))
def exact_signature(r):
    z={}
    for x in r["rule"]:
        f,o,c=x["feature"],x["op"],x["cut"]
        key=(f,o)
        z[key]=min(c,z.get(key,c)) if o=="le" else max(c,z.get(key,c))
    return (r["market"],r["points"],tuple(sorted((f,o,c) for (f,o),c in z.items())))
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    rules=readlines("conditions.jsonl.gz")
    archived=readlines("race_portfolios.jsonl.gz")
    assert len(rules)==8514,len(rules)
    rows,audit,cov=load()
    fitrows=[r for r in rows if "2025-01-01"<=r[0]<"2025-09-01"]
    devrows=[r for r in rows if "2025-09-01"<=r[0]<"2025-10-01"]
    blocks={label:[r for r in rows if lo<=r[0]<hi] for label,lo,hi in (
       ("2025_Q4","2025-10-01","2026-01-01"),("2026_H1","2026-01-01","2026-07-01"),
       ("2026_H2_available","2026-07-01","2026-11-01"))}
    raw=np.concatenate([r[3][1] for r in fitrows]);mu=np.nan_to_num(np.nanmedian(raw,axis=0))
    sd=np.nan_to_num(np.maximum(np.nanstd(raw,axis=0),.01),nan=1.)
    model,_=train("line_attention",pack(fitrows,mu,sd),pack(devrows,mu,sd),17)
    data={};archive_by=defaultdict(list)
    for a in archived:archive_by[a["period"]].append(a)
    for label,rr in blocks.items():
        d=pack(rr,mu,sd);p=predictions(model,d);names,X=feature_table(rr,d,p)
        ps=policies(rr,p);days=np.array([r[0] for r in rr])
        ar=archive_by[label];assert len(ar)==len(rr)
        mismatches=0;checked=0
        for i,a in enumerate(ar):
            assert a["index"]==i and str(a["race_id"])==str(rr[i][2]) and a["day"]==rr[i][0]
            for v in a["portfolios"]:
                q=ps[v["market"],v["points"]];checked+=1
                if not q["ok"][i] or [list(t) for t in q["tickets"][i]]!=v["tickets"] or int(q["paid"][i])!=v["payout"]:mismatches+=1
        print("REC_REPLAY",label,json.dumps(dict(races=len(rr),checked_portfolios=checked,mismatches=mismatches)),flush=True)
        # A mismatch means comparisons cannot be attributed to the exact
        # archived rule generator. Stop rather than silently substituting.
        if mismatches:raise RuntimeError("Phase18 portfolio replay mismatch")
        ns=names+["portfolio_top","portfolio_sum","portfolio_last","portfolio_gap","market_probability_std","candidate_count"]
        data[label]=(X,ps,days,ns)
    records=[];mismatch=[];cache={};masks_by={}
    for r in rules:
        m,k=r["market"],r["points"];origin=r["period"];sig=exact_signature(r)
        if sig not in cache:
            result={};masks={}
            for label,(X,ps,days,ns) in data.items():
                v=ps[m,k];x=np.column_stack([X,v["x"]]);mask=v["ok"].copy()
                for z in r["rule"]:
                    a=x[:,ns.index(z["feature"])].astype(np.float64);c=z["cut"]
                    if z["op"]=="le":mask&=a<=c
                    elif z["op"]=="ge":mask&=a>=c
                    elif z["op"]=="gt":mask&=a>c
                    else:raise ValueError(z["op"])
                masks[label]=np.flatnonzero(mask)
                result[label]=evaluate(v,days,mask,k)
            cache[sig]=(result,masks)
        result,masks=cache[sig]
        if not np.array_equal(masks[origin],np.asarray(r["indices"])):
            mismatch.append(dict(id=r["id"],period=origin,market=m,points=k,
                 archived_count=len(r["indices"]),replayed_count=len(masks[origin])))
            continue
        a=result[origin]
        assert a["payout"]==r["stats"]["payout"] and a["races"]==r["stats"]["races"]
        future=PERIODS[PERIODS.index(origin)+1:]
        forward=[result[p] for p in future]
        # Combine by actual stake, never average percentages.
        fstake=sum(x.get("stake",0) for x in forward);fpaid=sum(x.get("payout",0) for x in forward)
        out=dict(id=r["id"],origin=origin,market=m,points=k,source=r["source"],rule=r["rule"],
            signature=[list(x) for x in direction_signature(r)],origin_stats=a,periods=result,
            forward=dict(periods=list(future),races=sum(x["races"] for x in forward),
                stake=fstake,payout=fpaid,roi=fpaid/fstake if fstake else None),
            future_count=len(future))
        records.append(out)
        masks_by[(origin,m,k,r["id"])]=masks
    print("REC_COUNTS",json.dumps(dict(archived=len(rules),exact_rule_count=len(cache),matched=len(records),
        mismatch=len(mismatch),mismatch_examples=mismatch[:5])),flush=True)
    # Descriptive thresholds, separately for origin and subsequent periods.
    # No rule is selected for deployment. Each repeated look is acknowledged.
    tables={};eligible=[]
    for floor in (1.,1.5,2.,3.):
        for n in (10,30,100):
            key=f"{floor}_{n}"
            base=[r for r in records if r["origin_stats"]["roi"]>=floor and r["origin_stats"]["races"]>=n]
            earlier=[r for r in base if r["future_count"] and r["forward"]["races"]>=n]
            every=[r for r in earlier if all(r["periods"][p]["races"]>=n for p in r["forward"]["periods"])]
            allthree=[r for r in base if all(r["periods"][p]["races"]>=n for p in PERIODS)]
            tables[key]=dict(origin_count=len(base),forward_eligible=len(earlier),
               forward_pooled_100=sum(safe_roi(r["forward"])>=1 for r in earlier),
               forward_pooled_150=sum(safe_roi(r["forward"])>=1.5 for r in earlier),
               forward_pooled_200=sum(safe_roi(r["forward"])>=2 for r in earlier),
               every_future_eligible=len(every),
               every_future_100=sum(all(safe_roi(r["periods"][p])>=1 for p in r["forward"]["periods"]) for r in every),
               every_future_150=sum(all(safe_roi(r["periods"][p])>=1.5 for p in r["forward"]["periods"]) for r in every),
               three_period_eligible=len(allthree),
               three_period_100=sum(all(safe_roi(r["periods"][p])>=1 for p in PERIODS) for r in allthree),
               three_period_150=sum(all(safe_roi(r["periods"][p])>=1.5 for p in PERIODS) for r in allthree),
               three_period_200=sum(all(safe_roi(r["periods"][p])>=2 for p in PERIODS) for r in allthree))
    print("REC_TABLES",json.dumps(tables),flush=True)
    # Classify exact forward copies and near-duplicates based on race-set
    # overlap within the same market/point group. Cross-market feature
    # repetition remains descriptive, not evidence of independence.
    def rank(r):
        return (min(safe_roi(r["periods"][p]) for p in PERIODS),
                sum(r["periods"][p]["races"] for p in PERIODS))
    def compact(r):
        return dict(origin=r["origin"],market=r["market"],points=r["points"],
          rule=r["rule"],signature=r["signature"],periods={p:{k:v for k,v in r["periods"][p].items() if k in
          ("races","roi","hit_rate","stake","payout","net","max_drawdown_yen","roi_without_biggest","longest_miss")} for p in PERIODS},
          forward=r["forward"])
    lists={};families={}
    for n in (10,30,100):
        a=[r for r in records if all(r["periods"][p]["races"]>=n for p in PERIODS)]
        a.sort(key=rank,reverse=True)
        chosen=[];unique=0
        for r in a:
            m,k=r["market"],r["points"]
            masks=masks_by[r["origin"],m,k,r["id"]]
            duplicate=False
            for q in chosen:
                if (m,k)!=(q["market"],q["points"]):continue
                other=masks_by[q["origin"],m,k,q["id"]]
                inter=sum(len(np.intersect1d(masks[p],other[p],assume_unique=True)) for p in PERIODS)
                union=sum(len(masks[p])+len(other[p]) for p in PERIODS)-inter
                if union and inter/union>=.8:duplicate=True;break
            if duplicate:continue
            chosen.append(r)
            if len(chosen)>=30:break
        lists[str(n)]=[compact(r) for r in chosen]
        # Feature signatures present across separately discovered periods,
        # count distinct market/point/origin groups rather than duplicate rules.
        f=defaultdict(set);fpos=defaultdict(set)
        for r in a:
            group=(r["origin"],r["market"],r["points"])
            for z in r["signature"]:
                t=tuple(z);f[t].add(group)
                if all(safe_roi(r["periods"][p])>=1 for p in PERIODS):fpos[t].add(group)
        families[str(n)]=[dict(feature=z[0],direction=z[1],eligible_groups=len(f[z]),
              profitable_groups=len(gs),origin_periods=sorted(set(g[0] for g in gs)),
              markets=sorted(set(g[1] for g in gs)))
            for z,gs in sorted(fpos.items(),key=lambda q:len(q[1]),reverse=True)[:30]]
        print("REC_TOP",n,json.dumps(lists[str(n)][:5],ensure_ascii=False),flush=True)
        print("REC_FAMILIES",n,json.dumps(families[str(n)][:12],ensure_ascii=False),flush=True)
    # True forward only: Q4 rules evaluated in both later periods; H1 rules
    # evaluated in H2. Their high observed values are still selected ex post.
    for origin in PERIODS[:2]:
        a=[r for r in records if r["origin"]==origin and r["origin_stats"]["roi"]>=1.5 and r["origin_stats"]["races"]>=30 and
              all(r["periods"][p]["races"]>=30 for p in r["forward"]["periods"])]
        a.sort(key=lambda r:(min(safe_roi(r["periods"][p]) for p in r["forward"]["periods"]),r["forward"]["races"]),reverse=True)
        print("REC_FORWARD",origin,json.dumps([compact(r) for r in a[:5]],ensure_ascii=False),flush=True)
    with gzip.open(OUT/"cross_period_conditions.jsonl.gz","wt",encoding="utf8") as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    (OUT/"summary.json").write_text(json.dumps(dict(status="COMPLETE",research_only=True,real_wagers=False,
        archived=len(rules),matched=len(records),mismatches=mismatch,tables=tables,top=lists,
        families=families,audit=audit,limitations=["All periods previously mined; cross-period consistency is not independent prospective validation.",
        "Archived portfolio replay exact or stop; rule membership mismatches excluded and reported.",
        "Archived 8514 records are a selected subset, not all 278367 searches.",
        "Repeated thresholds and ranking produce multiple-testing bias; no causal or profit guarantee.",
        "Market probability std feature is the neural model probability dispersion, not odds.",
        "Similarity via Jaccard 0.8 within market/points for top lists only; counts across groups overlap.",
        "No new purchase policy, no real wagers, no production changes"]),ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
