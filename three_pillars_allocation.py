"""Allocation diagnostics for three frozen models. No training or live wagering."""
import json
from collections import defaultdict,Counter
from pathlib import Path
from itertools import combinations
import numpy as np
from keirin_data import iter_races
from market_formulas import period,PERIODS
from three_pillars_inference import score,CONFIG

IDS=[s["id"] for s in CONFIG["models"]]
PS=list(PERIODS[3:7])
OCT=PERIODS[7]
OUT=Path("allocation-results")
# arrays: selected tickets, payout yen, winning tickets
def blank():return np.zeros((3,3),np.int64)
def metrics(a):
    t,y,h=a.sum(axis=0)
    return dict(tickets=int(t),stake_yen=int(t)*100,return_yen=int(y),hits=int(h),roi=float(y/(t*100)) if t else None)
def correlation(a,b):
    return float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else None
def pairs(A):
    net=A[:,:,1]-100*A[:,:,0]
    out={}
    for i,j in combinations(range(3),2):
        jointly=(A[:,i,0]>0)&(A[:,j,0]>0)
        a,b=net[:,i],net[:,j]
        out[IDS[i]+"__"+IDS[j]]={"observations":len(A),"joint_active":int(jointly.sum()),
            "correlation_all":correlation(a,b),"correlation_joint_active":correlation(a[jointly],b[jointly]),
            "joint_loss":int(((a<0)&(b<0)).sum()),"joint_profit":int(((a>0)&(b>0)).sum()),
            "opposite_sign":int(((a*b)<0).sum())}
    return out
def portfolio(A,w,dedup=None):
    cost=A[:,:,0]@w*100
    ret=A[:,:,1]@w
    if dedup is not None:
        # One ticket per identical trio combination in this unweighted comparison.
        cost=cost-dedup[:,0]*100
        ret=ret-dedup[:,1]
    net=ret-cost;cum=np.r_[0,np.cumsum(net)]
    dd=np.maximum.accumulate(cum)-cum
    stake=float(cost.sum());roi=float(ret.sum()/stake) if stake else None
    # Day-block bootstrap, preserving serial dependence within seven-day blocks.
    # Exploratory interval, not simultaneous or prospective guarantee.
    interval=None
    if len(A)>=28 and stake>0:
        rng=np.random.default_rng(61211)
        index=(rng.integers(0,len(A),size=(2000,(len(A)+6)//7,1))+np.arange(7)[None,None,:])%len(A)
        index=index.reshape(2000,-1)[:,:len(A)]
        c=cost[index].sum(1);r=ret[index].sum(1);valid=c>0
        if valid.sum()>100:interval=np.quantile(r[valid]/c[valid],[.025,.975]).tolist()
    return {"stake":stake,"return":float(ret.sum()),"roi":roi,"net":float(net.sum()),
        "max_drawdown":float(dd.max()),"max_drawdown_per_10000_staked":float(dd.max()/stake*10000) if stake else None,
        "daily_net_sd":float(net.std()),"loss_days":int((net<0).sum()),"profit_days":int((net>0).sum()),
        "active_days":int((cost>0).sum()),"exploratory_block_bootstrap_95":interval}
def main():
    assert IDS==["cross_logit_trio","cross_logit_wide","rulsif_trio"]
    daily=defaultdict(blank);races=defaultdict(list);by_period=defaultdict(blank)
    participation=Counter();overlap=defaultdict(lambda:np.zeros((3,3),np.int64))
    shared_daily=defaultdict(lambda:np.zeros(3,np.int64));seen=0;seen_by=Counter()
    for row in iter_races("2025-01-01","2026-10-31"):
        day=row["features"]["race"]["race_date"];p=PERIODS[period(day)]
        pre={k:row[k] for k in ("race_id","features","final_odds","price_phase")}
        out=score(pre);assert [s["id"] for s in out["pillars"]]==IDS
        A=blank();sets=[]
        for i,s in enumerate(out["pillars"]):
            ts={t["selection"] for t in s["tickets"]}
            assert len(ts)==len(s["tickets"])
            pay=row["labels"]["payout_yen"][s["market"]]
            A[i]=[len(ts),sum(pay.get(k,0) for k in ts),sum(k in pay for k in ts)]
            participation[(p,i)]+=bool(ts);sets.append(ts)
        shared=sets[0]&sets[2]
        pay=row["labels"]["payout_yen"]["3renpuku"]
        for i,ss in enumerate((sets[0]-sets[2],shared,sets[2]-sets[0])):
            overlap[p][i]+=[len(ss),sum(pay.get(k,0) for k in ss),sum(k in pay for k in ss)]
        shared_daily[day]+=[len(shared),sum(pay.get(k,0) for k in shared),sum(k in pay for k in shared)]
        daily[day]+=A;by_period[p]+=A;races[p].append(A);seen+=1;seen_by[p]+=1
        if seen%5000==0:print("PROGRESS",seen,flush=True)
    # Verify frozen replay against original period results; stop before reporting differences.
    for i,s in enumerate(CONFIG["models"]):
        ref=json.loads(Path("formula-results",s["market"]+".json").read_text())
        for p in PS+[OCT]:
            v=ref["results"][s["formula"]]["periods"][p]["curves"][str(float(s["threshold"]))]
            assert by_period[p][i].tolist()==[v["tickets"],v.get("return_yen",0),v["hits"]]
            assert participation[p,i]==v["races"]
    print("BASELINE_REPLAY_OK",seen,flush=True)
    # Normalize all hypothetical portfolios to the same 2025 H1 reference turnover.
    # These are fractional simulation units, not actionable stake recommendations.
    ref=by_period[PS[0]][:,0].astype(float)
    assert np.all(ref>0)
    weights={"equal_per_ticket":np.ones(3),"equal_model_reference":1/ref,
        "without_sparse_model":np.array([1.,1.,0.]),"deduplicated_equal_ticket":np.ones(3)}
    fixed={}
    for k,w in weights.items():
        # For dedup reference subtract repeated trio tickets before scaling.
        count=float(ref@w)-(overlap[PS[0]][1,0] if k=="deduplicated_equal_ticket" else 0)
        fixed[k]=w*ref.sum()/count
    result={"scope":"2025 Jan to 2026 Sep; October separately due to coverage",
        "frozen_model_version":CONFIG["version"],"races_read":seen,"period_races":dict(seen_by),
        "reference_ticket_counts":ref.tolist(),"reference_fixed_weights":{k:v.tolist() for k,v in fixed.items()},
        "limitations":["Historical final odds and already reviewed evaluation periods, no untouched prospective validation",
          "Fractional fixed weights only for comparison; no actual stake recommendations",
          "Sparse RuLSIF sample and multiple retrospective comparisons limit inference",
          "Daily P&L drawdown not actual bankroll drawdown or intraday risk",
          "Block bootstrap intervals exploratory, unadjusted; no claims of profit"],
        "periods":{}}
    for p in PS+[OCT,"pooled_2025_to_2026_sep"]:
        active=PS if p.startswith("pooled") else [p]
        days=sorted(d for d in daily if PERIODS[period(d)] in active)
        A=np.stack([daily[d] for d in days]);D=np.stack([shared_daily[d] for d in days])
        R=np.concatenate([np.stack(races[x]) for x in active])
        O=sum((overlap[x] for x in active),np.zeros((3,3),np.int64))
        result["periods"][p]={"days":len(days),"races":len(R),
            "model_metrics":{IDS[i]:metrics(R[:,i,:]) for i in range(3)},
            "overlap_trio":{"cross_only":metrics(O[0:1]),"shared":metrics(O[1:2]),"rulsif_only":metrics(O[2:3])},
            "daily_correlations":pairs(A),"race_correlations":pairs(R),
            "portfolios":{k:portfolio(A,w,D*w[0] if k=="deduplicated_equal_ticket" else None) for k,w in fixed.items()}}
    OUT.mkdir(exist_ok=True)
    (OUT/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    print("ALLOCATION_RESULT",json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
