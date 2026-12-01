"""Phase 8: isolated retrospective exposure/risk analysis of frozen phase 7.
No live recommendation or wager. No stake escalation: exactly four 100-yen
tickets per selected race; only daily budget/reserve are varied.
Bootstrap is a dependence-aware sensitivity exercise, not evidence of future returns.
"""
from parimutuel import load,join,fit,examples,train_gate,scored
from race_gate import flat
from phase1 import STARTS,TARGET
from datetime import date,timedelta
from collections import defaultdict
from pathlib import Path
import itertools,json,math
import numpy as np

OUT=Path("capital-allocation-results")
KEY=("3連単","combined",4,"residual_gate")
CUTOFF=1.
UNIT=400
DAYS=90
# Explicit research grid; no user-approved spending rules implied.
FRACTIONS=(.05,.10,.20,.30,.40,.50,.75,1.)
RESERVES=(0.,.25,.50,.75)
LOCKS=(0.,.25,.50,.75,1.)
SEED=20261201
def ledger(rows,first,last):
    by=defaultdict(list)
    for s,d,t,rid,m,k,p,f,keys in rows:
        if k!=4 or m!="3連単":raise RuntimeError("frozen strategy changed")
        if s>=CUTOFF:by[d].append((t,rid,int(p)))
    out=[];d=first
    while d<=last:
        out.append(tuple(x[2] for x in sorted(by[d.isoformat()])))
        d+=timedelta(days=1)
    return out
def sim(sequence,initial,policy):
    frac,reserve,lock=policy
    cash=peak=initial;stake=pay=races=hits=0;dd=0;days_used=0;reach_day=None;min_reserve=initial;ever_insufficient=False
    for d,day in enumerate(sequence,1):
        # Only settled starting balance and prior peak. No intraday payout
        # reuse and no reordering using later races, prices, or results.
        protected=math.floor(initial*reserve+max(0,peak-initial)*lock)
        limit=max(0,min(cash-protected,math.floor(cash*frac)))
        n=min(len(day),limit//UNIT)
        win=sum(day[:n]);spent=n*UNIT
        cash=cash-spent+win
        if n:days_used+=1
        stake+=spent;pay+=win;races+=n;hits+=sum(x>0 for x in day[:n])
        peak=max(peak,cash);dd=max(dd,peak-cash);min_reserve=min(min_reserve,cash)
        ever_insufficient|=cash<UNIT
        if cash>=TARGET:reach_day=d;break
    assert cash==initial-stake+pay and cash>=0
    return dict(ending=cash,peak=peak,stake=stake,payout=pay,races=races,hits=hits,active_days=days_used,reach=reach_day is not None,reach_day=reach_day,unaffordable=cash<UNIT,ever_unaffordable=ever_insufficient,max_drawdown=dd,minimum_settled_cash=min_reserve,roi=pay/stake if stake else None)
def summary(sims,initial):
    n=len(sims);stake=sum(x["stake"] for x in sims);pay=sum(x["payout"] for x in sims)
    vals=np.array([x["ending"] for x in sims],float)
    return dict(paths=n,reach_rate=sum(x["reach"] for x in sims)/n,unaffordable_rate=sum(x["unaffordable"] for x in sims)/n,active_rate=sum(x["races"]>0 for x in sims)/n,positive_rate=float((vals>initial).mean()),median_ending=float(np.median(vals)),mean_ending=float(vals.mean()),p10_ending=float(np.quantile(vals,.10)),max_peak=max(x["peak"] for x in sims),median_drawdown=float(np.median([x["max_drawdown"] for x in sims])),median_races=float(np.median([x["races"] for x in sims])),aggregate_roi=pay/stake if stake else None,stake=stake,payout=pay)
def bootstrap(days,n=128):
    if len(days)<14:raise RuntimeError("too few calibration days")
    rng=np.random.default_rng(SEED)
    # Blocks of consecutive calendar days, not individual tickets.
    return [[days[k] for start in rng.integers(0,len(days)-6,size=math.ceil(DAYS/7)) for k in range(start,start+7)][:DAYS] for _ in range(n)]
def windows(days,step):
    return [days[i:i+DAYS] for i in range(0,len(days)-DAYS+1,step)]
def evaluate(days,initial,policy):
    return dict(continuous=sim(days,initial,policy),nonoverlap=summary([sim(s,initial,policy) for s in windows(days,DAYS)],initial),overlap_sensitivity=summary([sim(s,initial,policy) for s in windows(days,7)],initial))
def main():
    OUT.mkdir(exist_ok=True);raw,ca,cov=load();rows,audit=join(raw);del raw
    fitrows=[r for r in rows if r[0]<"2025-07-01"]
    gate=[r for r in rows if "2025-07-01"<=r[0]<"2025-10-01"]
    val=[r for r in rows if "2025-10-01"<=r[0]<"2026-01-01"]
    test=[r for r in rows if "2026-01-01"<=r[0]<"2026-07-01"]
    if min(map(len,(fitrows,gate,val,test)))<500:raise RuntimeError("insufficient matched coverage")
    models=fit(fitrows)
    ex,_,_=examples(gate,models,"gate_fit");gates=train_gate(ex);del ex
    ex,_,_=examples(val,models,"allocation_fit");vr=scored(ex,gates)[KEY];del ex
    ex,_,_=examples(test,models,"allocation_test");tr=scored(ex,gates)[KEY];del ex
    vm=flat([r for r in vr if r[0]>=CUTOFF]);tm=flat([r for r in tr if r[0]>=CUTOFF])
    print("ALLOCATION_REPLAY",json.dumps({"validation":vm,"test":tm},ensure_ascii=False),flush=True)
    # Detect any environment/model drift before attributing changes to allocation.
    expected=(1187,474800,496640,3402,1360800,1328760)
    actual=(vm["races"],vm["stake"],vm["payout"],tm["races"],tm["stake"],tm["payout"])
    if actual!=expected:raise RuntimeError("phase 7 reproduction mismatch; allocation comparison invalid")
    vd=ledger(vr,date(2025,10,1),date(2025,12,31));td=ledger(tr,date(2026,1,1),date(2026,6,30));del rows,vr,tr
    boot=bootstrap(vd);grid=list(itertools.product(FRACTIONS,RESERVES,LOCKS));no=(0.,0.,0.);full=(1.,0.,0.)
    report={}
    for initial in STARTS:
        scored_grid=[]
        for policy in [no,*grid]:
            met=summary([sim(b,initial,policy) for b in boot],initial)
            # No-bet can win. No capital objective is claimed fulfilled at zero reach.
            row=dict(policy=policy,validation_bootstrap=met,validation_observed=sim(vd,initial,policy))
            scored_grid.append(row)
        def rank(a):
            m=a["validation_bootstrap"]
            return (m["reach_rate"],m["median_ending"],m["p10_ending"],-m["unaffordable_rate"],m["mean_ending"])
        best=max(scored_grid,key=rank)
        active=[a for a in scored_grid if a["validation_bootstrap"]["active_rate"]>=.95]
        active_best=max(active,key=rank) if active else None
        refs={"unrestricted":full,"no_bet":no,"learned":tuple(best["policy"])}
        if active_best:refs["active_diagnostic"]=tuple(active_best["policy"])
        res={}
        for label,p in refs.items():
            res[label]={"policy":{"daily_fraction":p[0],"initial_reserve_fraction":p[1],"peak_gain_lock_fraction":p[2]},"validation_observed":sim(vd,initial,p),"validation_bootstrap":summary([sim(b,initial,p) for b in boot],initial),"test":evaluate(td,initial,p)}
            print("ALLOCATION_RESULT",initial,label,json.dumps(res[label],ensure_ascii=False),flush=True)
        report[str(initial)]={"policies":res,"validation_grid":scored_grid}
    payload={"status":"COMPLETE","research_only":True,"real_wagers":False,"model_frozen":KEY,"score_cutoff":CUTOFF,"replay_exact":True,"flat_validation":vm,"flat_test":tm,"audit":audit,"initial":[1000,5000],"unit_yen":100,"race_cost_yen":UNIT,"target":TARGET,"allocation_grid":{"daily_fraction":FRACTIONS,"initial_reserve":RESERVES,"peak_gain_lock":LOCKS},"validation_bootstrap_paths":len(boot),"report":report,"limitations":["2025 Oct-Dec used for phase 7 validation and allocation selection; bootstrap paths not independent","2026 H1 already examined; not a fresh holdout","fixed final quotes, no live preclose verification","7-day bootstrap blocks are a modeling choice, not empirical guarantee","no-bet benchmark; allocation cannot turn a negative expected-value bet into positive expected value by itself","no production changes"]}
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
