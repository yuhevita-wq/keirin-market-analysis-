"""Frozen DFL trifecta historical allocation audit. No live wagering."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import argparse,json,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import five_new_theories as dfl
import fifteen_theories as core
import market_formulas as mf

M="3rentan"
B=50 # 100-yen units
TARGET=5000 # break-even qualifies; no hit may return below budget
HAIRCUTS=(0.,.1,.2,.3)
MODES=("dutch","ev","log_utility")
PERIODS=("2024 H2 policy selection",*mf.PERIODS[3:])
FROZEN=Path("five-theories-results/3rentan.json")
def allocation(p,o,haircut,mode):
    # quote -> conservative integer yen per 100 yen. Never use winning outcome.
    low=np.floor(o*100*(1-haircut)+1e-8).astype(np.int64)
    if np.any(low<=0):return None
    w=np.maximum(1,(TARGET+low-1)//low)
    if w.sum()>B:return None
    ev=p*o
    for _ in range(B-int(w.sum())):
        if mode=="dutch":
            # max-min payout, integer water filling.
            i=int(np.argmin(w*low))
        elif mode=="ev":
            # linear expected-return optimum subject to each winning payout floor.
            i=int(np.argmax(p*low))
        elif mode=="log_utility":
            # conditional log payoff: diminishing marginal value of concentration.
            i=int(np.argmax(p*np.log1p(1/w)))
        else:raise ValueError(mode)
        w[i]+=1
    assert w.sum()==B and np.all(w>=1) and np.all(w*low>=TARGET)
    return w
def smoke():
    p=np.array([.1,.2,.03]);o=np.array([4.,8.,30.])
    for h in HAIRCUTS:
        for mode in MODES:
            w=allocation(p,o,h,mode)
            assert w is not None and w.sum()==50 and np.min(w*np.floor(o*100*(1-h)+1e-8))>=TARGET
    assert allocation(np.ones(2)/2,np.array([1.1,1.1]),0.,"dutch") is None
    assert allocation(np.ones(51)/51,np.ones(51)*100,0.,"ev") is None
    print("SMOKE_OK",flush=True)
def summary(rows,eligible):
    if not rows:return {"races":0,"eligible":eligible,"roi":None,"trigami":0}
    # stake, actual return, hit, loss-on-hit, points, quoted floor, expected return, original equal stake, original return, original trigami
    v=np.array(rows,float);s=v.sum(0)
    return {"races":len(v),"eligible":eligible,"participation":len(v)/eligible,"stake_yen":int(s[0]),"return_yen":int(s[1]),"profit_yen":int(s[1]-s[0]),"roi":float(s[1]/s[0]),"hits":int(s[2]),"hit_rate":float(s[2]/len(v)),"trigami":int(s[3]),"trigami_per_hit":float(s[3]/s[2]) if s[2] else None,"points_per_race":float(s[4]/len(v)),"minimum_quote_stress_payout_yen":int(v[:,5].min()),"model_expected_roi_at_quote":float(s[6]/s[0]),"matched_original_equal_roi":float(s[8]/s[7]),"matched_original_equal_trigami":int(s[9]),"strict_historical_pass":bool(s[3]==0),"worst_hit_net_yen":int(np.min(v[v[:,2]>0,1]-v[v[:,2]>0,0])) if s[2] else None}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--smoke",action="store_true");a=ap.parse_args();smoke()
    if a.smoke:return
    ref=json.loads(FROZEN.read_text());beta=np.asarray(ref["fit"]["decision_focused"]["coef"],np.float32)
    assert ref["archive_races"]==83588 and ref["calibration_mix"]["decision_focused"]==1
    frozen={"periods":{k:v["atomic/1.0"] for k,v in ref["methods"]["decision_focused"]["curves"].items()}}
    rows=defaultdict(list);original=defaultdict(list);counts=Counter();audit=defaultdict(list);audit_examples=defaultdict(list)
    daily=defaultdict(lambda:defaultdict(lambda:np.zeros(2)));reasons=defaultdict(Counter)
    for row in core.ordered_rows("2024-07-01","2026-10-31"):
        c=core.race_input(row);h,pay,_=core.actual(row,c,M);day=row["features"]["race"]["race_date"]
        period="2024 H2 policy selection" if day<"2025-01-01" else mf.PERIODS[mf.period(day)]
        counts[period]+=1
        q=c["p"][M];o=c["odds"][M][:,0];x,_,_=dfl.target_features(c,M)
        p=dfl.normp(dfl.soft(dfl.log(q)+x@beta),M)
        core.validate(p,M)
        win=int(np.flatnonzero(h)[0]);actual=int(round(pay[win]*100));quote=float(o[win])
        audit[period].append([actual/(quote*100),actual-quote*100,float(c["odds"][M][win,1]-quote)])
        if len(audit_examples[period])<8:
            audit_examples[period].append({"race_id":row["race_id"],"combination":c["keys"][M][win],"quote":quote,"actual_yen":actual,"ratio":actual/(quote*100),"price_phase":row["price_phase"]})
        ix=np.flatnonzero(p*o>=1.)
        if len(ix)<2:
            reasons[period]["frozen_no_selection"]+=1;continue
        pp,oo=p[ix],o[ix];hit=int(win in ix);n=len(ix)
        orig_stake=n*100;orig_ret=actual if hit else 0;orig_bad=int(hit and orig_ret<orig_stake)
        original[period].append([orig_stake,orig_ret,hit,orig_bad,n])
        j=int(np.searchsorted(ix,win)) if hit else None
        for haircut in HAIRCUTS:
            # same feasible race set for all three allocation objectives.
            for mode in MODES:
                key=(period,haircut,mode);w=allocation(pp,oo,haircut,mode)
                if w is None:
                    reasons[period]["infeasible_"+str(haircut)+"_"+mode]+=1;continue
                stake=B*100;ret=int(w[j])*actual if hit else 0
                stress=int(np.min(w*np.floor(oo*100*(1-haircut)+1e-8)))
                bad=int(hit and ret<stake)
                assert stress>=TARGET
                rows[key].append([stake,ret,hit,bad,n,stress,float(np.sum(w*pp*oo)*100),orig_stake,orig_ret,orig_bad])
                daily[key][day]+=np.array([stake,ret])
        if counts[period]%2000==0:print("READ",period,counts[period],flush=True)
    out={"dataset_version":"ordered-odds-v2-20261212","fixed_comparison_threshold":1.0,"frozen_model":True,"budget_yen":B*100,"minimum_stress_payout_yen":TARGET,"primary_haircut":0.0,"counts":dict(counts),"periods":{},"audit_examples":dict(audit_examples)}
    combined=defaultdict(list)
    for period in PERIODS:
        if period not in counts:continue
        v=np.asarray(original[period],float).reshape(-1,5);s=v.sum(0);r=frozen["periods"][period]
        # Exact baseline replay required before interpreting any allocated ROI.
        assert len(v)==r["races"] and int(s[0])==r.get("stake_yen",0) and int(s[1])==r.get("return_yen",0) and int(s[2])==r.get("hit_races",0),(period,s,r)
        assert counts[period]==r["eligible_races"]
        ad=np.array(audit[period]);ratio=ad[:,0]
        item={"baseline":{"races":len(v),"stake_yen":int(s[0]),"return_yen":int(s[1]),"roi":float(s[1]/s[0]) if s[0] else None,"hits":int(s[2]),"hit_rate":float(s[2]/len(v)) if len(v) else None,"trigami":int(s[3]),"points_per_race":float(s[4]/len(v)) if len(v) else None},"audit":{"n":len(ad),"exact_match":int(np.sum(np.abs(ad[:,1])<.001)),"within_10_yen":int(np.sum(np.abs(ad[:,1])<=10.000001)),"quote_is_range":int(np.sum(ad[:,2]>.001)),"actual_quote_ratio_quantiles":np.quantile(ratio,[0,.001,.01,.05,.1,.25,.5,.75,.9,.99,1]).tolist(),"actual_below_80pct_quote":int(np.sum(ratio<.8))},"reasons":dict(reasons[period]),"allocation":{}}
        for haircut in HAIRCUTS:
            for mode in MODES:
                key=(period,haircut,mode);rr=rows[key]
                item["allocation"][str(haircut)+"/"+mode]=summary(rr,counts[period])
                if rr:
                    aa=np.array([daily[key][d] for d in sorted(daily[key])]);net=np.r_[0,np.cumsum(aa[:,1]-aa[:,0])]
                    item["allocation"][str(haircut)+"/"+mode]["daily_max_drawdown_yen"]=int(np.max(np.maximum.accumulate(net)-net))
                    if period in mf.PERIODS[3:6]:combined[haircut,mode].extend(rr)
        out["periods"][period]=item
        print("PERIOD",period,json.dumps(item["baseline"]),flush=True)
    out["primary_combined"]={str(h)+"/"+m:summary(combined[h,m],sum(counts[p] for p in mf.PERIODS[3:6])) for h in HAIRCUTS for m in MODES}
    out["strict_note"]="No ex-post removal; any actual loss-on-hit fails. Quote floor is conditional, not a guarantee of future pari-mutuel payouts. Misses remain full losses."
    Path("dfl-allocation-results").mkdir(exist_ok=True)
    Path("dfl-allocation-results/summary.json").write_text(json.dumps(out,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("DONE",json.dumps(out["primary_combined"]),flush=True)
if __name__=="__main__":main()
