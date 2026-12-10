"""V9 deduction-first probability audit. No holdout outcomes, no live wagering.
Separate the market accuracy hurdle from the actual break-even hurdle.
Calibrate the V7 models on chronological 2024 forecasts and audit 2025 H1.
No imposed ticket count, race quota, odds exclusion or legacy skip.
"""
import json,os,sys
from pathlib import Path
import numpy as np
import market_first_v7 as v7
import final_study_v5 as v5
import train_odds_v4 as v4
import train_v1 as v1
import validate_v7_deduction_v8 as v8
OUT=Path("research/frame_ml/output_v9_deduction")
OUT.mkdir(parents=True,exist_ok=True)
def save(x):
    (OUT/"summary.json").write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def calibration_features(p,m,odds):
    gap=v7.log(p/m)
    price=v7.log(odds)
    return np.stack([gap,v7.log(m),gap*price,price*price,
        np.broadcast_to(v7.entropy(m)[:,None],m.shape)*gap],2)
def model(k,xm,xf,m,y,fit):
    return v7.tree(xm,y,fit) if k==1 else v7.conditional(xf,m,y,fit,.15)
def legacy(k,p,o):
    return (p*o-1)*p>=.015 if k==1 else p*o-.05*o*np.sqrt(p*(1-p))>=.85
def audit(mask,sel,p,m,o,y,cash,days):
    a=v8.stats(mask,sel,p,m,o,y,cash,days)
    b=sel&mask[:,None]
    if not b.any():return a
    s=sel[mask];yy=y[mask];cc=cash[mask]
    stake=100*s.sum(1);ret=s[np.arange(len(yy)),yy]*cc
    dates=days[mask];unique=np.unique(dates)
    net=np.array([(ret[dates==d]-stake[dates==d]).sum() for d in unique],float)
    path=np.r_[0,np.cumsum(net)]
    a["max_daily_settlement_drawdown_yen"]=float(np.max(np.maximum.accumulate(path)-path))
    a["losing_days"]=int((net<0).sum())
    # Stress settlement only, unchanged decisions. Not measured odds movement.
    a["hypothetical_payout_stress"]=[{"reduction_pct":100*h,
        "roi_pct":100*float(ret.sum()*(1-h)/stake.sum()),
        "net_yen":float(ret.sum()*(1-h)-stake.sum())} for h in (0,.005,.01,.03,.05,.10)]
    # Deduction is already in final odds, never subtract it twice.
    a["edge_buckets"]=[]
    hit=np.arange(p.shape[1])[None,:]==y[:,None]
    for lo,hi in [(0,.9),(.9,1),(1,1.05),(1.05,1.1),(1.1,1.25),(1.25,1.5),(1.5,np.inf)]:
        z=b&(p*o>=lo)&(p*o<hi)
        if z.any():
            a["edge_buckets"].append({"model_ev_range":[lo,None if not np.isfinite(hi) else hi],
                "tickets":int(z.sum()),"hits":int(hit[z].sum()),
                "predicted_roi_pct":100*float((p[z]*o[z]).mean()),
                "realized_roi_pct":100*float((hit[z]*o[z]).mean())})
    return a
def run():
    assert os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM")
    rows=[r for r in v1.records() if r["day"]<"2025-07-01"]
    target=[r for r in rows if r["day"]>="2023-01-01"]
    raw,coverage=v4.archive_join(target)
    # Previously verified global orientation, not fit on audit outcomes.
    fixed={"chosen_using_2023":{k:{"transform":"transpose" if k in ("2wakutan","2shatan") else "identity"} for k in v4.MARKETS}}
    books=v5.corrected(raw,fixed);del raw
    report={"status":"RUNNING","coverage":coverage,"markets":{},
        "protocol":{"train":"2023 first-stage and pre-2025 racecard models",
          "calibration":"2024 predictions from 2023-only market models",
          "development_audit":"2025 H1, already used by V7 for selection",
          "reserved":"2025 H2 onwards not used in this run; previously examined by V8",
          "stress":"hypothetical reductions in gross settled payout, not observed closing movement",
          "selection":"no winner chosen from audit; fixed diagnostic EV bands and thresholds, no hard ticket count or race quota",
          "scope":"historical final odds, no live betting; no double deduction"}}
    save(report)
    for k,(rs,car,direct) in v7.own_forecasts(rows,books).items():
        d=np.array([r["day"] for r in rs]);y=v1.labels(rs,k);cash=np.array([r["payout"][k-1] for r in rs])
        fit=d<"2024-01-01";cal=(d>="2024-01-01")&(d<"2025-01-01");dev=d>="2025-01-01"
        assert (int(fit.sum()),int(cal.sum()),int(dev.sum()))==(2150,2098,1064)
        o,m,cp,other,base,xm,xf=v7.build_features(rs,car,direct,books,k)
        assert np.all(np.abs(o[np.arange(len(y)),y]*100-cash)<=1)
        p24=model(k,xm,xf,m,y,fit)
        p25=model(k,xm,xf,m,y,fit|cal)
        # Calibration sees only 2024 forecasts produced by a model trained in 2023.
        raw=np.where(cal[:,None],p24,p25)
        X=calibration_features(raw,m,o)
        pred={"raw_v7":raw,"market":m}
        for reg in (.05,.25,1.0):
            pred["calibrated_"+str(reg)]=v7.conditional(X,m,y,cal,reg)
        # No claim that any calibrated model is profitable merely from log loss.
        scores={name:{"2025H1_logloss":v4.score(p[dev],y[dev]),
            "2025H1_brier":float(np.mean(np.sum((p[dev]-np.eye(p.shape[1])[y[dev]])**2,1)))} for name,p in pred.items()}
        result={"probability_scores":scores,"policies":{}}
        # Baseline must reproduce prior run exactly before any interpretation.
        a=audit(dev,legacy(k,raw,o),raw,m,o,y,cash,d)
        expected={1:(329,34,39300,43640),2:(236,72,25700,29070)}[k]
        assert tuple(a[q] for q in ("races","hits","stake_yen","payout_yen"))==expected,(k,a)
        result["policies"]["unchanged_v7"]=a
        for name,p in pred.items():
            for t in (1.,1.05,1.10,1.20):
                sel=p*o>=t
                result["policies"][name+"_ev_"+str(t)]=audit(dev,sel,p,m,o,y,cash,d)
        result["deduction_summary"]={
          "normalized_market_return_pct":100*float((m[dev]*o[dev]).mean()),
          "required_relative_market_uplift_pct":100*float((1/(m[dev]*o[dev])-1).mean())}
        market="2枠単" if k==1 else "2枠複"
        report["markets"][market]=result
        print("V9_MARKET",market,json.dumps(result,ensure_ascii=False),flush=True)
        save(report)
    report["status"]="COMPLETE";save(report);print("V9_COMPLETE",flush=True)
if __name__=="__main__":
    if "--selftest" in sys.argv:
        o=np.array([[2.,3.,6.]])
        m=v7.norm(1/o)
        assert np.allclose(m.sum(1),1)
        assert np.allclose((1/o)/m,(1/o).sum(1)[:,None])
        assert calibration_features(m,m,o).shape==(1,3,5)
        print("SELFTEST_OK")
    else:run()
