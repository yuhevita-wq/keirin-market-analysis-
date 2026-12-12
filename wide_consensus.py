"""Frozen Cross-logit and Shin-wide agreement: retrospective comparison only."""
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import norm
import market_formulas as mf
from fifteen_theories import Experiment,race_input,actual,validate
from keirin_data import iter_races
PRIMARY=mf.PERIODS[3:6]
REFERENCE=mf.PERIODS[6:8]
GROUPS=("cross_all","shin_all","cross_only","shin_only","agreement","union")
# simultaneous approximate intervals across six groups, five periods, two endpoints
mf.Z=float(norm.isf(.05/(2*len(GROUPS)*5*2)))
def main():
    w=json.loads(Path("formula-results/wide.json").read_text())
    s=json.loads(Path("fifteen-results/shin.json").read_text())
    model={"cross_logit":np.asarray(w["fit"]["cross_logit"]["coef"],np.float32)}
    assert w["fit"]["cross_logit"]["converged"]
    assert w["archive_races"]==s["source_archive_races"]==83588
    shin=Experiment("shin")
    counts=Counter();daily=defaultdict(lambda:np.zeros((len(GROUPS),8),float));overlap=Counter()
    total=0
    for row in iter_races("2025-01-01","2026-10-31"):
        day=row["features"]["race"]["race_date"];period=mf.PERIODS[mf.period(day)]
        c=race_input(row);p=shin.predict(c,day)["wide"];validate(p,"wide")
        q,lo,hi,x,h,pay,avail=mf.race_array(row,"wide")
        g={"q":q[None,:],"x":x[None,:,:],"avail":avail[None,:]}
        cross=mf.prediction("cross_logit",g,model,"wide")[0]*3
        sp=p*3
        a=(cross*lo)>=1.
        b=(sp*c["odds"]["wide"][:,0])>=1.
        masks=np.stack([a,b,a&~b,b&~a,a&b,a|b])
        assert np.array_equal(masks[2]|masks[4],a) and np.array_equal(masks[3]|masks[4],b)
        counts[period]+=1
        overlap[period,"both_races"]+=bool(a.any() and b.any())
        overlap[period,"both_races_without_shared_ticket"]+=bool(a.any() and b.any() and not (a&b).any())
        n=masks.sum(1);hit=masks@h;mq=q*3
        # For descriptive model expected hits use the originating model;
        # agreement/union use their arithmetic mean, not a fitted combined model.
        expected=np.stack([cross,sp,cross,sp,(cross+sp)/2,(cross+sp)/2])
        vals=np.stack([n>0,n,masks@mq,hit,masks@pay,hit>0,(masks*expected).sum(1),masks@(mq*lo)],1)
        daily[period,day]+=vals;total+=1
        if total%5000==0:print("READ",total,flush=True)
    result={"primary_periods":list(PRIMARY),"reference_periods":list(REFERENCE),"races_read":total,"thresholds":{"cross_logit":1.0,"shin":1.0},"shin_calibration_mix":s["mix_by_market"]["wide"],"shin_variant":"raw","groups":list(GROUPS),"periods":{},"baseline_checks":[]}
    def verify(p,name,v,ref):
        for key in ("races","tickets","hits","hit_races","stake_yen","return_yen"):
            assert v.get(key,0)==ref.get(key,0),(p,name,key,v.get(key),ref.get(key))
        result["baseline_checks"].append({"period":p,"model":name,"status":"exact_counts_and_payout_match"})
    for p in list(PRIMARY)+list(REFERENCE):
        assert counts[p]==w["period_counts"][p]
        ar=np.stack([a for (pp,d),a in sorted(daily.items()) if pp==p])
        metrics={name:mf.summarize(ar[:,i,:],counts[p]) for i,name in enumerate(GROUPS)}
        verify(p,"cross_all",metrics["cross_all"],w["results"]["cross_logit"]["periods"][p]["curves"]["1.0"])
        verify(p,"shin_all",metrics["shin_all"],s["results"]["raw"]["wide"][p]["curves"]["1.0"])
        for key in ("tickets","hits","stake_yen","return_yen"):
            assert metrics["union"].get(key,0)==sum(metrics[g].get(key,0) for g in ("cross_only","shin_only","agreement"))
        result["periods"][p]={"eligible_races":counts[p],"groups":metrics,"both_models_active_races":overlap[p,"both_races"],"both_active_no_same_ticket":overlap[p,"both_races_without_shared_ticket"]}
    ar=np.stack([a for (p,d),a in sorted(daily.items()) if p in PRIMARY])
    result["primary_pooled"]={name:mf.summarize(ar[:,i,:],sum(counts[p] for p in PRIMARY)) for i,name in enumerate(GROUPS)}
    result["limitations"]=["same previously reviewed historical periods, not prospective or untouched","final odds only","shared trifecta market inputs; agreement is not independent evidence","overlapping wide wins, actual payouts summed","no re-fitting, no threshold search, no point cap","day-cluster normal approximate simultaneous intervals; serial dependence not fully accounted for","average model expected hits for agreement/union is descriptive only"]
    out=Path("wide-consensus-results");out.mkdir(exist_ok=True)
    (out/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    print("RESULT",json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
