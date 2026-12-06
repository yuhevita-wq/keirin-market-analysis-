"""Final research lock. Compare already-fixed V20, V28 and V29 variants.
No further hyperparameter search. The historical holdout has been reused;
a positive result here is not independent evidence of future profit.
Select a conservative historical reference and package research alternatives.
"""
import json,importlib.util,hashlib
from pathlib import Path
import numpy as np
import joblib
ROOT=Path(__file__).resolve().parents[1]
OUT=Path("final_lock")
sp=importlib.util.spec_from_file_location("v29",ROOT/"finals_v20_forced_v29/train.py")
v29=importlib.util.module_from_spec(sp);sp.loader.exec_module(v29)
v28=v29.v28;v27=v28.v27
def dump(p,x):v29.dump(p,x)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fixed28(rows,model):
    s=model["spec"]
    p=v28.predict_probability(rows,s,model["probability"],s["rounds"])
    g=v28.payouts(rows,model["payout"])
    return v28.evaluate(rows,p,g,s["policy"])
def fixed29(rows,model):
    s=model["spec"];te=v29.cohort(rows)
    if s["family"]=="probability":
        p=v28.predict_probability(te,s,model["probability"],s["rounds"])
        g=v28.payouts(te,model["payout"])
        scores=[v29.score_prob(a,b,r,s["score"]) for a,b,r in zip(p,g,te,strict=True)]
    else:scores=v29.gross_predict(te,s,model["gross"])
    return v29.merge(rows,v29.policy(te,scores,s["preserve"]))
def restrict(rows,full):
    return v29.merge(rows,[r for r in full if r["forced"]>0])
def baseline(rows):return [v29.unchanged(r) for r in rows]
def stats(rr):
    return {"all":v29.audit(rr),"forced":v29.audit([r for r in rr if r["forced"]>0]),
            "sparse":v29.audit([r for r in rr if r["old_count"]<=4]),
            "natural_sparse":v29.audit([r for r in rr if r["old_count"]<=4 and r["forced"]==0])}
def same(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b,strict=True):
        assert x["rid"]==y["rid"] and x["ids"]==y["ids"],(x["rid"],x["ids"],y["ids"])
def fit28(tr,s):
    m=v28.fit_probability(tr,s)
    pm=None if s["payout"]=="frozen" else v28.payout_fit(tr,float(s["payout"]))
    return {"spec":s,"probability":m,"payout":pm}
def main():
    fs=v29.load();m28=joblib.load("v28_report/research_model.joblib");m29=joblib.load("v29_report/research_model.joblib")
    s28=m28["spec"];s29=m29["spec"]
    assert s28==json.loads(Path("v28_report/frozen.json").read_text())["chosen"]["spec"]
    assert s29==json.loads(Path("v29_report/frozen.json").read_text())["chosen"]["spec"]
    assert s28["policy"]=="same_consensus"
    names=("V20","V28_all_sparse","V28_forced_only","V29_forced_only")
    dev={k:[] for k in names}
    for i in (1,2):
        tr=sum(fs[:i],[]);te=fs[i];assert max(r["date"] for r in tr)<min(r["date"] for r in te)
        full=fixed28(te,fit28(tr,s28))
        r29,_=v29.fit_eval(tr,v29.cohort(te),s29)
        sets={"V20":baseline(te),"V28_all_sparse":full,
              "V28_forced_only":restrict(te,full),"V29_forced_only":v29.merge(te,r29)}
        for k,rr in sets.items():dev[k].append(stats(rr))
    # Freeze development eligibility before examining the final data.
    # Require improvement in both earlier periods, not dependent on the
    # single best gain day. A final positive lower bootstrap bound is an
    # additional conservative acceptance criterion, not a new ticket rule.
    eligible={k:all(x["all"]["paired"]["net_delta"]>0 and
                     x["all"]["paired"]["without_best_day"]>=-1e-7 for x in dev[k]) for k in names if k!="V20"}
    dump(OUT/"development_lock.json",{"fixed_specs":{"V28":s28,"V29":s29},"development":dev,"eligible":eligible})
    print("FINAL_DEVELOPMENT",json.dumps({"eligible":eligible,"deltas":{k:[x["all"]["paired"]["net_delta"] for x in v] for k,v in dev.items()},
      "without_best_day":{k:[x["all"]["paired"]["without_best_day"] for x in v] for k,v in dev.items()}}),flush=True)
    te=fs[3];full=fixed28(te,m28);r29=fixed29(te,m29)
    same(full,json.loads(Path("v28_report/race_audit.json").read_text()))
    a29=json.loads(Path("v29_report/forced_ticket_audit.json").read_text())
    same([r for r in r29 if r["forced"]>0],a29)
    sets={"V20":baseline(te),"V28_all_sparse":full,"V28_forced_only":restrict(te,full),"V29_forced_only":r29}
    results={k:stats(v) for k,v in sets.items()}
    expected={"V20":171615,"V28_all_sparse":228095,"V28_forced_only":226305,"V29_forced_only":171615}
    for k in names:
        assert results[k]["all"]["learned"]["tickets"]==2085 and np.isclose(results[k]["all"]["learned"]["net"],expected[k]),k
    checks={}
    for k in eligible:
        p=results[k]["all"]["paired"]
        checks[k]={"development":eligible[k],"positive_historical_profit":p["net_delta"]>0,
                   "without_best_day_positive":p["without_best_day"]>0,"bootstrap_lower_positive":p["ci95"][0]>0}
    passed=[k for k,v in checks.items() if all(v.values())]
    # No fresh validated V2/V5 features in these artifacts. Historical selection
    # is not authorization for production change. Keep V20 as the locked
    # production reference unless an independent test is supplied later.
    historical=max(passed,key=lambda k:results[k]["all"]["paired"]["net_delta"]) if passed else "V20"
    report={"reference":"V20","historical_candidate":historical,
        "research_comparator":"V28_forced_only","fresh_holdout_available":False,
        "production_updated":False,"historical_holdout_reused":True,
        "checks":checks,"development":dev,"historical":results,
        "model_hashes":{"V28":sha("v28_report/research_model.joblib"),"V29":sha("v29_report/research_model.joblib")},
        "decision_rule":"Both development windows improve; no dependence on best day; positive historical paired profit without best day and positive lower daily bootstrap bound. Independent unseen evidence required before replacing reference.",
        "limits":["All final comparisons reuse the 324 previously evaluated races.",
                  "No validated fresh November feature fixture supplied to this run.",
                  "No claim that historical profit persists. No live data fetch tested.",
                  "No production edits or retraining of frozen assets. Development refits are research only."]}
    dump(OUT/"decision.json",report)
    for k,rr in sets.items():dump(OUT/(k+"_rows.json"),rr)
    print("FINAL_DECISION",json.dumps({"reference":report["reference"],"historical_candidate":historical,"checks":checks,
       "historical":{k:{"all":v["all"]["learned"],"paired":v["all"]["paired"],"forced":v["forced"]["learned"]} for k,v in results.items()}}),flush=True)
if __name__=="__main__":main()
