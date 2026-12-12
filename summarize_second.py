import json
from pathlib import Path
from second_theories import METHODS
out=Path("second-theories-results");out.mkdir(exist_ok=True)
reports={}
for p in Path("second-artifacts").rglob("*.json"):
    r=json.loads(p.read_text());name=r.get("method")
    if name not in METHODS:continue
    assert name not in reports
    reports[name]=r;(out/(name+".json")).write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
missing=sorted(set(METHODS)-set(reports))
candidates=[]
for name,r in reports.items():
    for x in r["candidates"]:
        if x["variant"]=="calibrated" and r["mix_by_market"][x["market"]]==0:continue
        candidates.append({"method":name,**x,"fit_converged":r["fit"].get("converged",True)})
candidates.sort(key=lambda x:(x["market_superiority_simultaneous_approx"] and x["fit_converged"],x["profit_point"],min(x["primary_races"]),min(x["primary_roi"])),reverse=True)
report={"complete":not missing,"missing":missing,"completed_methods":sorted(reports),"candidate_count":len(candidates),"candidates":candidates,
"method_summary":{k:{"races_read":r["races_read"],"fit":r["fit"],"mix_by_market":r["mix_by_market"],"candidate_count":len(r["candidates"])} for k,r in reports.items()}}
(out/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
print("SECOND_SUMMARY",json.dumps({"missing":missing,"candidate_count":len(candidates),"strict_market":sum(c["market_superiority_simultaneous_approx"] and c["fit_converged"] for c in candidates)},ensure_ascii=False))
