import json
from pathlib import Path
from fifteen_theories import METHODS
folder=Path("fifteen-results");folder.mkdir(exist_ok=True)
reports={}
for f in Path("fifteen-artifacts").rglob("*.json"):
    x=json.loads(f.read_text())
    if x.get("method") not in METHODS:continue
    assert x["method"] not in reports
    reports[x["method"]]=x
    (folder/(x["method"]+".json")).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
missing=sorted(set(METHODS)-set(reports))
candidates=[]
for name,r in reports.items():
    for x in r["candidates"]:
        candidates.append({"method":name,**x,"fit_converged":r["fit"].get("converged",True)})
candidates.sort(key=lambda x:(x["market_superiority_simultaneous_approx"] and x["fit_converged"],x["profit_point"],min(x["primary_races"]),min(x["primary_roi"])),reverse=True)
out={"complete":not missing,"completed_methods":sorted(reports),"missing":missing,"candidate_count":len(candidates),"candidates":candidates,
     "method_summary":{k:{"races_read":r["races_read"],"fit":r["fit"],"mix_by_market":r["mix_by_market"],"candidate_count":len(r["candidates"])} for k,r in reports.items()}}
(folder/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
print("SUMMARY",json.dumps({"missing":missing,"candidate_count":len(candidates),"strict_market":sum(c["market_superiority_simultaneous_approx"] and c["fit_converged"] for c in candidates)},ensure_ascii=False))
