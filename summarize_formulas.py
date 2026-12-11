import json
from pathlib import Path
p=Path("formula-results")
markets=("2shatan","2shafuku","wide","3renpuku","3rentan","2wakutan","2wakufuku")
m=json.loads(Path("dataset/manifest.json").read_text())
results={}
for k in markets:
    x=json.loads((p/(k+".json")).read_text())
    assert x["market"]==k and x["archive_races"]==m["complete_races"] and x["eligible_races"]==m["market_counts"][k]
    assert set(x["results"])=={"market","power","conditional_logit","ulsif","rulsif","cross_pool","cross_logit"}
    results[k]={"eligible_races":x["eligible_races"],"methods":{n:{"validation_thresholds":r["validation_thresholds"],"evaluation_pass_thresholds":r["evaluation_pass_thresholds"],"evaluation_probability":{p:v["probability"] for p,v in r["periods"].items() if p.startswith("2026")}} for n,r in x["results"].items()}}
out={"archive_races":m["complete_races"],"all_markets":results,"note":"historical research only; no prospective proof"}
(p/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
print("FINAL_FORMULA_SUMMARY",json.dumps(out,ensure_ascii=False),flush=True)
