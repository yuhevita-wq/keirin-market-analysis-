import json
from pathlib import Path
import sys
expected=("2shatan","2shafuku","wide","3renpuku","3rentan","2wakutan","2wakufuku")
dest=Path("ticket-specific-results");dest.mkdir(exist_ok=True)
reports={}
for p in Path("ticket-specific-artifacts").rglob("*.json"):
    a=json.loads(p.read_text())
    m=a["market"]
    if m in reports:raise ValueError("duplicate "+m)
    reports[m]=a
    (dest/(m+".json")).write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False))
summary={"complete":set(reports)==set(expected),"missing":sorted(set(expected)-set(reports)),"markets":{},"primary_candidates":[]}
for m,a in reports.items():
    items={}
    for name,b in a["methods"].items():
        d={}
        for arm,lock in b["locked"].items():
            if lock is None:d[arm]=None;continue
            v=[lock["periods"][p] for p in a["primary"]]
            d[arm]={"mode":lock["mode"],"threshold":lock["threshold"],"periods":v,"primary_roi":[x["roi"] for x in v],"primary_lift":[x["lift"] for x in v],"points_per_race":[x.get("tickets_per_race") for x in v],"hit_rate":[x.get("race_hit_rate") for x in v],"races":[x["races"] for x in v],"reference":{p:lock["periods"].get(p) for p in a["reference"]}}
            if all(x["roi"] is not None and x["roi"]>.75 and x["lift"] is not None and x["lift"]>1 for x in v):
                summary["primary_candidates"].append({"market":m,"method":name,"arm":arm,"all_above_100":all(x["roi"]>1 for x in v),**d[arm]})
        items[name]={"probability":b["probability"],"calibration_mix":a["calibration_mix"][name],"policies":d}
    summary["markets"][m]=items
(dest/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False))
print(json.dumps({"complete":summary["complete"],"missing":summary["missing"],"candidate_count":len(summary["primary_candidates"])},ensure_ascii=False))
if not summary["complete"]:sys.exit(1)
