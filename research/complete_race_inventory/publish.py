import json, hashlib
from collections import Counter
from pathlib import Path
base=Path("research/complete_race_inventory/dataset")
reports=[json.loads((base/f"report-{year}.json").read_text()) for year in range(2021,2027)]
count=Counter();months=Counter();reasons=Counter()
allowed={f"report-{y}.json" for y in range(2021,2027)}
for r in reports:
    for a in r["files"]+[r["excluded_ledger"]]:
        p=base/a["file"]
        assert p.suffix==".p7m" and p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==a["sha256"]
        assert p.stat().st_size<100*1024*1024
        allowed.add(p.name)
    assert sum(a["races"] for a in r["files"])==r["complete_all_offered_markets"]
    count.update(r["market_counts"]);months.update(r["months"]);reasons.update(r["exclusion_reasons_nonexclusive"])
assert {p.name for p in base.iterdir()}==allowed
summary={"scope":"2021-01-01 to 2026-10-31, archived non-girls complete ordinary 5/6/7/9-car races only","complete_races":sum(r["complete_all_offered_markets"] for r in reports),"union_race_ids_by_year_sum":sum(r["union_unique_race_ids"] for r in reports),"excluded_by_year_sum":sum(r["excluded"] for r in reports),"market_counts":dict(count),"months":dict(months),"exclusion_reasons_nonexclusive":dict(reasons),"years":reports,"limitations":["all offered markets, not seven markets in every race","final historical prices; no verified pre-close snapshot","no November/December odds archive verified; outside scope","other repository archives and additional branches not merged in this first inventory","official rider ID and derived opponent/line histories are not completeness gates","nonstandard finishes, withdrawals, ties and conflicting complete sources excluded","source snapshots are historically retrieved, not verified contemporaneous"] }
(base/"manifest.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print("COMPLETE_INVENTORY",json.dumps({k:v for k,v in summary.items() if k!="years"},ensure_ascii=False))
if summary["complete_races"]==0:raise RuntimeError("no complete race data found")
