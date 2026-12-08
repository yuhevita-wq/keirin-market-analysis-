"""Append the audited late-season continuation, preserving actual settlements."""
import gzip
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
archive=root/"finals.jsonl.gz"
supplement=Path(sys.argv[2])
def load(p):
    with gzip.open(p,"rt",encoding="utf-8") as f:
        return list(map(json.loads,f))

base=load(archive)
extra=load(supplement)
keys={r["id"] for r in base}
latest=max(r["date"] for r in base)
assert len(keys)==len(base) and len(extra)==230
assert len({r["id"] for r in extra})==len(extra)
assert all(r["date"]>latest and r["id"] not in keys for r in extra)
with gzip.open(archive,"wt",encoding="utf-8") as f:
    for r in (*base,*extra):
        f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
audit={"base_finals":len(base),"supplement_finals":len(extra),"total_finals":len(base)+len(extra),
       "base_end":latest,"last_date":max(r["date"] for r in extra)}
(root/"continuation_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
print(audit,flush=True)
