"""Retry only unresolved November races; preserve existing sealed archive."""
import json, os, tempfile
from collections import Counter
from datetime import date
from pathlib import Path
import requests
from odds_market import full_race_collect as c
from odds_market.full_race_pilot import collect
from odds_market import collect_all_odds as odds

MANIFEST_ID=832461490
RELEASE_ID=469008747
MANIFEST_DIGEST="sha256:788d28046e41f1c016a10f8ace4aa5ff41051aba2d6f30d879efe41faa87989d"

def main():
    api=c.api(); rel=c.release(api,"2026-11")
    if rel["id"]!=RELEASE_ID or not rel["draft"]:raise ValueError("Unexpected release")
    assets=c.assets(api,rel)
    a=next(x for x in assets.values() if x["id"]==MANIFEST_ID)
    if a["digest"]!=MANIFEST_DIGEST:raise ValueError("Manifest digest")
    manifest=json.loads(c.read(api,a))
    if manifest["schema"]!="haruq_full_race_month_v1" or not manifest["complete_calendar"] or manifest["complete_races"]!=1931:raise ValueError("Unexpected base")
    base={d["date"]:d for d in manifest["days"]}
    if len(base)!=30:raise ValueError("Invalid date count")
    recovered=set()
    for n,x in assets.items():
        if not n.startswith("atlas-repair-") or not n.endswith(".json"):continue
        m=json.loads(c.read(api,x))
        if m["schema"]!="haruq_atlas_repair_day_v1" or m["base_manifest_asset_id"]!=MANIFEST_ID:raise ValueError("Repair ledger schema")
        ids=set(m["race_ids"]); allowed={f["race_id"] for f in base[m["date"]]["failures"]}
        if not ids<=allowed or recovered&ids or len(ids)!=m["complete_races"]:raise ValueError("Repair ledger overlap")
        if ids:
            sealed=assets[m["asset_name"]]
            if c.sha(c.read(api,sealed))!=m["ciphertext_sha256"]:raise ValueError("Repair data hash")
        recovered.update(ids)
    source=requests.Session()
    source.headers["User-Agent"]="Keirin-Research-Odds-Collector/1.0"
    cert=Path("odds_market/vault_public_cert.pem").resolve()
    run=os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    new=0;all_fails=0
    for ds,day in sorted(base.items()):
        todo={f["race_id"] for f in day["failures"] if f.get("race_id") and f["race_id"] not in recovered}
        if not todo:continue
        records=[];fail=[];blocked=False
        try:
            urls=odds.discover(source,date.fromisoformat(ds),2)
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code in (403,429):
                raise SystemExit("Source refused access; existing encrypted archive remains intact")
            raise
        for rid in sorted(todo):
            if rid not in urls:
                fail.append({"race_id":rid,"reason":"not_found_in_index"});continue
            try:
                records.append(collect(source,rid,urls[rid],date.fromisoformat(ds),""))
            except Exception as e:
                fail.append({"race_id":rid,"reason":type(e).__name__+": "+str(e)[:180]})
                if isinstance(e,requests.HTTPError) and e.response is not None and e.response.status_code in (403,429):
                    blocked=True;break
        ids={r["race_id"] for r in records}
        if not ids<=todo or len(ids)!=len(records) or ids&recovered:raise ValueError("Unexpected repair IDs")
        item={"schema":"haruq_atlas_repair_day_v1","date":ds,"base_manifest_asset_id":MANIFEST_ID,"complete_races":len(ids),"race_ids":sorted(ids),"failures":fail,"blocked":blocked}
        with tempfile.TemporaryDirectory() as td:
            temp=Path(td)
            if records:
                dst=temp/f"atlas-supplement-{ds}-{run}.jsonl.gz.p7m"
                item["plaintext_sha256"]=c.encode(records,dst,cert,temp)
                item["ciphertext_sha256"]=c.sha(dst.read_bytes());item["asset_name"]=dst.name
                item["asset_id"]=c.upload(api,rel,dst)["id"]
            ledger=temp/f"atlas-repair-{ds}-{run}.json"
            c.dump(ledger,item);c.upload(api,rel,ledger)
        recovered.update(ids);new+=len(ids);all_fails+=len(fail)
        print(ds,"recovered",len(ids),"still unresolved",len(todo)-len(ids),flush=True)
        if blocked:raise SystemExit("Source blocked; retry later from verified supplemental checkpoints")
    print(json.dumps({"november_original":1931,"november_supplement_total":len(recovered),"new_this_run":new,"remaining":117-len(recovered)}),flush=True)
if __name__=="__main__":main()
