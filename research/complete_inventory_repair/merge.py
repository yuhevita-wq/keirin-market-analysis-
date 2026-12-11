"""Merge validated deltas into existing monthly data; preserve all original records exactly."""
import sys,os,tempfile,gzip,json,subprocess,hashlib
from collections import Counter
from pathlib import Path
# repair.py imports month via argv; no collection occurs on import.
from repair import B,BASE,CERT,REPORT,records
P=Path("repair-output")
AUD=Path("research/complete_race_inventory/repair-2023");AUD.mkdir(exist_ok=True)
def main():
    secret=os.environ.pop("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM","")
    if not secret:raise RuntimeError("missing key")
    with tempfile.TemporaryDirectory() as dd:
        d=Path(dd);k=d/"key.pem";fd=os.open(k,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f:f.write(secret.replace("\r\n","\n"))
        secret=""
        old=REPORT.copy();rejected={x["race_id"]:x for x in records(BASE/old["excluded_ledger"]["file"],k,d,old["excluded_ledger"]["sha256"])}
        original_excluded=len(rejected);all_added=set();mc=Counter();reports=[]
        files={x["file"]:dict(x) for x in old["files"]}
        for month in ("2023-01","2023-02","2023-03","2023-04"):
            r=json.loads((P/(month+"-repair.json")).read_text());reports.append(r)
            a=r["delta"];delta=list(records(P/a["file"],k,d,a["sha256"]))
            assert len(delta)==r["added"]
            ids={x["race_id"] for x in delta};assert len(ids)==len(delta) and ids<=set(rejected) and not ids&all_added
            for x in delta:
                c={e["class"] for e in x["features"]["entries"]}
                assert x["features"]["race"]["race_date"].startswith(month)
                assert c=={"A3"} or (month<="2023-03" and all(v.startswith("S") for v in c))
                mc.update(x["final_odds"].keys())
            all_added|=ids
            if not delta:continue
            name=month+".jsonl.gz.p7m";info=files[name]
            originals=list(records(BASE/name,k,d,info["sha256"]))
            assert len(originals)==info["races"] and not ids&{x["race_id"] for x in originals}
            p=d/"combined.gz"
            with gzip.open(p,"wt",encoding="utf-8") as f:
                for x in originals+delta:f.write(B.stable(x)+"\n")
            B.seal(p,BASE/name,CERT)
            checked=list(records(BASE/name,k,d))
            assert checked==originals+delta
            info.update(races=len(checked),sha256=B.digest((BASE/name).read_bytes()))
            old["months"][month]+=len(delta)
        for rid in all_added:del rejected[rid]
        assert len(rejected)+len(all_added)==original_excluded
        name=old["excluded_ledger"]["file"];p=d/"remaining.gz"
        with gzip.open(p,"wt",encoding="utf-8") as f:
            for x in rejected.values():f.write(B.stable(x)+"\n")
        B.seal(p,BASE/name,CERT);old["excluded_ledger"]["sha256"]=B.digest((BASE/name).read_bytes())
        n=len(all_added);old["files"]=list(files.values());old["complete_all_offered_markets"]+=n;old["excluded"]-=n
        old["market_counts"]=dict(Counter(old["market_counts"])+mc)
        old["exclusion_reasons_nonexclusive"]=dict(Counter(v for x in rejected.values() for v in x["reasons"]))
        # Source marginal counts were recorded in the original inventory, not recounted here.
        old["source_marginal_counts_before_repair"]={key:old.pop(key) for key in ("complete_card","complete_finish","payout_any","odds_unique_decrypted","source_bundles","odds_file_audit")}
        old["repair"]={"added":n,"old_complete":REPORT["complete_all_offered_markets"],"reports":reports,"prior_records_preserved":True}
        assert old["complete_all_offered_markets"]+old["excluded"]==old["union_unique_race_ids"]
        (BASE/"report-2023.json").write_text(json.dumps(old,ensure_ascii=False,indent=2))
        for r in reports:
            for x in (r["failure_ledger"],):
                src=P/x["file"];assert B.digest(src.read_bytes())==x["sha256"]
                (AUD/src.name).write_bytes(src.read_bytes())
        total={"added":n,"before":REPORT["complete_all_offered_markets"],"after":old["complete_all_offered_markets"],"monthly":reports,"prior_records_preserved":True}
        (AUD/"report.json").write_text(json.dumps(total,ensure_ascii=False,indent=2))
        print("REPAIR_MERGED",json.dumps(total,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
