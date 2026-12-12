"""Canonical reader for 競輪統合データ. No models or betting logic."""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
CERT = ROOT / "vault_public_cert.pem"
NAME = "競輪統合データ"

def manifest():
    m = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    entries = [f for y in m["years"] for f in y["files"]]
    if len({f["file"] for f in entries}) != len(entries):
        raise ValueError("Duplicate monthly files in manifest")
    if sum(f["races"] for f in entries) != m["complete_races"]:
        raise ValueError("Manifest count mismatch")
    return m

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def iter_races(start="2021-01-01", end="2026-10-31"):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first > last:
        raise ValueError("start after end")
    m = manifest()
    files = sorted((f for y in m["years"] for f in y["files"]), key=lambda f:f["file"])
    secret = os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM")
    if not secret:
        raise RuntimeError("Existing authorized decryption key is required")
    seen=set()
    with tempfile.TemporaryDirectory(prefix="keirin-data-") as d:
        d=Path(d)
        key=d/"key.pem"
        fd=os.open(key,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f:
            f.write(secret.replace("\r\n","\n"))
        del secret
        for info in files:
            name=info["file"]
            if name != Path(name).name or not name.endswith(".jsonl.gz.p7m"):
                raise ValueError("Invalid manifest filename")
            month=name[:7]
            if month < start[:7] or month > end[:7]:
                continue
            cipher=DATA/name
            if sha256(cipher) != info["sha256"]:
                raise ValueError("Dataset checksum mismatch: "+name)
            clear=d/"month.gz"
            try:
                subprocess.run(["openssl","cms","-decrypt","-binary","-inform","DER","-in",str(cipher),"-recip",str(CERT),"-inkey",str(key),"-out",str(clear)],check=True,capture_output=True)
                count=0
                with gzip.open(clear,"rt",encoding="utf-8") as f:
                    for line in f:
                        row=json.loads(line)
                        rid=row["race_id"]
                        if rid in seen:
                            raise ValueError("Duplicate race ID")
                        seen.add(rid)
                        day=date.fromisoformat(row["features"]["race"]["race_date"])
                        if day.isoformat()[:7] != month:
                            raise ValueError("Month mismatch")
                        if row["price_phase"]!="final" or not row["final_odds"] or not row["labels"]["payout_yen"]:
                            raise ValueError("Missing complete-record fields")
                        count+=1
                        if first<=day<=last:
                            yield row
                if count!=info["races"]:
                    raise ValueError("Monthly count mismatch")
            finally:
                clear.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser(description=NAME)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    m=manifest()
    summary={"name":NAME,"complete_races":m["complete_races"],"market_counts":m["market_counts"]}
    if args.verify:
        from collections import Counter
        counts=Counter();n=0
        for row in iter_races():
            n+=1;counts.update(row["final_odds"].keys())
        if n!=m["complete_races"] or dict(counts)!=m["market_counts"]:
            raise ValueError("Decoded count mismatch")
        summary["verified_decrypted_races"]=n
    print(json.dumps(summary,ensure_ascii=False))
if __name__=="__main__":
    main()
