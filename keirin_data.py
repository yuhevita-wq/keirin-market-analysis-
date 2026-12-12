"""Canonical odds v2: fixed source-level permutation, not outcome-derived correction.
Raw encrypted files remain immutable. All training must use this module, never raw_v1.
The audit report gates access and pins the raw archive manifest. No label-based remapping.
"""
import argparse,copy,hashlib,json
from collections import Counter
from functools import lru_cache
from pathlib import Path
import keirin_data_raw_v1 as raw
ROOT=raw.ROOT
DATA=raw.DATA
CERT=raw.CERT
NAME="競輪統合データ v2 (ordered odds orientation repaired)"
VERSION="ordered-odds-v2-20261212"
REPORT=ROOT/"odds-v2-audit"/"report.json"
PERM={"3rentan":(0,2,1),"2shatan":(1,0),"2wakutan":(1,0)}
sha256=raw.sha256

def normalize_books(books):
    corrected={}
    for market,book in books.items():
        if market not in PERM:
            corrected[market]=dict(book);continue
        p=PERM[market];out={}
        for k,v in book.items():
            parts=k.split("-")
            if len(parts)!=len(p):raise ValueError("invalid key "+market+" "+k)
            new="-".join(parts[i] for i in p)
            if new in out:raise ValueError("duplicate mapped key "+market+" "+new)
            out[new]=v
        if set(out)!=set(book):raise ValueError("key set changed "+market)
        corrected[market]=out
    return corrected

def normalize_row(row):
    # This transformation does not read the outcome or payouts.
    return {**row,"final_odds":normalize_books(row["final_odds"])}

def raw_manifest_hash():return sha256(DATA/"manifest.json")

@lru_cache(None)
def _verified():
    if not REPORT.exists():raise RuntimeError("v2 not released: run independent archive audit first")
    r=json.loads(REPORT.read_text(encoding="utf-8"))
    if r.get("version")!=VERSION or r.get("status")!="pass":raise RuntimeError("v2 audit not passed")
    if r.get("raw_manifest_sha256")!=raw_manifest_hash():raise RuntimeError("raw manifest changed; re-audit required")
    if r.get("accepted")!=83588 or r.get("raw_races")!=83593 or len(r.get("quarantine",[]))!=5:raise RuntimeError("unexpected v2 release counts")
    ids=frozenset(x["race_id"] for x in r["quarantine"])
    if len(ids)!=5:raise RuntimeError("duplicate quarantine id")
    return r,ids

def manifest():
    r,_=_verified()
    m=copy.deepcopy(raw.manifest())
    m["raw_complete_races"]=m["complete_races"]
    m["complete_races"]=r["accepted"]
    m["market_counts"]=r["accepted_market_counts"]
    m["months"]=r["accepted_months"]
    m["schema_version"]=VERSION
    m["raw_manifest_sha256"]=r["raw_manifest_sha256"]
    m["quarantined_races"]=len(r["quarantine"])
    m["limitations"]=list(m.get("limitations",[]))+["Logical v2 view; ciphertext SHA refers to unmodified v1 storage. The five quarantined races are excluded from every market, never adjusted using outcomes."]
    for y in m["years"]:
        year=str(y["year"])
        y["raw_complete_all_offered_markets"]=y["complete_all_offered_markets"]
        y["months"]={k:v for k,v in r["accepted_months"].items() if k.startswith(year+"-")}
        y["complete_all_offered_markets"]=sum(y["months"].values())
        y["market_counts"]=r["accepted_year_market_counts"][year]
        for f in y["files"]:
            f["raw_races"]=f["races"]
            f["races"]=y["months"].get(f["file"][:7],0)
    return m

def iter_races(start="2021-01-01",end="2026-10-31"):
    _,excluded=_verified()
    for row in raw.iter_races(start,end):
        if row["race_id"] not in excluded:yield normalize_row(row)

def main():
    p=argparse.ArgumentParser(description=NAME);p.add_argument("--verify",action="store_true");a=p.parse_args()
    m=manifest();out={"name":NAME,"schema_version":VERSION,"complete_races":m["complete_races"],"market_counts":m["market_counts"]}
    if a.verify:
        n=0;c=Counter()
        for row in iter_races():n+=1;c.update(row["final_odds"].keys())
        assert n==m["complete_races"] and dict(c)==m["market_counts"]
        out["verified_decrypted_races"]=n
    print(json.dumps(out,ensure_ascii=False))
if __name__=="__main__":main()
