"""Recompute every ledger payout and verify chronological input provenance."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",required=True,type=Path)
    root=cli.parse_args().out
    with gzip.open(root/"finals.jsonl.gz","rt",encoding="utf-8") as f:
        data={r["id"]:r for r in map(json.loads,f)}
    summary=json.loads((root/"metrics.json").read_text())
    audit=json.loads((root/"data_audit.json").read_text())
    assert len(data)==audit["usable_finals"]
    for row in data.values():
        for starts in row["history"].values():
            assert all(s["date"]<row["date"] and s["race_id"][:10]==row["id"][:10] for s in starts)
    seen=defaultdict(set)
    aggregates=defaultdict(Counter)
    with gzip.open(root/"decisions.csv.gz","rt",encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            rid=r["race_id"]
            name=r["fold"],r["model"]
            row=data[rid]
            assert rid not in seen[name] and r["date"]==row["date"]
            seen[name].add(rid)
            first=r["first_10"].split()
            assert len(set(first))==10
            assert all(len(set(c.split("-")))==3 and set(c.split("-"))<=row["riders"].keys() for c in first)
            for n in (2,4,6,10):
                paid=sum(row["payouts"].get(c,0) for c in first[:n])
                assert paid==int(r[f"payout_top_{n}"])
                aggregates[name+(n,)].update(races=1,invested=n*100,payout=paid,hits=int(paid>0))
    for (fold,name),ids in seen.items():
        stat=summary["folds"][fold]
        expect={rid for rid,r in data.items() if stat["first"]<=r["date"]<=stat["last"]}
        assert ids==expect
        for n,s in stat["results"][name].items():
            assert all(s[k]==v for k,v in aggregates[fold,name,int(n)].items())
    print(f"VERIFIED {len(data):,} source finals, {sum(map(len,seen.values())):,} candidate-race rows, all payouts in full.")
