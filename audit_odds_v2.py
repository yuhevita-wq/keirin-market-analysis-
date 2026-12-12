"""Independent full acceptance audit for the fixed permutation. Never alter labels."""
import json, math
from collections import Counter,defaultdict
from decimal import Decimal
from pathlib import Path
import keirin_data_raw_v1 as raw
import keirin_data as v2
import market_formulas as mf

def expected(n):
    return {m:{"-".join(map(str,k)) for k in keys} for m,keys in mf.geometry(n)[0].items()}

def check(row):
    c=v2.normalize_row(row)
    old=row["final_odds"];new=c["final_odds"];n=len(row["features"]["entries"])
    keys=expected(n)
    assert set(old)==set(new)==set(keys)==set(row["labels"]["payout_yen"])
    assert v2.normalize_books(new)==old # involution: all original values preserved
    assert c["labels"] is row["labels"]
    bad=[];matches=Counter()
    for m,book in new.items():
        assert set(book)==keys[m]
        for pair in book.values():
            assert len(pair)==2 and all(math.isfinite(float(z)) for z in pair) and 1<=float(pair[0])<=float(pair[1])
            if m!="wide":assert pair[0]==pair[1]
        pay=row["labels"]["payout_yen"][m]
        for k,yen in pay.items():
            if float(yen)<=0:continue
            lo,hi=map(lambda x:Decimal(str(x))*100,book[k])
            y=Decimal(str(yen))
            if lo<=y<=hi:matches[m]+=1
            else:bad.append({"market":m,"combination":k,"odds":book[k],"actual_yen":yen})
        assert sum(float(y)>0 for y in pay.values())==(3 if m=="wide" else 1)
    return bad,matches

def main():
    # A synthetic asymmetric table catches accidental double swapping.
    books={"3rentan":{"1-2-3":[12,12],"1-3-2":[34,34]},"2shatan":{"1-2":[5,5],"2-1":[8,8]},"2shafuku":{"1-2":[4,4]}}
    b=v2.normalize_books(books)
    assert b["3rentan"]["1-2-3"]==[34,34] and b["2shatan"]["1-2"]==[8,8] and b["2shafuku"]==books["2shafuku"]
    assert v2.normalize_books(b)==books
    total=0;months=Counter();market_counts=Counter();year_counts=defaultdict(Counter);matches=Counter();quarantine=[]
    for row in raw.iter_races():
        total+=1
        day=row["features"]["race"]["race_date"];bad,ok=check(row)
        if bad:
            quarantine.append({"race_id":row["race_id"],"date":day,"reason":"payout still inconsistent after fixed mapping","discrepancies":bad})
        else:
            months[day[:7]]+=1;market_counts.update(row["final_odds"].keys());year_counts[day[:4]].update(row["final_odds"].keys());matches.update(ok)
        if total%10000==0:print("READ",total,"quarantine",len(quarantine),flush=True)
    assert total==raw.manifest()["complete_races"]==83593
    assert len(quarantine)==5 and all(x["market"]=="3rentan" for r in quarantine for x in r["discrepancies"])
    assert sum(months.values())==83588
    assert all(matches[m]==n*(3 if m=="wide" else 1) for m,n in market_counts.items())
    out={"version":v2.VERSION,"status":"pass","source_commit":"4c42b724055956923c449d0f055bbc022d7ed18c","raw_manifest_sha256":v2.raw_manifest_hash(),"raw_races":total,"accepted":sum(months.values()),"accepted_market_counts":dict(market_counts),"accepted_months":dict(months),"accepted_year_market_counts":{k:dict(c) for k,c in year_counts.items()},"winning_payout_matches":dict(matches),"quarantine":quarantine,"permutation":v2.PERM,"notes":"All values unchanged; fixed permutation only. Validation checks complete key sets and winning payout alignment, not every losing quote against external source."}
    p=Path(v2.REPORT);p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(out,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
