"""Frozen observational dataset, common to eight independent experiments."""
import itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
import train as raw
from edge_discovery import payouts,load_books
from outcome_structure import race_info,book_arrays
OUT=Path("theory-data");OUT.mkdir(exist_ok=True)
def main():
    d=raw.load().sort_values(["race_date","race_id","car_no"])
    pay=payouts(); rows={}; year=None;books={}
    for date,day in d.groupby("race_date",sort=True):
        ds=str(date.date())
        if ds>="2026-07-01":break
        if date.year!=year:
            year=date.year;books=load_books(year);print("year",year,len(books),flush=True)
        for rid,g in day.groupby("race_id",sort=False):
            if rid not in books:continue
            r=race_info(g)
            if r is None:continue
            n=r["n"];book=json.loads(books[rid])["odds"]
            if not 3<=n<=9:continue
            a={m:book_arrays(r,m,book) for m in ("trio","trifecta")}
            if any(v is None or (rid,m) not in pay or pay[(rid,m)][0]!=v[4] for m,v in a.items()):continue
            rec={"rid":rid,"date":ds,"cls":str(g.class_group.iloc[0]),"track":str(g.track.iloc[0]),
                 "score":r["score"],"sr":r["sr"],"line":r["lid"],"role":r["role"],"pos":r["pos"],"finish":r["actual"],"size":r["size"]}
            starts=g[["first_count","second_count","third_count","outside_count"]].sum(axis=1,min_count=4).to_numpy(float)
            rec["b"]=np.divide(g.b_count.to_numpy(float),starts,out=np.full(n,np.nan),where=np.isfinite(starts)&(starts>0))
            for m,(ix,price,p,w,win) in a.items():
                order=np.lexsort((ix[:,2],ix[:,1],ix[:,0]))
                canon=np.array(list(itertools.permutations(range(n),3) if m=="trifecta" else itertools.combinations(range(n),3)))
                if not np.array_equal(ix[order],canon):raise ValueError("market permutation mismatch")
                rec[m+"_price"]=price[order];rec[m+"_winner"]=int(np.where(order==w)[0][0]);rec[m+"_pay"]=pay[(rid,m)][1]/100
            rows.setdefault(n,[]).append(rec)
    coverage={}
    for n,rr in rows.items():
        x={k:np.asarray([r[k] for r in rr]) for k in rr[0]}
        np.savez_compressed(OUT/f"field{n}.npz",**x);coverage[str(n)]=len(rr)
    (OUT/"inventory.json").write_text(json.dumps({"races":sum(coverage.values()),"field":coverage,"limitations":raw.audit["limitations"]},ensure_ascii=False))
    print("THEORY_DATA",coverage,flush=True)
if __name__=="__main__":main()
