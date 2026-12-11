"""Replay frozen coefficients against saved historical reports, no training."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from keirin_data import iter_races
from market_formulas import race_array,period,PERIODS
from three_pillars_inference import score,features_only,CONFIG

def main():
    counts=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    seen=0
    for row in iter_races("2025-01-01","2026-10-31"):
        pre={k:row[k] for k in ("race_id","features","final_odds","price_phase")}
        # Exact feature identity on a deterministic sample of actual records.
        if seen%97==0:
            for m in ("wide","3renpuku"):
                a=race_array(row,m);g=features_only(pre,m)
                for key,i in (("q",0),("lo",1),("hi",2),("x",3),("avail",6)):
                    np.testing.assert_array_equal(g[key][0],a[i])
        out=score(pre)
        p=PERIODS[period(row["features"]["race"]["race_date"])]
        for spec in out["pillars"]:
            ts=spec["tickets"];pay=row["labels"]["payout_yen"][spec["market"]]
            vals=[int(bool(ts)),len(ts),sum(t["selection"] in pay for t in ts),sum(pay.get(t["selection"],0) for t in ts)]
            counts[(spec["id"],p)]+=vals
        seen+=1
    result={}
    for spec in CONFIG["models"]:
        ref=json.loads(Path("formula-results",spec["market"]+".json").read_text())
        curves=ref["results"][spec["formula"]]["periods"]
        for p in PERIODS[3:]:
            v=curves[p]["curves"][str(float(spec["threshold"]))]
            got=counts[(spec["id"],p)].tolist()
            want=[v["races"],v["tickets"],v["hits"],v.get("return_yen",0)]
            assert got==want,(spec["id"],p,got,want)
            result.setdefault(spec["id"],{})[p]={"races":got[0],"tickets":got[1],"hits":got[2],"return_yen":got[3]}
    print("FROZEN_REPLAY_VERIFIED",json.dumps({"races_read":seen,"results":result},ensure_ascii=False),flush=True)
    Path("three_pillars_replay.json").write_text(json.dumps({"races_read":seen,"results":result},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
