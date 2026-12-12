import json
from pathlib import Path
from collections import defaultdict,Counter
from keirin_data import iter_races
from market_formulas import PERIODS,period
from three_pillars_inference import score as original
from wide_consensus_inference import append_consensus
def main():
    expected=json.loads(Path("wide-consensus-results/summary.json").read_text())
    agg=defaultdict(Counter);count=0
    for row in iter_races("2025-01-01","2026-10-31"):
        pre={k:row[k] for k in ("race_id","features","final_odds","price_phase")}
        old=original(pre);new=append_consensus(pre,old)
        assert new["pillars"][:3]==old["pillars"]
        assert new["model_version"]==old["model_version"]
        p=PERIODS[period(row["features"]["race"]["race_date"])]
        ts=new["pillars"][-1]["tickets"]
        assert all(t["cross_expected_return_proxy"]>=1 and t["shin_expected_return_proxy"]>=1 for t in ts)
        assert len({t["selection"] for t in ts})==len(ts)
        paid=[row["labels"]["payout_yen"]["wide"].get(t["selection"],0) for t in ts]
        a=agg[p];a.update(races=int(bool(ts)),tickets=len(ts),hits=sum(v>0 for v in paid),hit_races=int(any(v>0 for v in paid)),stake_yen=len(ts)*100,return_yen=sum(paid))
        count+=1
        if count%5000==0:print("REPLAY",count,flush=True)
    assert count==expected["races_read"]
    for p,v in expected["periods"].items():
        for k in ("races","tickets","hits","hit_races","stake_yen","return_yen"):
            assert agg[p][k]==v["groups"]["agreement"][k],(p,k,agg[p][k],v["groups"]["agreement"][k])
    out={"races":count,"periods":{p:dict(a) for p,a in agg.items()},"status":"exact_count_and_payout_match"}
    Path("consensus-app-replay.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print("REPLAY_OK",json.dumps(out,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
