"""Frozen validation of V5 quinella candidates A/B; no retuning, no live wagering."""
import json,os
from pathlib import Path
import numpy as np
import final_study_v5 as v5
import train_odds_v4 as v4
import train_v1 as v1
OUT=Path("research/frame_ml/output_v6_frozen")
OUT.mkdir(parents=True,exist_ok=True)
def write(obj):
    (OUT/"summary.json").write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def run():
    # Freeze rules before reading evaluation outcomes.
    candidates={
        "A":("market_blend_0.25","risk",.75,.2),
        "B":("base","risk",.75,.2)}
    expected={"A":(161,36,16300,19900),"B":(310,64,33100,39350)}
    if not os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM"):
        write({"status":"BLOCKED","reason":"missing archive key"});raise RuntimeError("missing archive key")
    rows=list(v1.records())
    target=[r for r in rows if r["day"]>="2025-01-01"]
    books,coverage=v4.archive_join(target)
    # V5 base forecast for every 2025-26 race uses ONLY pre-2025 cards.
    rs=sorted([r for r in target if r["rid"] in books],key=lambda r:(r["day"],r["rid"]))
    train=[r for r in rows if r["day"]<"2025-01-01"]
    days=np.array([r["day"] for r in rs])
    val=days<"2025-07-01";test1=(days>="2025-07-01")&(days<"2026-01-01");test2=days>="2026-01-01"
    assert (len(train),int(val.sum()),int(test1.sum()),int(test2.sum()))==(6908,1064,916,938)
    # Unordered odds were already audited in V5 and do not need a transpose.
    car=v5.fit_base(train,rs,0)
    direct=v5.fit_base(train,rs,2)
    p=.75*v1.agg(v1.agg(car,v1.O_IDX,33),v1.U_IDX,18)+.25*direct
    odds=np.array([books[r["rid"]]["2wakufuku"] for r in rs])
    mp=v5.norm(1/odds)
    preds={"base":p,"market_blend_0.25":.75*p+.25*mp}
    lab=v1.labels(rs,2);cash=np.array([r["payout"][1] for r in rs])
    assert np.all(np.abs(odds[np.arange(len(rs)),lab]*100-cash)<=1),"quinella source mismatch"
    report={"status":"RUNNING","coverage":coverage,"protocol":"V5 A/B fixed; identical original forecast; 2025 H1 receipts reproduced; 2025 H2 and 2026 H1 not used for selecting these two rules but earlier studies examined the same dates. No point cap, no tuning, final odds only.","models":{}}
    for name,spec in candidates.items():
        pred=preds[spec[0]]
        sel=pred*odds-spec[3]*odds*np.sqrt(pred*(1-pred))>=spec[2]
        a=v5.assess(sel[val],lab[val],cash[val],days[val])
        assert tuple(a[k] for k in ("races","hits","stake_yen","payout_yen"))==expected[name],("V5 reproduction mismatch",name,a)
        scores={}
        for label,mask in (("2025H2",test1),("2026H1",test2),("combined",test1|test2)):
            scores[label]=v5.subset_stats(sel[mask],[r for r,m in zip(rs,mask) if m],lab[mask],cash[mask],days[mask],2)
        item={"fixed_rule":list(spec),"validation":a,"evaluation":scores}
        report["models"][name]=item
        print("FROZEN_FRAME_RESULT",name,json.dumps({"rule":list(spec),"validation":a,"evaluation":{n:{k:{kk:vv for kk,vv in s.items() if kk!="monthly"} for k,s in z.items()} for n,z in scores.items()}},ensure_ascii=False),flush=True)
        write(report)
    report["status"]="COMPLETE"
    write(report)
    print("FROZEN_FRAME_COMPLETE",flush=True)
if __name__=="__main__":run()
