"""Replay the two V7 leading models, sample wins/losses without cherry-picking.
No tuning. Report only limited historical selections, official results/payouts,
model probabilities and market ranks; no decrypted odds tables or secret output.
"""
import json,os
from pathlib import Path
import numpy as np
import market_first_v7 as v7
import final_study_v5 as v5
import train_odds_v4 as v4
import train_v1 as v1
OUT=Path("research/frame_ml/output_v7_examples")
OUT.mkdir(parents=True,exist_ok=True)
def fmt(p,k):return ("-" if k==1 else "=").join(map(str,p))
def run():
    assert os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM"),"missing archive key"
    rows=[r for r in v1.records() if r["day"]<v7.CUT]
    target=[r for r in rows if r["day"]>="2023-01-01"]
    books,coverage=v4.archive_join(target)
    joined=[r for r in target if r["rid"] in books]
    audit=v5.audit_orient(joined,books,v5.official_car(joined))
    assert all(a["usable"] for a in audit["chosen_using_2023"].values())
    books=v5.corrected(books,audit)
    expected={1:(329,34,39300,43640),2:(236,72,25700,29070)}
    report={"status":"RUNNING","protocol":"V7 exact replay, 2025 H1 development period only; earliest three wins and earliest three losses per market by date/race ID, no manual selection; no raw odds archive export","markets":{}}
    for k,(rs,car,direct) in v7.own_forecasts(rows,books).items():
        days=np.array([r["day"] for r in rs]);y=v1.labels(rs,k);cash=np.array([r["payout"][k-1] for r in rs])
        fit=days<"2025-01-01";dev=~fit
        odds,m,cp,other,base,xm,xf=v7.build_features(rs,car,direct,books,k)
        if k==1:
            p=v7.tree(xm,y,fit);sel=(p*odds-1)*p>=.015
            spec=["market_tree","confidence",.015,1]
        else:
            p=v7.conditional(xf,m,y,fit,.15);sel=p*odds-.05*odds*np.sqrt(p*(1-p))>=.85
            spec=["full_residual_0.15","risk",.85,.05]
        a=v7.metrics(sel,y,cash,days,dev)
        assert tuple(a[q] for q in ("races","hits","stake_yen","payout_yen"))==expected[k],("V7 reproduction mismatch",k,a)
        hit=sel[np.arange(len(y)),y];bought=sel.any(1)&dev
        pairs=v1.ORDERED if k==1 else v1.UNORDERED
        examples={}
        for name,mask in (("hits",bought&hit),("misses",bought&~hit)):
            ids=np.where(mask)[0][:3]
            records=[]
            for i in ids:
                r=rs[i];choices=[]
                for j in np.where(sel[i])[0]:
                    choices.append({"selection":fmt(pairs[j],k),"predicted_probability_pct":round(float(p[i,j])*100,2),"market_popularity_rank":int(np.sum(odds[i]<odds[i,j]))+1})
                rec={"date":r["day"],"race_id":r["rid"],"grade":r["grade"],"race_no":int(r["rid"][-4:]),"choices":choices,
                    "result":fmt(pairs[y[i]],k),"actual_top_two_cars":fmt(v1.PAIRS[r["labels"][0]],1),
                    "official_winning_payout_yen":int(cash[i]),"simulated_stake_yen":int(sel[i].sum()*100),
                    "simulated_payout_yen":int(cash[i]) if hit[i] else 0,"hit":bool(hit[i])}
                records.append(rec)
            examples[name]=records
        market="2枠単" if k==1 else "2枠複"
        report["markets"][market]={"spec":spec,"reproduced":a,"examples":examples}
        print("V7_EXAMPLES",market,json.dumps(report["markets"][market],ensure_ascii=False),flush=True)
        (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    report["status"]="COMPLETE"
    (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":run()
