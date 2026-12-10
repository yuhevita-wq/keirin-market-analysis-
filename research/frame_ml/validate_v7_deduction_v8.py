"""Frozen V7 holdout: reproduce original H1 rules, no retuning.
Final odds only. Explicitly quantify the hurdle imposed by the pool deduction.
"""
import json,os
from pathlib import Path
import numpy as np
import market_first_v7 as v7
import final_study_v5 as v5
import train_odds_v4 as v4
import train_v1 as v1

OUT=Path("research/frame_ml/output_v8_frozen")
OUT.mkdir(parents=True,exist_ok=True)
def save(x):
    (OUT/"summary.json").write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def stats(mask,sel,p,m,odds,y,cash,days):
    a=v5.assess(sel[mask],y[mask],cash[mask],days[mask],True)
    b=sel&mask[:,None]
    if b.any():
        win=np.arange(p.shape[1])[None,:]==y[:,None]
        hurdle=1/odds
        a["deduction_diagnostics"]={
            "mean_model_probability_pct":100*float(p[b].mean()),
            "mean_market_probability_pct":100*float(m[b].mean()),
            "mean_break_even_probability_pct":100*float(hurdle[b].mean()),
            "observed_ticket_hit_pct":100*float(win[b].mean()),
            "expected_hits":float(p[b].sum()),
            "observed_hits":int(win[b].sum()),
            "market_implied_return_pct":100*float((m[b]*odds[b]).mean()),
            "model_implied_return_pct":100*float((p[b]*odds[b]).mean()),
            "mean_break_even_uplift_over_market_pct":100*float((hurdle[b]/m[b]-1).mean()),
            "tickets_model_ev_below_break_even":int((p[b]*odds[b]<1).sum()),
            "median_selected_odds":float(np.median(odds[b])),
        }
        bands=[]
        for lo,hi in [(1,3),(3,5),(5,10),(10,20),(20,40),(40,80),(80,160),(160,np.inf)]:
            bb=b&(odds>=lo)&(odds<hi)
            n=int(bb.sum())
            if n:
                bands.append({"band":[lo,hi if np.isfinite(hi) else None],
                  "tickets":n,"hits":int(win[bb].sum()),
                  "model_expected_roi_pct":100*float((p[bb]*odds[bb]).mean()),
                  "actual_roi_pct":100*float((win[bb]*odds[bb]).mean()),
                  "mean_probability_pct":100*float(p[bb].mean()),
                  "mean_break_even_pct":100*float(hurdle[bb].mean())})
        a["odds_bands"]=bands
    return a

def run():
    assert os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM"),"missing archive key"
    rows=list(v1.records())
    target=[r for r in rows if "2023-01-01"<=r["day"]<"2026-07-01"]
    raw,coverage=v4.archive_join(target)
    joined=[r for r in target if r["rid"] in raw]
    # V5 proved these exact global orientations; do not infer from holdout outcomes.
    fixed={"chosen_using_2023":{k:{"transform":"transpose" if k in ("2wakutan","2shatan") else "identity"} for k in v4.MARKETS}}
    books=v5.corrected(raw,fixed);del raw
    # Only change the end of target predictions, not any training dates.
    v7.CUT="2026-07-01"
    expected={1:(329,34,39300,43640),2:(236,72,25700,29070)}
    report={"status":"RUNNING","coverage":coverage,
      "protocol":"V7 exact replay with 2023-24 market fitting, 2025 H1 model selection, 2025 H2 / 2026 H1 holdout. No policy retuning or skip conditions. Final odds only; previous V6 examined these dates.",
      "markets":{}}
    save(report)
    for k,(rs,car,direct) in v7.own_forecasts(rows,books).items():
        days=np.array([r["day"] for r in rs]);y=v1.labels(rs,k);cash=np.array([r["payout"][k-1] for r in rs])
        fit=days<"2025-01-01";dev=(days>="2025-01-01")&(days<"2025-07-01")
        h1=(days>="2025-07-01")&(days<"2026-01-01");h2=days>="2026-01-01"
        assert (int(fit.sum()),int(dev.sum()),int(h1.sum()),int(h2.sum()))==(4248,1064,916,938)
        odds,m,cp,other,base,xm,xf=v7.build_features(rs,car,direct,books,k)
        assert np.all(np.abs(odds[np.arange(len(y)),y]*100-cash)<=1),"quote and payout audit failed"
        if k==1:
            p=v7.tree(xm,y,fit);sel=(p*odds-1)*p>=.015
            spec=["market_tree","confidence",.015,1]
        else:
            p=v7.conditional(xf,m,y,fit,.15);sel=p*odds-.05*odds*np.sqrt(p*(1-p))>=.85
            spec=["full_residual_0.15","risk",.85,.05]
        a=stats(dev,sel,p,m,odds,y,cash,days)
        assert tuple(a[q] for q in ("races","hits","stake_yen","payout_yen"))==expected[k],("V7 reproduction mismatch",k,a)
        item={"spec":spec,"reproduced_development":a,
            "evaluation":{label:stats(mask,sel,p,m,odds,y,cash,days) for label,mask in (("2025H2",h1),("2026H1",h2),("combined",h1|h2))},
            "probability_logloss":{label:{"market":v4.score(m[mask],y[mask]),"model":v4.score(p[mask],y[mask])} for label,mask in (("2025H2",h1),("2026H1",h2),("combined",h1|h2))}}
        item["monthly"]={mo:stats(np.char.startswith(days,mo),sel,p,m,odds,y,cash,days) for mo in sorted({d[:7] for d in days[h1|h2]})}
        market="2枠単" if k==1 else "2枠複";report["markets"][market]=item
        print("V8_FROZEN",market,json.dumps({q:z for q,z in item.items() if q!="monthly"},ensure_ascii=False),flush=True)
        save(report)
    report["status"]="COMPLETE";save(report);print("V8_COMPLETE",flush=True)
if __name__=="__main__":run()
