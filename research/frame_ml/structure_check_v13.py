"""Fixed V12 structural hypotheses, historical accounting only.
No fitting, thresholds optimized on returns, or live wagering.
Frame translation distinguishes exact event from ambiguous frame coverage.
"""
import json,os
from pathlib import Path
import numpy as np
import observe_race_structure_v12 as v12
import train_v1 as v1
import train_odds_v4 as v4
import final_study_v5 as v5
OUT=Path("research/frame_ml/output_v13_structure_check")
OUT.mkdir(parents=True,exist_ok=True)
def masks(r):
    lm=r["f"]["line"]
    same=np.array([lm[a][0]==lm[b][0] for a,b in v1.PAIRS])
    lead=np.array([v12.role(r,a)=="leader" and v12.role(r,b)=="second" for a,b in v1.PAIRS])
    chase=np.array([v12.role(r,a)=="second" and v12.role(r,b)=="leader" for a,b in v1.PAIRS])
    d=v12.describe(r);c=d["contest"]
    close=c is not None and c["b_gap"]<=4 and c["score_gap"]<=4.53+1e-9
    outside=np.array([c is not None and lm[a][0] not in c["two_top_lines"] for a,b in v1.PAIRS])
    return {"same_line_top2":same,"same_line_front_two":same&(lead|chase),
        "same_line_leader_second":same&lead,"same_line_second_leader":same&chase,
        "3222_close_outside_top2B":outside&bool(close and d["topology"]=="3-2-2-2"),
        "333_close_top2B":~outside&bool(close and d["topology"]=="3-3-3")}
def main():
    v12.CUT="2026-07-01"
    rows=v12.records()
    raw,cov=v4.archive_join([r for r in rows if r["day"]>="2023-01-01"])
    fixed={"chosen_using_2023":{k:{"transform":"transpose" if k in ("2wakutan","2shatan") else "identity"} for k in v4.MARKETS}}
    books=v5.corrected(raw,fixed);del raw
    rs=[r for r in rows if r["rid"] in books]
    car=v5.official_car(rs)
    ds=np.array([r["day"] for r in rs]);yy=v1.labels(rs,0)
    allmask=[masks(r) for r in rs];names=list(allmask[0])
    report={"status":"RUNNING","coverage":cov,"protocol":{
        "hypotheses":"V12 fixed, no threshold searches; 4 and 4.53 discovery medians",
        "periods":"2024 and 2025H1 previously examined in V12; 2025H2 and 2026H1 previously examined in other models",
        "accounting":"each included historical outcome counted at 100 yen; actual official payout; no new betting policy optimized",
        "frame_translation":"strict = every underlying ordered car outcome satisfies event; cover = at least one satisfies, so unrelated outcomes may also settle",
        "scope":"final odds, not pre-close execution; no live purchases; top3 two-line frequency cannot directly establish two-place returns"},"periods":{}}
    for label,lo,hi in [("2024","2024-01-01","2025-01-01"),("2025H1","2025-01-01","2025-07-01"),("2025H2","2025-07-01","2026-01-01"),("2026H1","2026-01-01","2026-07-01")]:
        ix=(ds>=lo)&(ds<hi);out={}
        for market,idx in [("2shatan",np.arange(72)),("2wakutan",v1.O_IDX),("2wakufuku",v1.U_IDX[v1.O_IDX])]:
            n=len(v4.MARKETS[market])
            o=np.array([books[r["rid"]][market] for r in rs],float)[ix]
            y=idx[yy[ix]]
            payout=np.array([v5.truth(r,market,car)[1] for r,b in zip(rs,ix) if b],float)
            assert np.isfinite(payout).all()
            assert np.all(np.abs(o[np.arange(len(y)),y]*100-payout)<=1)
            market_p=v5.norm(1/o);results={}
            for name in names:
                event=np.stack([m[name] for m in allmask])[ix]
                options={"exact":event} if market=="2shatan" else {
                    "strict":np.stack([event[:,idx==j].all(1) for j in range(n)],1),
                    "cover":np.stack([event[:,idx==j].any(1) for j in range(n)],1)}
                for mode,sel in options.items():
                    if not sel.any():continue
                    a=v5.assess(sel,y,payout,ds[ix],True)
                    elig=sel.any(1);hit=sel[np.arange(len(y)),y]
                    a["market_event_pct"]=100*float((sel*market_p).sum(1)[elig].mean())
                    a["actual_event_pct"]=100*float(hit[elig].mean())
                    a["original_structure_hits"]=int((event[np.arange(len(y)),yy[ix]]&elig).sum())
                    a["settled_outside_original_structure_hits"]=int((hit&~event[np.arange(len(y)),yy[ix]]).sum())
                    a["payout_stress_5pct_roi"]=float(a["roi_pct"]*.95)
                    results[name+"/"+mode]=a
            out[market]=results
        report["periods"][label]=out
        print("V13_PERIOD",label,json.dumps(out,ensure_ascii=False),flush=True)
        (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    report["status"]="COMPLETE";(OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));print("V13_COMPLETE",flush=True)
if __name__=="__main__":main()
