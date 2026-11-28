"""Use already frozen coefficients; verify user-selected counts without any retraining."""
from unrestricted import collect,payments,verified,period,book,load,KINDS,PERIODS
from release_predict import predict,predict_race,make_race,COUNTS
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip,hashlib
import pandas as pd
import numpy as np
import math
OUT=Path("haruq_revised_release");OUT.mkdir(exist_ok=True)
OLD=Path("frozen/models.json")
BASE=Path("reference")
OLD_COUNTS={"exacta":2,"quinella":15,"wide":4,"trio":3,"trifecta":2}
def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
def main():
    old=json.loads(OLD.read_text());parity=json.loads(Path("frozen/parity.json").read_text())
    assert parity["status"]=="pass" and parity["ticket_set_matches"]==855 and parity["qualification_races"]==19130
    assert old["counts"]==OLD_COUNTS and old["source_run"]==46144645147
    bundle=dict(old);bundle["counts"]=COUNTS;bundle["count_revision"]="user-selected 2026-11-28; original models unchanged"
    assert bundle["models"]==old["models"]
    dump(OUT/"models.json",bundle)
    ref=pd.read_csv(BASE/"unrestricted_formations.csv.gz",dtype={"rid":str})
    ref=ref[(ref["mode"]=="original")&(ref["model"]=="four_conditions")&(ref["policy"]=="multi_ticket")]
    expected=pd.read_csv(BASE/"all_legal_counts.csv.gz")
    expected=expected[(expected["mode"]=="original")&(expected["model"]=="four_conditions")]
    archive={(x.kind,x.rid):{tuple(map(int,t.split("-"))) for t in x.tickets.split(";")} for x in ref.itertuples()}
    races=collect();assert len(races)==696
    pay=payments(set(races));cards=load();seen=set();rows=[];fixtures=[];qualified=0
    reference_checks=0
    for year in (2025,2026):
        with gzip.open(Path("data/odds_only")/f"odds_{year}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                obj=json.loads(line);rid=obj["race_id"]
                if rid not in cards or rid in seen:continue
                g=cards[rid];date=g.race_date.iloc[0]
                if date<"2025-07-01":continue
                def val(v):
                    x=pd.to_numeric(v,errors="coerce")
                    return int(x) if pd.notna(x) else None
                payload=dict(race_id=rid,race_date=date,odds=obj["odds"],riders=[dict(car=int(x["car"]),history_n=val(x["prior_starts"]),history_top2_count=val(x["prior_top2"]),line_position=val(x["line_position"])) for x in g.to_dict("records")])
                cars=tuple(sorted(int(x["car"]) for x in payload["riders"]))
                if book(payload["odds"].get("3連単",{}),cars,3,True) is None or book(payload["odds"].get("3連複",{}),cars,3,False) is None:continue
                seen.add(rid);rr=make_race(payload)
                eligible=all(rr[k] for k in ("A","B","C","D"))
                assert eligible==(rid in races),(rid,"qualification mismatch")
                if not eligible:continue
                qualified+=1
                assert all(rr[k]==races[rid][k] for k in ("A","B","C","D","Cclean"))
                out=predict(payload,bundle);assert out["status"]=="qualified"
                per=period(date)
                for kind,k in COUNTS.items():
                    pp=verified(races[rid],kind,pay[rid].get(kind,set()))
                    if pp is None:continue
                    ts=[tuple(t) for t in out["bets"][kind]["tickets"]]
                    assert len(ts)==k and len(set(ts))==k
                    if per=="test":
                        prior=archive[(kind,rid)]
                        if k==OLD_COUNTS[kind]:assert set(ts)==prior,(rid,kind)
                        elif k<OLD_COUNTS[kind]:assert set(ts)<=prior,(rid,kind)
                        else:assert set(ts[:OLD_COUNTS[kind]])==prior,(rid,kind)
                        reference_checks+=1
                    payout=sum(pp.get(t,0) for t in ts)
                    rows.append(dict(rid=rid,date=date,period=per,kind=kind,points=k,payout_yen=payout,hit=payout>0,tickets=";".join("-".join(map(str,t)) for t in ts),formation=out["bets"][kind]["formation"]))
                if per=="test" and ("exacta",rid) in archive:fixtures.append(dict(input=payload,expected=out))
    assert len(seen)==19130 and qualified==696 and reference_checks==855 and len(fixtures)==171
    df=pd.DataFrame(rows);assert len(df)==504*5
    summary=[]
    for (kind,per),z in df.groupby(["kind","period"]):
        k=COUNTS[kind];roi=100*(z.payout_yen/(100*z.points)).mean();hit=z.hit.mean()
        ex=expected[(expected.kind==kind)&(expected.period==per)&(expected["count"]==k)]
        assert len(ex)==1
        x=ex.iloc[0]
        assert len(z)==x.races and abs(roi-x.roi)<1e-8 and abs(hit-x.hit_rate)<1e-10,(kind,per,roi,x.roi,hit,x.hit_rate)
        summary.append(dict(kind=kind,period=per,points=k,races=len(z),roi=float(roi),hits=int(z.hit.sum()),hit_rate=float(hit)))
    df.to_csv(OUT/"revised_decisions.csv.gz",index=False,compression="gzip")
    dump(OUT/"fixtures.json",fixtures)
    dump(OUT/"parity.json",dict(status="pass",qualification_races=len(seen),qualified_races=qualified,original_ticket_relationship_checks=reference_checks,test_races=len(fixtures),all_period_metrics_matches=len(summary),counts=COUNTS,source_frozen_run=46148673944,original_model_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),model_coefficients_unchanged=True,live_validation=False,metrics=summary))
    print("REVISED_PARITY_PASS",json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
