"""Replay user-approved ranges, verify portable implementation against learned count features and archived interval metrics."""
from count_range import *
from release_adaptive import BOUNDS,predict,predict_race,linear
from release_predict import make_race
from collections import Counter
import hashlib,shutil
DEST=Path("haruq_adaptive_release");DEST.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def dump(p,o):Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
def main():
    bundle=read("frozen/models.json")
    assert bundle["source_run"]==46144645147 and read("frozen/parity.json")["status"]=="pass"
    bundle["bounds"]=BOUNDS;bundle["count_models"]={kind:read("adaptive/count_model_"+kind+".json") for kind in KINDS}
    bundle["count_source_run"]=46151348218
    bundle["counts_policy"]="adaptive_user_approved_ranges"
    del bundle["counts"]
    for m in bundle["count_models"].values():assert m["rank_model_source"]==46144645147
    report=read("adaptive/adaptive_count_report.json")
    assert report["frozen_source_sha256"]==hashlib.sha256(Path("frozen/models.json").read_bytes()).hexdigest()
    saved=pd.read_csv("adaptive/all_count_intervals.csv.gz")
    races=collect();assert len(races)==696;pay=payments(set(races))
    expected={};summary={};rows=[]
    for kind in KINDS:
        df,base,detail,cov=prepare(races,pay,kind,False)
        assert [cov[s+"_valid"] for s in PERIODS]==[202,131,171]
        frozen=frozen_scores(detail,bundle["models"][kind]);L,U=BOUNDS[kind]
        summary[kind]={}
        for s in PERIODS:
            z,fs=count_data(df,frozen,df.period.eq(s).to_numpy(),races)
            arr=arrays(z,np.array([linear(bundle["count_models"][kind],f) for f in fs]))
            met,d=measure_policy(arr,L,U);summary[kind][s]=met
            for x in d.itertuples():expected[(x.rid,kind)]=int(x.points)
            d["kind"]=kind;d["period"]=s;rows.append(d)
            if s=="validation":
                x=saved[(saved.kind==kind)&(saved.L==L)&(saved.U==U)].iloc[0]
                assert abs(met["roi"]-x.validation_roi)<1e-8 and abs(met["mean_points"]-x.validation_mean_points)<1e-8 and abs(met["hit_rate"]-x.validation_hit_rate)<1e-8,(kind,"archived interval mismatch")
    cards=load();seen=set();matches=0;qual=0;fixtures=[]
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
                seen.add(rid);rr=make_race(payload);eligible=all(rr[k] for k in ("A","B","C","D"))
                assert eligible==(rid in races),(rid,"qualification")
                if not eligible:continue
                qual+=1
                assert all(rr[k]==races[rid][k] for k in ("A","B","C","D","Cclean"))
                out=predict(payload,bundle);assert out["status"]=="qualified"
                for kind in KINDS:
                    key=(rid,kind)
                    if key not in expected:continue
                    bet=out["bets"][kind];k=expected[key]
                    assert bet["points"]==k,(key,bet["points"],k)
                    pp=verified(races[rid],kind,pay[rid].get(kind,set()))
                    ts=[tuple(t) for t in bet["tickets"]]
                    assert len(set(ts))==k
                    # Check exact original ticket priority, not just the count.
                    q=market_probabilities(races[rid],kind)
                    ranked=sorted(q,key=lambda t:(-portable_score(bundle["models"][kind],feature(races[rid],t,q[t],kind)[1]),-q[t],t))
                    assert ts==ranked[:k],(key,"ticket ranking")
                    matches+=1
                if period(date)=="test" and (rid,"exacta") in expected:fixtures.append(dict(input=payload,expected=out))
    assert len(seen)==19130 and qual==696 and matches==2520 and len(fixtures)==171
    dump(DEST/"models.json",bundle);dump(DEST/"fixtures.json",fixtures)
    dump(DEST/"parity.json",dict(status="pass",qualification_races=len(seen),qualified_races=qual,rank_and_count_matches=matches,test_fixtures=len(fixtures),validation_interval_matches=5,source_run=46144645147,count_source_run=46151348218,bounds=BOUNDS,live_validation=False,metrics=summary))
    pd.concat(rows,ignore_index=True).to_csv(DEST/"historical_count_decisions.csv.gz",index=False,compression="gzip")
    for name in ("release_predict.py","release_adaptive.py","HARUQ_ADAPTIVE_HANDOFF.md"):shutil.copy(Path(__file__).parent/name,DEST/name)
    print("ADAPTIVE_RELEASE_PASS",json.dumps(summary,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
