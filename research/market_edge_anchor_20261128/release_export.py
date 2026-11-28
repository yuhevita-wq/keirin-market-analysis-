"""Recreate only the selected original four-condition models, verify against archived decisions."""
from unrestricted import *
from release_predict import predict_race,make_race,predict,COUNTS
import sklearn,scipy,sys,hashlib
DEST=Path("haruq_release");DEST.mkdir(exist_ok=True)
REFERENCE=Path("reference/unrestricted_formations.csv.gz")
def fit_export(df,features):
    train=df.period.eq("train").to_numpy()
    first=(df.date<"2025-10-01").to_numpy()&train
    second=train&~first
    if min(df.loc[first,"rid"].nunique(),df.loc[second,"rid"].nunique())<5:raise ValueError("too few training dates")
    vec=DictVectorizer()
    Xtr=vec.fit_transform([f for f,m in zip(features,train) if m])
    X=vec.transform(features)
    assert X.shape[0]==len(df)
    y=df.gross.to_numpy()
    w=1/df.legal_count.to_numpy()
    scores={}
    for alpha in (0.001,0.01,0.1,1.0,10.0):
        model=make_pipeline(StandardScaler(with_mean=False),PoissonRegressor(alpha=alpha,max_iter=400,tol=1e-7))
        model.fit(X[first],y[first],poissonregressor__sample_weight=w[first])
        pred=np.clip(model.predict(X[second]),1e-10,1e12)
        scores[alpha]=float(mean_poisson_deviance(y[second],pred,sample_weight=w[second]))
    alpha=min(scores,key=scores.get)
    model=make_pipeline(StandardScaler(with_mean=False),PoissonRegressor(alpha=alpha,max_iter=400,tol=1e-7))
    model.fit(Xtr,y[train],poissonregressor__sample_weight=w[train])
    pred=np.clip(model.predict(X),1e-10,1e12)
    return pred,{"alpha":alpha,"training_time_split_losses":scores,"feature_count":X.shape[1]},vec,model

def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
def ticketset(s):
    return {tuple(map(int,t.split("-"))) for t in s.split(";")}
def main():
    assert REFERENCE.is_file(),"original artifact required"
    ref=pd.read_csv(REFERENCE,dtype={"rid":str})
    ref=ref[(ref["mode"]=="original")&(ref["model"]=="four_conditions")&(ref["policy"]=="multi_ticket")]
    assert len(ref)==855 and not ref.duplicated(["kind","rid"]).any(),len(ref)
    races=collect()
    assert dict(Counter(period(r["date"]) for r in races.values()))=={"train":285,"validation":177,"test":234}
    pay=payments(set(races))
    bundle=dict(source_commit="b644e9847c37b034c14d4eb356132cd9f7b052c0",source_run=46144645147,mode="original",counts=COUNTS,
        versions={"python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__,"scipy":scipy.__version__},
        models={})
    for kind,count in COUNTS.items():
        df,base,detail,cov=prepare(races,pay,kind,False)
        assert [cov[p+"_valid"] for p in PERIODS]==[202,131,171],(kind,cov)
        pred,meta,vec,model=fit_export(df,detail)
        ranked=rank_races(df,pred);cs={p:curve(ranked[p],int(df.legal_count.max())) for p in PERIODS}
        assert int(np.argmax(cs["validation"]["roi"][1:]))+2==count,kind
        scaler=model.named_steps["standardscaler"];reg=model.named_steps["poissonregressor"]
        bundle["models"][kind]=dict(feature_names=vec.get_feature_names_out().tolist(),scale=scaler.scale_.tolist(),coef=reg.coef_.tolist(),intercept=float(reg.intercept_),fit=meta)
        for rid,z in ranked["test"]:
            old=ref[(ref.kind==kind)&(ref.rid==rid)]
            assert len(old)==1,(kind,rid)
            assert set(z.ticket.iloc[:count])==ticketset(old.iloc[0].tickets),(kind,rid,"refitted model differs from original")
        print("REFIT_MATCH",kind,171,measure(cs["test"],count),flush=True)
    dump(DEST/"models.json",bundle)
    testids=set(ref.rid)
    rows=[];fixture=[];cards=load()
    # Re-read original input records, and replay inference without result fields.
    seen=set()
    for year in (2025,2026):
        with gzip.open(Path("data/odds_only")/f"odds_{year}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                obj=json.loads(line);rid=obj["race_id"]
                if rid not in cards or rid in seen:continue
                g=cards[rid];date=g.race_date.iloc[0]
                if date<"2025-07-01":continue
                # Full qualification parity for every valid historical book, not just test cases.
                def val(v):
                    x=pd.to_numeric(v,errors="coerce")
                    return int(x) if pd.notna(x) else None
                payload=dict(race_id=rid,race_date=date,odds=obj["odds"],riders=[
                    dict(car=int(x["car"]),history_n=val(x["prior_starts"]),history_top2_count=val(x["prior_top2"]),line_position=val(x["line_position"])) for x in g.to_dict("records")])
                cars=tuple(sorted(int(x["car"]) for x in payload["riders"]))
                if book(payload["odds"].get("3連単",{}),cars,3,True) is None or book(payload["odds"].get("3連複",{}),cars,3,False) is None:continue
                seen.add(rid)
                rr=make_race(payload);qualified=all(rr[k] for k in ("A","B","C","D"))
                assert qualified==(rid in races),(rid,"qualification mismatch")
                if qualified:
                    assert all(rr[k]==races[rid][k] for k in ("A","B","C","D","Cclean")),(rid,"membership mismatch")
                if rid not in testids:continue
                pred=predict(payload,bundle)
                assert pred["status"]=="qualified",(rid,pred)
                for kind in COUNTS:
                    old=ref[(ref.kind==kind)&(ref.rid==rid)].iloc[0]
                    assert {tuple(t) for t in pred["bets"][kind]["tickets"]}==ticketset(old.tickets),(rid,kind,"portable score mismatch")
                    rows.append(dict(rid=rid,kind=kind,match=True))
                if len(fixture)<12:fixture.append(dict(input=payload,expected=pred))
    assert len(rows)==855 and len(testids)==171
    dump(DEST/"fixtures.json",fixture)
    dump(DEST/"parity.json",dict(status="pass",original_run=46144645147,qualification_races=len(seen),qualified_races=len(races),test_races=len(testids),ticket_set_matches=len(rows),reference_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),live_validation=False))
    print("RELEASE_PARITY_PASS",len(seen),len(rows),flush=True)
if __name__=="__main__":main()
