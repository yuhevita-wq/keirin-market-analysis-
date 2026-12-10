"""V10: odds-blind, coherent race-structure forecast and independent market audit.
Train only on racecards, published lines, and earlier race outcomes.
Market quotes are loaded only after every probability model is fitted and selected.
No ticket selection, odds-based fitting, legacy skip, or live wagering.
Development ends 2025-06-30.
"""
import json,os,sys,warnings
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import final_study_v5 as v5
import train_odds_v4 as v4
import train_v1 as v1

OUT=Path("research/frame_ml/output_v10_core")
OUT.mkdir(parents=True,exist_ok=True)
CUT="2025-07-01"
def save(x):
    (OUT/"summary.json").write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def features(rows,k=0,kind="full_line"):
    return np.stack([r["f"][kind][k] for r in rows]).astype(np.float32,copy=False)
def first_features(x):
    # Every first-place candidate has exactly eight distinct second-place
    # candidates. Aggregate opponent context without referencing the outcome.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",category=RuntimeWarning)
        return np.nanmean(x.reshape(-1,9,8,x.shape[-1]),axis=2,dtype=np.float32)
def fit_factorized(train,target,kind):
    # P(a,b) = P(a first) * P(b second | a first).
    # All 72 ordered outcomes form a single coherent distribution.
    labels=v1.labels(train,0)
    first=labels//8;second=labels%8
    # Build bounded-size arrays: only conditional rows for the observed winner.
    xs=[];zs=[]
    for i in range(0,len(train),128):
        x=features(train[i:i+128],kind=kind)
        xx=x.reshape(-1,9,8,x.shape[-1])
        xs.append(first_features(x))
        zs.append(xx[np.arange(len(x)),first[i:i+128]])
    x=np.concatenate(xs);z=np.concatenate(zs);del xs,zs
    a=v1.make_model("histgb");b=v1.make_model("histgb")
    with threadpool_limits(limits=4):
        a.fit(x.reshape(-1,x.shape[-1]),(np.arange(9)[None,:]==first[:,None]).ravel())
        b.fit(z.reshape(-1,z.shape[-1]),(np.arange(8)[None,:]==second[:,None]).ravel())
        del x,z
        out=[]
        for i in range(0,len(target),128):
            xx=features(target[i:i+128],kind=kind)
            f=first_features(xx)
            p1=v1.normalize(a.predict_proba(f.reshape(-1,f.shape[-1]))[:,1].reshape(-1,9))
            p2=v1.normalize(b.predict_proba(xx.reshape(-1,xx.shape[-1]))[:,1].reshape(-1,8)).reshape(-1,9,8)
            out.append((p1[:,:,None]*p2).reshape(-1,72))
    p=np.concatenate(out)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    print("CORE_FACTOR_FIT",kind,len(train),len(target),flush=True)
    return p
def forecast(train,target):
    pair=v5.fit_base(train,target,0)
    fact=fit_factorized(train,target,"full_line")
    no_line=fit_factorized(train,target,"ability_only")
    return {"joint_pair":pair,"factorized_full_line":fact,
        "factorized_ability_only":no_line,"joint_factor_blend":.5*(pair+fact)}
def frame(p,k):
    po=v1.agg(p,v1.O_IDX,33)
    return po if k==1 else v1.agg(po,v1.U_IDX,18)
def score(p,y):
    return {"logloss":v4.score(p,y),
      "brier":float(np.mean(np.sum((p-np.eye(p.shape[1])[y])**2,axis=1))),
      "top1_hit_pct":100*float(np.mean(p.argmax(1)==y))}
def structure(p,rs):
    y=v1.labels(rs,0)
    # In addition to exact pair prediction, test the actual joint race events.
    # V1 basic_line has same-line indicator as final column.
    line=np.stack([r["f"]["basic_line"][0][:,-1] for r in rs])>0.5
    masks={"same_line_top_two":line,
           "different_line_top_two":~line,
           "same_frame_top_two":np.broadcast_to(np.array([v1.FRAME[a]==v1.FRAME[b] for a,b in v1.PAIRS])[None,:],p.shape)}
    out={}
    for name,z in masks.items():
        q=(p*z).sum(1);hit=z[np.arange(len(y)),y]
        out[name]={"predicted_pct":100*float(q.mean()),"actual_pct":100*float(hit.mean()),
            "brier":float(np.mean((q-hit)**2))}
    # First rider probability is internally consistent with the joint pair.
    p1=p.reshape(-1,9,8).sum(2)
    out["winner"]=score(p1,y//8)
    return out
def market_audit(p,m,o,y):
    hit=np.arange(p.shape[1])[None,:]==y[:,None]
    ratio=p/np.maximum(m,1e-12)
    out=[]
    # Diagnostic bins only: not filters, not ticket recommendations.
    for lo,hi in [(0,.5),(.5,.8),(.8,1),(1,1.15),(1.15,1.33),(1.33,1.6),(1.6,2),(2,np.inf)]:
        z=(ratio>=lo)&(ratio<hi)
        if not z.any():continue
        n=int(z.sum());observed=int(hit[z].sum());me=float(m[z].sum());pe=float(p[z].sum())
        out.append({"own_to_market_probability_ratio":[lo,None if not np.isfinite(hi) else hi],
          "candidate_count":n,"actual_hits":observed,"own_expected_hits":pe,"market_expected_hits":me,
          "actual_to_market_hits_ratio":observed/me if me else None,
          "actual_to_own_hits_ratio":observed/pe if pe else None,
          "mean_break_even_uplift_over_market_pct":100*float((1/o[z]/m[z]-1).mean()),
          "actual_unit_return_pct":100*float((o[z]*hit[z]).mean())})
    return out
def run():
    assert os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM"),"missing archive key"
    rows=[r for r in v1.records() if r["day"]<CUT]
    periods=[("2024","2024-01-01","2025-01-01"),("2025H1","2025-01-01",CUT)]
    predictions={};groups={}
    report={"status":"RUNNING","protocol":{
      "train":"racecards and outcomes strictly earlier than each period",
      "model_selection":"2024 ordered-car joint log loss only, before odds access",
      "development_check":"2025 H1",
      "scope":"all eligible cards used to train and select; later odds audit on matched subset",
      "odds":"no odds or market variables in the core, not even for model selection",
      "coherence":"ordered car probability -> ordered frames -> unordered frames",
      "no_ticket_policy":True,"no_legacy_skip":True,"final_odds_only":True},"periods":{}}
    for label,start,end in periods:
        train=[r for r in rows if r["day"]<start]
        rs=sorted([r for r in rows if start<=r["day"]<end],key=lambda r:(r["day"],r["rid"]))
        assert len(train)>=300 and len(rs)>=300
        p=forecast(train,rs);predictions[label]=p;groups[label]=rs
        y=v1.labels(rs,0)
        scores={name:{"ordered_car":score(q,y),
              "ordered_frame":score(frame(q,1),v1.labels(rs,1)),
              "unordered_frame":score(frame(q,2),v1.labels(rs,2)),
              "structure":structure(q,rs)} for name,q in p.items()}
        report["periods"][label]={"n_train":len(train),"n_races":len(rs),"core_scores":scores}
        save(report)
    chosen=min(report["periods"]["2024"]["core_scores"],key=lambda n:report["periods"]["2024"]["core_scores"][n]["ordered_car"]["logloss"])
    report["core_selected_without_odds"]=chosen
    save(report);print("V10_CORE_LOCKED",chosen,flush=True)
    # Odds first become available here: after both periods' models are fixed.
    target=[r for label in groups for r in groups[label]]
    raw,coverage=v4.archive_join(target)
    fixed={"chosen_using_2023":{k:{"transform":"transpose" if k in ("2wakutan","2shatan") else "identity"} for k in v4.MARKETS}}
    books=v5.corrected(raw,fixed);del raw
    report["coverage"]=coverage
    for label,rs in groups.items():
        mask=np.array([r["rid"] in books for r in rs])
        matched=[r for r,b in zip(rs,mask) if b]
        entry=report["periods"][label]
        entry["matched"]=len(matched)
        entry["market_audit"]={}
        for k,kind in [(1,"2wakutan"),(2,"2wakufuku")]:
            o=np.array([books[r["rid"]][kind] for r in matched],float)
            m=v5.norm(1/o);y=v1.labels(matched,k);cash=np.array([r["payout"][k-1] for r in matched])
            assert np.all(np.abs(o[np.arange(len(y)),y]*100-cash)<=1)
            p=frame(predictions[label][chosen][mask],k)
            entry["market_audit"][kind]={"core":score(p,y),"market":score(m,y),
               "probability_disagreement":market_audit(p,m,o,y)}
        print("V10_PERIOD",label,json.dumps(entry,ensure_ascii=False),flush=True)
        save(report)
    report["status"]="COMPLETE";save(report);print("V10_COMPLETE",flush=True)
if __name__=="__main__":
    if "--selftest" in sys.argv:
        assert all(v1.PAIRS[i][0]==i//8+1 for i in range(72))
        p=np.full((2,72),1/72)
        assert np.allclose(frame(p,1).sum(1),1) and np.allclose(frame(p,2).sum(1),1)
        assert first_features(np.ones((2,72,4),np.float32)).shape==(2,9,4)
        print("SELFTEST_OK")
    else:run()
