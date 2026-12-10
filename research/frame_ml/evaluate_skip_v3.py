"""V3: reproduce V2 selected probability model, test post-prediction race skip.
No outcome filters or candidate masking. No live bets. Fixed historical rule."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import train_v2 as v2
import train_v1 as v1
OUT=Path("research/frame_ml/output_v3")
OUT.mkdir(parents=True,exist_ok=True)
def stats(mask,hit,pay,k):
    races=int(mask.sum()); hits=int((mask&hit).sum())
    stake=races*k*100; payout=int(pay[mask&hit].sum())
    return dict(races=races,hits=hits,stake_yen=stake,payout_yen=payout,net_yen=payout-stake,roi_pct=100*payout/stake if stake else None,hit_rate_pct=100*hits/races if races else None)
def evaluate(rows,p,k):
    pairs=v1.ORDERED if k==1 else v1.UNORDERED
    singleton=np.array([a<=3 and b<=3 for a,b in pairs])
    labels=v1.labels(rows,k)
    pay=np.array([r["payout"][k-1] for r in rows])
    # Sort complete original predicted probability vector; never rerank after a skip.
    rank=np.argsort(-p,axis=1,kind="stable")
    hit=rank[:,0]==labels
    skip=singleton[rank[:,0]]
    allmask=np.ones(len(rows),dtype=bool)
    baseline=stats(allmask,hit,pay,1)
    kept=stats(~skip,hit,pay,1)
    skipped=stats(skip,hit,pay,1)
    assert baseline["stake_yen"]==kept["stake_yen"]+skipped["stake_yen"]
    assert baseline["payout_yen"]==kept["payout_yen"]+skipped["payout_yen"]
    assert baseline["hits"]==kept["hits"]+skipped["hits"]
    months=defaultdict(list)
    for i,r in enumerate(rows):months[r["day"][:7]].append(i)
    monthly={}
    for m,ids in sorted(months.items()):
        mask=np.zeros(len(rows),bool);mask[ids]=True
        monthly[m]={"all":stats(mask,hit,pay,1),"kept":stats(mask&~skip,hit,pay,1),"skipped":stats(mask&skip,hit,pay,1)}
    return {"baseline":baseline,"after_skip":kept,"skipped_counterfactual":skipped,"roi_delta_pp":kept["roi_pct"]-baseline["roi_pct"] if kept["roi_pct"] is not None else None,"net_delta_yen":kept["net_yen"]-baseline["net_yen"],"monthly":monthly}
def run():
    groups=defaultdict(list)
    for r in v1.records():groups[r["split"]].append(r)
    counts={s:len(groups[s]) for s in ("train","valid","test")}
    assert counts=={"train":6908,"valid":1128,"test":2030},counts
    train=groups["train"]
    car=v2.fit_predict(train,groups,0,"histgb","full_line")
    out={"counts":counts,"rule":"One top-ranked original prediction; skip race iff both predicted frames are 1-3. No replacement. 100 yen hypothetical stakes. Fixed V2 selected blend 75% car / 25% direct.","note":"V2 evaluation periods reused; retrospective, not independent confirmation. No final odds used. Mixed multipoint cases intentionally out of scope.","markets":{}}
    expected={1:{"valid":(237,102860),"test":(406,177950)},2:{"valid":(371,100670),"test":(644,168490)}}
    for k,name in ((1,"2枠単"),(2,"2枠複")):
        direct=v2.fit_predict(train,groups,k,"histgb","full_line")
        market={}
        for split in ("valid","test"):
            p=v1.agg(car[split],v1.O_IDX,33)
            if k==2:p=v1.agg(p,v1.U_IDX,18)
            p=.75*p+.25*direct[split]
            a=evaluate(groups[split],p,k)
            b=a["baseline"]
            assert (b["hits"],b["payout_yen"])==expected[k][split],("V2 reproduction mismatch",name,split,b)
            market[split]=a
        out["markets"][name]=market
        print("FRAME_SKIP_RESULT",name,json.dumps({s:{kk:vv for kk,vv in m.items() if kk!="monthly"} for s,m in market.items()},ensure_ascii=False),flush=True)
        (OUT/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
    out["status"]="COMPLETE"
    (OUT/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__":run()
