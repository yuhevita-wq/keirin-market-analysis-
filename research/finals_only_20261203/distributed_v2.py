"""Distributed runner for research_v2. Same 19 specs, same folds, same objective."""
import argparse
import hashlib
import math
import time
import json
from pathlib import Path
import numpy as np
import joblib
import research_v2 as v

DATA=Path("finals_prepared")
SEARCH=Path("finals_search")
OUT=Path("finals_output_v2")

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def prepare():
    DATA.mkdir(exist_ok=True)
    v.src.add=v.collect
    v.src.ingest()
    raw=v.prep()
    v.AUDIT["usable_finals"]=len(raw)
    v.AUDIT["groups"]=dict(v.Counter(r["group"] for r in raw))
    print("FEATURE BUILD",len(raw),flush=True)
    items=[v.make_features(r) for r in raw]
    # The data are produced once, shared byte-for-byte by every job.
    joblib.dump(items,DATA/"items.joblib",compress=3)
    write(DATA/"audit.json",v.AUDIT)
    write(DATA/"manifest.json",{"items_sha256":sha(DATA/"items.joblib"),"audit_sha256":sha(DATA/"audit.json"),"races":len(items),"specs":len(v.candidate_specs()),"folds":v.FOLDS,"hold":v.HOLD})
    print("PREPARED",len(items),flush=True)

def load():
    manifest=json.loads((DATA/"manifest.json").read_text())
    assert sha(DATA/"items.joblib")==manifest["items_sha256"],"data hash mismatch"
    assert sha(DATA/"audit.json")==manifest["audit_sha256"],"audit hash mismatch"
    audit=json.loads((DATA/"audit.json").read_text())
    v.AUDIT.clear();v.AUDIT.update(audit)
    v.src.AUDIT.clear();v.src.AUDIT.update(audit["sources"])
    items=joblib.load(DATA/"items.joblib")
    assert len(items)==manifest["races"]
    assert manifest["specs"]==len(v.candidate_specs())
    assert manifest["folds"]==[list(x) for x in v.FOLDS] and manifest["hold"]==v.HOLD
    return items,manifest

def partitions(items):
    folds=[]
    for start,end in v.FOLDS:
        tr=[a for a in items if a["r"]["date"]<start]
        va=[a for a in items if start<=a["r"]["date"]<end]
        if len(tr)<100 or len(va)<50:raise RuntimeError(f"insufficient fold {start}: {len(tr)}/{len(va)}")
        folds.append((tr,va))
    hold=[a for a in items if a["r"]["date"]>=v.HOLD]
    if len(hold)<50:raise RuntimeError("insufficient final holdout")
    return folds,hold

def search(idx):
    items,manifest=load()
    folds,_=partitions(items)
    block,kind,config=v.candidate_specs()[idx]
    target=SEARCH/f"config-{idx:02d}";target.mkdir(parents=True,exist_ok=True)
    start_time=time.monotonic();oof=[];details=[];oof_items=[];oof_struct=[]
    for j,(tr,va) in enumerate(folds):
        sm=v.structure_fit(tr);sp=v.structure_prob(sm,va)
        m,info=v.fit(tr,block,kind,config);logits=v.logits(m,va)
        oof.extend(logits);oof_items.extend(va);oof_struct.extend(sp)
        details.append({"fold":v.FOLDS[j],"fit":info,"uncalibrated":v.metrics(va,[v.softmax(x) for x in logits])})
        joblib.dump({"logits":logits,"structure":sp,"ids":[a["r"]["rid"] for a in va],"detail":details[-1]},target/f"fold-{j}.joblib",compress=3)
        print("FIT",idx,block,kind,j,info,flush=True)
        del m,sm
    best_cal=None
    for t in (.65,.8,1.,1.25,1.6,2.0):
        for alpha in (0,.25,.5,.75,1.0):
            p=[v.adjust(a,z,t,s,alpha) for a,z,s in zip(oof_items,oof,oof_struct)]
            nll=float(np.mean([-math.log(max(q[a["y"]],1e-15)) for a,q in zip(oof_items,p)]))
            if best_cal is None or nll<best_cal["metrics"]["podium_nll"]:
                best_cal={"temperature":t,"structure_mix":alpha,"metrics":{"podium_nll":nll}};cal_p=p
    best_cal["metrics"]=v.metrics(oof_items,cal_p)
    rec={"id":idx,"block":block,"kind":kind,"config":config,"folds":details,"calibration":best_cal,"seconds":time.monotonic()-start_time}
    pred_path=target/"predictions.joblib"
    joblib.dump({"ids":[a["r"]["rid"] for a in oof_items],"probabilities":cal_p},pred_path,compress=3)
    write(target/"result.json",{"data_sha256":manifest["items_sha256"],"prediction_sha256":sha(pred_path),"record":rec})
    print("DONE CONFIG",idx,rec["calibration"],flush=True)

def finish():
    items,manifest=load()
    folds,hold=partitions(items)
    oo=[a for _,va in folds for a in va];ids=[a["r"]["rid"] for a in oo]
    reports=[];preds={}
    for i,(block,kind,config) in enumerate(v.candidate_specs()):
        folder=SEARCH/f"config-{i:02d}"
        d=json.loads((folder/"result.json").read_text());r=d["record"]
        assert d["data_sha256"]==manifest["items_sha256"] and r["id"]==i
        assert (r["block"],r["kind"],r["config"])==(block,kind,config)
        assert len(r["folds"])==len(v.FOLDS)
        for detail,fold in zip(r["folds"],v.FOLDS):assert detail["fold"]==list(fold)
        f=folder/"predictions.joblib";assert sha(f)==d["prediction_sha256"]
        p=joblib.load(f);assert p["ids"]==ids and len(p["probabilities"])==len(oo)
        for a,q in zip(oo,p["probabilities"]):
            assert len(q)==len(a["c"]) and np.all(np.isfinite(q)) and np.all(q>=0) and np.isclose(q.sum(),1)
        # Verify the selection metric from the saved predictions.
        met=v.metrics(oo,p["probabilities"])
        assert abs(met["podium_nll"]-r["calibration"]["metrics"]["podium_nll"])<1e-10
        reports.append(r);preds[i]=p["probabilities"]
    assert sum(len(r["folds"]) for r in reports)==57
    OUT.mkdir(exist_ok=True)
    write(OUT/"audit.json",v.AUDIT);write(OUT/"search.json",reports)
    best=min(reports,key=lambda r:r["calibration"]["metrics"]["podium_nll"])
    best_preds=preds[best["id"]]
    write(OUT/"frozen.json",best)
    print("FROZEN CONFIG",best["id"],flush=True)
    pre=[a for a in items if a["r"]["date"]<v.HOLD]
    m,info=v.fit(pre,best["block"],best["kind"],best["config"])
    sm=v.structure_fit(pre);sp=v.structure_prob(sm,hold)
    t=best["calibration"]["temperature"];alpha=best["calibration"]["structure_mix"]
    hp=[v.adjust(a,z,t,s,alpha) for a,z,s in zip(hold,v.logits(m,hold),sp)]
    joblib.dump({"podium_model":m,"structure_model":sm,"temperature":t,"structure_mix":alpha,"features":v.AUDIT["feature_blocks"],"train_before":v.HOLD},OUT/"model.joblib")
    def grouped(a,p):
        return {g:v.metrics([x for x in a if x["r"]["group"]==g],[q for x,q in zip(a,p) if x["r"]["group"]==g]) for g in v.GROUPS}
    result={"selected":best,"train_final":info,"holdout":v.metrics(hold,hp),"holdout_by_group":grouped(hold,hp),"rolling_validation_by_group":grouped(oo,best_preds),"holdout_uniform":v.metrics(hold,[np.full(len(a["c"]),1/len(a["c"])) for a in hold]),"structure_holdout":v.distributions(hold,hp),"role_structure_holdout":v.role_report(hold,hp),"structure_rolling_validation":v.distributions(oo,best_preds),"fixed_top_n_holdout":v.cash_report(hold,hp),"fixed_top_n_rolling_validation_exploratory":v.cash_report(oo,best_preds),"limits":["No pre-deadline odds snapshots; final price benchmark is retrospective only.","Historical entry capture time is not certified pre-race.","G1/G2 and G3 may have no independent 2026H2 test; rolling validation is not final test.","No selected purchase rule, no live ROI guarantee.","Structure correction has line features even in individual/no_line variants; these are not pure ablations."]}
    write(OUT/"report.json",result)
    result["final_odds_market_validation_only"]=v.market_benchmark(oo,best_preds)
    write(OUT/"report.json",result)
    print("COMPLETE",result["holdout"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","search","finish"]);p.add_argument("--config",type=int)
    a=p.parse_args()
    if a.stage=="prepare":prepare()
    elif a.stage=="search":
        if a.config is None or not 0<=a.config<len(v.candidate_specs()):p.error("invalid config")
        search(a.config)
    else:finish()
