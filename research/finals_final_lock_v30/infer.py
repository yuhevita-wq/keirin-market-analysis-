"""Locked V20 reference and optional V28 forced-only shadow. Never fit.
The public predict() returns only the reference. Shadow is research-only.
Input must be the existing genuine pre-race V2/V5 feature payload.
"""
import argparse,hashlib,importlib.util,json,os,shutil,sys
from pathlib import Path
import numpy as np
import joblib
ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
    s=importlib.util.spec_from_file_location(name,ROOT/path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
v20=module("locked_v20","finals_work_v20/infer.py")
v28=module("locked_v28","finals_v20_rerank_v28/train.py")
v27=v28.v27
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_assets(base="."):
    base=Path(base)
    a=v20.load_assets(base)
    dec=json.loads((base/"final_lock/decision.json").read_text())
    assert dec["reference"]=="V20" and dec["production_updated"] is False
    p=base/"v28_report/research_model.joblib"
    assert digest(p)==dec["model_hashes"]["V28"]
    a["shadow"]=joblib.load(p)
    a["shadow_hash"]=digest(p)
    return a
def predict(a,assets,unit_yen=100):
    # Exact original V20 path; never run shadow implicitly.
    return v20.predict(a,assets,unit_yen)
def shadow_from_v10(r,assets,base_out,unit_yen=100):
    if not base_out["forced_minimum"]:return None
    r={k:x for k,x in r.items() if k not in ("y","pay","true","target","favorite_lost")}
    inp=v20.v17.make_input(r,v20.old.OLD_POLICY)
    x=v20.v18.calibration_input(inp,v20.v17.predict(inp,assets["v17"]["model"]))
    assert x["X"].shape[1]==265
    X=x["X"][:,v20.KEEP];GX,GP=v20.v18.group_features(X,x["p"],x["groups"])
    masked={**x,"X":X,"GX":GX,"GP":GP}
    pp,gg,dd=v20.v18.predict(masked,assets["composition"]["model"])
    p=v27.v25.norm(pp["conditional:0.03"])
    gs=np.stack([gg[k] for k in v20.GK]);ds=np.stack([dd[k] for k in v20.DK])
    g=gg["learned:q99"];d=np.median(ds,axis=0)
    ids=v27.v25.select(np.minimum(p*g,d))
    assert set(map(tuple,base_out["tickets"]))=={tuple(r["cs"][i]) for i in ids}
    assert len(ids)==2
    x={k:v for k,v in x.items() if k not in ("winner","payout")}
    z=v27.inputs(x,p,g,d,gs,ds,ids)
    z["tickets"]=list(map(tuple,r["cs"]))
    m=assets["shadow"];s=m["spec"]
    assert s["policy"]=="same_consensus"
    q=v28.predict_probability([z],s,m["probability"],s["rounds"])[0]
    pay=v28.payouts([z],m["payout"])[0]
    score=np.minimum(q*pay,d)
    chosen=v28.order(score)[:2]
    return {"race_id":r["rid"],"model":"V28-forced-only-research",
            "research_only":True,"tickets":[list(r["cs"][i]) for i in chosen],
            "point_count":2,"unit_yen":unit_yen,"stake_yen":2*unit_yen,
            "stakes_yen":[unit_yen]*2,"forced_minimum":base_out["forced_minimum"],
            "model_sha256":assets["shadow_hash"]}
def compare(a,assets,unit_yen=100):
    r=v20.old.v10_live(a,assets)
    out=v20.predict_from_v10(r,assets,unit_yen)
    return out,shadow_from_v10(r,assets,out,unit_yen)
def parity():
    assets=load_assets()
    fs,_=v20.old.j.load();h=fs[3]
    expected=json.loads(Path("v20_expected/refit_v18_head_context_rows.json").read_text())
    base={str(x["rid"]):x for x in expected}
    z=v29rows={str(x["rid"]):x for x in json.loads(Path("final_lock/V28_forced_only_rows.json").read_text())}
    data=v27.load()[3];source={str(r["rid"]):r for r in data}
    assert len(h)==len(base)==len(z)==len(source)==324
    rows=[];inputs=[];diff=[];shadow_diff=[]
    for a in h:
        safe=v20.old.clean_v5(a);out,shadow=compare(safe,assets)
        rid=str(out["race_id"]);b=base[rid];zrow=z[rid]
        tickets=out["tickets"];paid=a["r"]["paid"]["3rentan"]
        pay=sum(paid.get(tuple(t),0) for t in tickets)
        if tickets!=b["tickets"] or len(tickets)!=b["k"] or not np.isclose(pay,b["payout"]):
            diff.append({"rid":rid,"expected":b["tickets"],"actual":tickets})
        assert out["stakes_yen"]==[100]*len(tickets)
        sh=tickets if shadow is None else shadow["tickets"]
        if shadow is not None:
            want=[source[rid]["tickets"][i] for i in zrow["ids"]]
            if set(map(tuple,sh))!=set(map(tuple,want)):shadow_diff.append({"rid":rid,"actual":sh,"expected":want})
        else:assert zrow["forced"]==0
        sh_pay=sum(paid.get(tuple(t),0) for t in sh)
        rows.append({"rid":rid,"tickets":tickets,"stake":out["stake_yen"],"payout":pay,
                     "shadow_tickets":sh,"shadow_payout":sh_pay,"forced_minimum":out["forced_minimum"]})
        inputs.append(safe)
    stake=sum(x["stake"] for x in rows);pay=sum(x["payout"] for x in rows);sh=sum(x["shadow_payout"] for x in rows)
    report={"races":324,"reference_matches":324-len(diff),"shadow_forced_matches":55-len(shadow_diff),
            "forced_races":sum(bool(x["forced_minimum"]) for x in rows),"stake":stake,"reference_payout":pay,
            "reference_profit":pay-.95*stake,"shadow_payout":sh,"shadow_profit":sh-.95*stake,
            "reference_differences":diff,"shadow_differences":shadow_diff,
            "input_scope":"genuine frozen label-free V2/V5 fixtures; V6 onward exact parity only; live collection and V2/V5 feature recreation not tested"}
    v28.dump(Path("final_lock/parity.json"),report)
    v28.dump(Path("final_lock/parity_rows.json"),rows)
    print("FINAL_PARITY",json.dumps(report),flush=True)
    assert not diff and stake==208500 and np.isclose(pay-.95*stake,171615)
    assert not shadow_diff and report["forced_races"]==55 and np.isclose(sh-.95*stake,226305)
    joblib.dump(inputs,"final_lock/label_free_v5_fixtures.joblib",compress=3)
def package():
    # Exact model bytes and tested source; no keys, no live credentials.
    dest=Path("work_bundle")
    dest.mkdir(exist_ok=True)
    folders=("finals_only_20261203","finals_points_20261204","finals_relationship_v5",
             "finals_joint_v6","finals_relevant_v9","finals_selection_v10","finals_allocation_v11",
             "finals_marginal_v17","finals_calibration_v18","finals_work_v18","finals_work_v20",
             "finals_v20_breadth_v25","finals_v20_sparse_v27","finals_v20_rerank_v28",
             "finals_v20_forced_v29","finals_final_lock_v30")
    for d in folders:
        p=ROOT/d;assert p.is_dir(),d
        for f in p.rglob("*.py"):
            if "__pycache__" in f.parts:continue
            target=dest/"research"/f.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,target)
    for p in ("v9/3rentan/models.joblib","v10/3rentan/models.joblib","v17/model.joblib",
              "v21/composition_model.joblib","v28_report/research_model.joblib",
              "final_lock/decision.json","final_lock/development_lock.json","final_lock/parity.json",
              "final_lock/parity_rows.json","final_lock/label_free_v5_fixtures.joblib"):
        t=dest/p;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,t)
    shutil.copy2(ROOT/"finals_final_lock_v30/WORK_HANDOFF.md",dest/"WORK_HANDOFF.md")
    (dest/"requirements.txt").write_text("numpy==1.26.4\nscipy==1.13.1\nscikit-learn==1.5.2\njoblib==1.4.2\nxgboost==2.1.4\n")
    files={str(f.relative_to(dest)):digest(f) for f in sorted(dest.rglob("*")) if f.is_file()}
    v28.dump(dest/"SOURCE_LOCK.json",{"commit":os.environ.get("GITHUB_SHA"),"reference":"V20",
                "shadow":"V28_forced_only","python":"3.11","files_sha256":files,
                "live_data_verified":False,"no_retraining":True})
    print("WORK_BUNDLE_READY",len(files),flush=True)
def verify_bundle():
    base=Path(".")
    manifest=json.loads((base/"SOURCE_LOCK.json").read_text())
    for p,sha in manifest["files_sha256"].items():assert digest(base/p)==sha,p
    assets=load_assets(base)
    fixtures=joblib.load("final_lock/label_free_v5_fixtures.joblib")
    rows=json.loads(Path("final_lock/parity_rows.json").read_text())
    assert len(fixtures)==len(rows)==324
    for a,want in zip(fixtures,rows,strict=True):
        out,shadow=compare(a,assets)
        assert str(out["race_id"])==want["rid"] and out["tickets"]==want["tickets"]
        assert out["stake_yen"]==want["stake"]
        got=out["tickets"] if shadow is None else shadow["tickets"]
        assert set(map(tuple,got))==set(map(tuple,want["shadow_tickets"]))
    print("BUNDLE_REPLAY_OK",len(rows),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parity",action="store_true")
    p.add_argument("--package",action="store_true");p.add_argument("--verify-bundle",action="store_true")
    a=p.parse_args()
    if a.parity:parity()
    elif a.package:package()
    elif a.verify_bundle:verify_bundle()
