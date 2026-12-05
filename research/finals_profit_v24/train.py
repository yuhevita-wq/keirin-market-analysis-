"""Learn the realized monetary contribution of every legal 3rentan ticket.
Research only: no point cap, no production changes, no arbitrary score threshold.
All labels are actual 100-yen payouts (zero for losing combinations).
Candidate selection uses three earlier chronological windows and paired profit
against reconstructed V18 condition196, never the reused 324-race evaluation.
"""
import argparse
import hashlib
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path
import importlib.util
import numpy as np
import joblib
import xgboost as xgb

ROOT=Path(__file__).resolve().parents[1]
OUT=Path("profit_output")
COST=.95
SEED=2401
BLOCKS={"raw":list(range(55)),"upstream":list(range(113)),
        "derived":list(range(113,265)),"all":list(range(265))}
FAMILIES=("poisson","tweedie","square")
ROUNDS=(80,200,400)
# Search regression families, tree complexity, regularization, target
# stabilization and offset vs independently estimated gross return.
CONFIGS=list(itertools.product((2,4),(10.,40.),("raw","q99"),("offset","independent")))

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2))

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def load():
    p=Path("ablation_prepared/folds.joblib")
    a,b,c,h,manifest,meta=joblib.load(p)
    assert list(map(len,(a,b,c,h)))==[106,125,325,324]
    days=sorted({r["date"] for r in c});first=set(days[:len(days)//2])
    fs=[a,b,[r for r in c if r["date"] in first],[r for r in c if r["date"] not in first],h]
    for x,y in zip(fs,fs[1:]):
        assert max(r["date"] for r in x)<min(r["date"] for r in y)
    rows=sum(fs,[])
    assert len({str(r["rid"]) for r in rows})==880
    for r in rows:
        assert r["X"].shape==(r["n"],265)
        assert len(set(map(tuple,r["cs"])))==r["n"]
        assert 0<=r["winner"]<r["n"] and r["payout"]>0
    print("SOURCE",json.dumps({"sha256":sha(p),"folds":[{"n":len(f),"start":str(min(r["date"] for r in f)),"end":str(max(r["date"] for r in f))} for f in fs]}),flush=True)
    return fs,sha(p)

def prepare(r,block):
    # No target fields reach this function.
    assert "winner" not in r and "payout" not in r
    a=np.asarray(r["X"][:,BLOCKS[block]],np.float32)
    p=np.maximum(np.asarray(r["p"],float),1e-14);p/=p.sum()
    g=np.maximum(np.asarray(r["gbase"],float),1e-8)
    d=np.maximum(np.asarray(r["direct"],float),1e-8)
    base=np.maximum((p*g+d)/2,1e-8)
    X=np.column_stack([a,np.log(p),np.log(g),np.log(d),np.log(p*g),np.log(base)])
    X=np.where(np.isfinite(X),X,np.nan).astype(np.float32)
    return {"X":X,"base":base,"rid":str(r["rid"]),"date":str(r["date"]),
            "n":int(r["n"]),"tickets":tuple(map(tuple,r["cs"]))}

def inputs(rows,block):
    return [(prepare({k:v for k,v in r.items() if k not in ("winner","payout")},block),
             int(r["winner"]),float(r["payout"])) for r in rows]

def matrix(rows,family,config,train):
    depth,reg,cap,offset=config
    lens=np.array([f["n"] for f,_,_ in rows]);starts=np.r_[0,np.cumsum(lens)[:-1]]
    X=np.concatenate([f["X"] for f,_,_ in rows])
    base=np.concatenate([f["base"] for f,_,_ in rows])
    args={}
    if offset=="offset":
        args["base_margin"]=base if family=="square" else np.log(base)
    if train:
        y=np.zeros(len(X),np.float32)
        win=starts+np.array([i for _,i,_ in rows]);pay=np.array([p for _,_,p in rows])
        ceiling=float(np.quantile(pay,.99)) if cap=="q99" else float(pay.max())
        y[win]=np.minimum(pay,ceiling)
        w=np.repeat(1/lens,lens);w/=w.mean()
        args.update(label=y,weight=w)
        assert np.count_nonzero(y)==len(rows)
    else:ceiling=None
    return xgb.DMatrix(X,**args),lens,ceiling

def fit(rows,family,config,rounds):
    dm,lens,ceiling=matrix(rows,family,config,True)
    depth,reg,cap,offset=config
    params={"objective":{"poisson":"count:poisson","tweedie":"reg:tweedie","square":"reg:squarederror"}[family],
            "max_depth":depth,"lambda":reg,"eta":.035,"min_child_weight":10,
            "max_bin":128,"tree_method":"hist","nthread":2,"seed":SEED}
    if family=="tweedie":params["tweedie_variance_power"]=1.5
    if offset=="independent":
        mean=float(np.mean([p/f["n"] for f,_,p in rows]))
        params["base_score"]=max(mean,1e-6)
    model=xgb.train(params,dm,num_boost_round=rounds)
    return model,{"races":len(rows),"candidates":int(lens.sum()),"rounds":rounds,"training_payout_cap_units":ceiling}

def predict(model,rows,family,config,rounds):
    dm,lens,_=matrix(rows,family,config,False)
    raw=np.asarray(model.predict(dm,iteration_range=(0,rounds)),float)
    assert np.isfinite(raw).all()
    return np.split(np.maximum(raw,0),np.cumsum(lens)[:-1])

def select(score):
    assert np.isfinite(score).all() and len(score)>=2
    ix=np.flatnonzero(score>COST)
    forced=max(0,2-len(ix))
    if forced:ix=np.argsort(-score,kind="stable")[:2]
    return np.sort(ix),forced

def record(r,ids,forced):
    f,y,pay=r
    assert len(ids)>=2 and len(ids)==len(set(ids))
    hit=int(y in ids)
    return {"rid":f["rid"],"date":f["date"],"count":int(len(ids)),"hit":hit,
            "payout":100*pay*hit,"winner_payout":100*pay,"net":100*pay*hit-95*len(ids),
            "forced":int(forced),"ids":list(map(int,ids)),"winner":y}

def assess(rows,pred):
    return [record(r,*select(p)) for r,p in zip(rows,pred,strict=True)]

def metrics(rr):
    stake=100*sum(r["count"] for r in rr);payout=sum(r["payout"] for r in rr)
    day=defaultdict(float)
    for r in rr:day[r["date"]]+=r["net"]
    eq=np.r_[0,np.cumsum([day[k] for k in sorted(day)])]
    net=sum(r["net"] for r in rr)
    return {"races":len(rr),"hits":sum(r["hit"] for r in rr),"hit_rate":sum(r["hit"] for r in rr)/len(rr),
            "stake":stake,"payout":payout,"net":net,"roi":100*payout/stake+5,
            "roi_without_rebate":100*payout/stake,"mean_count":stake/100/len(rr),
            "max_count":max(r["count"] for r in rr),"forced":sum(r["forced"] for r in rr),
            "net_without_largest_payout":net-max(r["payout"] for r in rr),
            "net_without_best_day":net-max(0,max(day.values())),
            "drawdown":float(np.max(np.maximum.accumulate(eq)-eq))}

def paired(rr,base):
    assert [r["rid"] for r in rr]==[r["rid"] for r in base]
    day=defaultdict(float);added=removed=0;added_net=removed_net=0.
    for r,b in zip(rr,base,strict=True):
        day[r["date"]]+=r["net"]-b["net"]
        a=set(r["ids"])-set(b["ids"]);d=set(b["ids"])-set(r["ids"])
        added+=len(a);removed+=len(d)
        added_net+=r["winner_payout"]*(r["winner"] in a)-95*len(a)
        removed_net+=r["winner_payout"]*(r["winner"] in d)-95*len(d)
    delta=sum(day.values())
    assert np.isclose(delta,added_net-removed_net)
    vals=np.array(list(day.values()));i=np.random.default_rng(SEED).integers(0,len(vals),size=(3000,len(vals)))
    return {"net_delta":delta,"delta_without_best_day":delta-max(0,max(day.values())),
            "ci95":np.quantile(vals[i].sum(1),[.025,.975]).tolist(),
            "new_hits":sum(r["hit"]>b["hit"] for r,b in zip(rr,base)),
            "lost_hits":sum(r["hit"]<b["hit"] for r,b in zip(rr,base)),
            "added":added,"removed":removed,"added_net":added_net,"removed_net":removed_net}

def search(block,family):
    fs,digest=load()
    rows=[inputs(f,block) for f in fs[:4]]
    results={}
    for i in range(1,4):
        tr=sum(rows[:i],[]);va=rows[i]
        for config in CONFIGS:
            start=time.monotonic()
            m,info=fit(tr,family,config,max(ROUNDS))
            for n in ROUNDS:
                pred=predict(m,va,family,config,n)
                rr=assess(va,pred)
                key="|".join(map(str,(*config,n)))
                e=results.setdefault(key,{"block":block,"family":family,"config":list(config),"rounds":n,"windows":[]})
                e["windows"].append({"window":i,"train":len(tr),"test":len(va),"fit":info,
                                      "metrics":metrics(rr),"rows":rr})
            print("RETURN_FIT",block,family,i,config,info,"seconds",round(time.monotonic()-start,2),flush=True)
    assert len(results)==len(CONFIGS)*len(ROUNDS) and all(len(x["windows"])==3 for x in results.values())
    dump(OUT/"development.json",{"hash":digest,"block":block,"family":family,"candidates":list(results.values())})
    print("DEVELOPMENT_COMPLETE",block,family,len(results),flush=True)

def v18_module():
    p=ROOT/"finals_calibration_v18/train.py"
    s=importlib.util.spec_from_file_location("v18_profit_reference",p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def baseline(window):
    fs,digest=load();v18=v18_module()
    tr=sum(fs[:window],[]);va=fs[window]
    m,fit_info=v18.fit(tr)
    pred=v18.infer(va,m)
    rows=inputs(va,"raw")
    rr=[]
    for r,p in zip(rows,pred,strict=True):
        gross,_=v18.value(p,("consensus","conditional:0.03","q99"))
        ids,forced=v18.v17.select(gross)
        rr.append(record(r,ids,forced))
    dump(OUT/"reference.json",{"hash":digest,"window":window,"rows":rr,"metrics":metrics(rr),
                              "fit":fit_info})
    print("REFERENCE_COMPLETE",window,json.dumps(metrics(rr)),flush=True)

def select_development():
    fs,digest=load()
    paths=list(Path("all_profit").rglob("development.json"))
    refs=[json.loads(p.read_text()) for p in Path("all_profit").rglob("reference.json")]
    assert len(paths)==12 and len(refs)==3
    assert {x["hash"] for x in refs}=={digest}
    by={r["window"]:r for r in refs}
    assert set(by)=={1,2,3}
    records=[];seen=set()
    for p in paths:
        x=json.loads(p.read_text());assert x["hash"]==digest
        seen.add((x["block"],x["family"]))
        for rec in x["candidates"]:
            vs=[]
            for w in rec["windows"]:
                ref=by[w["window"]]
                q=paired(w["rows"],ref["rows"])
                vs.append({"window":w["window"],"metrics":w["metrics"],"paired":q})
            # Compare actual profit increments, not forecast accuracy. Require
            # positive incremental profit in every development period and
            # survival of deleting the single best gain day in each.
            supported=all(v["paired"]["net_delta"]>0 and v["paired"]["delta_without_best_day"]>=0
                          for v in vs)
            records.append({k:rec[k] for k in ("block","family","config","rounds")}|
                           {"windows":vs,"supported":supported,
                            "worst_delta_per_race":min(v["paired"]["net_delta"]/v["metrics"]["races"] for v in vs),
                            "total_delta":sum(v["paired"]["net_delta"] for v in vs)})
    assert len(seen)==12 and len(records)==12*len(CONFIGS)*len(ROUNDS)
    eligible=[r for r in records if r["supported"]]
    best=max(eligible or records,key=lambda r:(r["worst_delta_per_race"],r["total_delta"]))
    frozen={"candidate_count":len(records),"eligible_count":len(eligible),
            "selected":best,"development_supported":bool(eligible),
            "references":[{"window":r["window"],"metrics":r["metrics"]} for r in refs]}
    dump(OUT/"development_screen.json",{"frozen":frozen,"all":records})
    dump(OUT/"frozen.json",frozen)
    print("FROZEN_PROFIT_SELECTION",json.dumps(frozen),flush=True)
    return fs,frozen

def holdout():
    fs,frozen=select_development()
    c=frozen["selected"];block=c["block"];family=c["family"];config=tuple(c["config"]);n=c["rounds"]
    tr=inputs(sum(fs[:4],[]),block);ho=inputs(fs[4],block)
    m,info=fit(tr,family,config,n)
    pred=predict(m,ho,family,config,n);rr=assess(ho,pred)
    refs={}
    trace=json.loads(Path("frozen_exact/frozen_exact_races.json").read_text())
    for version,path in (("v18_196","v18/holdout_policy196.json"),("v20","v20/refit_v18_head_context_rows.json")):
        saved={str(r["rid"]):r for r in json.loads(Path(path).read_text())}
        checks={str(r["rid"]):r for r in trace if r["version"]==version}
        assert len(saved)==len(checks)==len(ho)==324
        base=[]
        for row in ho:
            f,y,pay=row;z=saved[f["rid"]]
            index={t:i for i,t in enumerate(f["tickets"])}
            ids=[index[tuple(t)] for t in z["tickets"]]
            b=record(row,ids,checks[f["rid"]]["forced"])
            assert b["hit"]==int(checks[f["rid"]]["hit"]) and b["count"]==checks[f["rid"]]["count"]
            base.append(b)
        refs[version]={"metrics":metrics(base),"paired":paired(rr,base)}
    result={"frozen":frozen,"evaluation":metrics(rr),"references":refs,"fit":info,
            "historical_holdout_reused":True,"production_change":False,
            "note":"If no development-supported candidate, this is a diagnostic only. No live odds; historical realized payout labels. 5% rebate assumed."}
    dump(OUT/"summary.json",result)
    dump(OUT/"race_predictions.json",[{"rid":f["rid"],"tickets":[list(t) for t in f["tickets"]],
          "gross_estimate_units":p.tolist(),"result":r} for (f,_,_),p,r in zip(ho,pred,rr,strict=True)])
    m.save_model(OUT/"research_model.json")
    print("FINAL_PROFIT_LEARNING_RESULT",json.dumps(result),flush=True)

def selftest():
    f={"X":np.array([[1.,0.],[0.,1.],[0.,0.]],np.float32),"base":np.array([1.,1.,1.]),
       "rid":"a","date":"2026-01-01","n":3,"tickets":((1,2,3),(2,1,3),(3,1,2))}
    rows=[({**f,"rid":str(i)},0,5.) for i in range(60)]
    for family in FAMILIES:
        for offset in ("offset","independent"):
            c=(2,10.,"raw",offset)
            m,_=fit(rows,family,c,10);p=predict(m,rows,family,c,10)
            assert len(p)==len(rows) and np.isfinite(p[0]).all()
            r=assess(rows,p);assert metrics(r)["races"]==60 and paired(r,r)["net_delta"]==0
    assert select(np.array([1.,2.,3.]))[0].tolist()==[0,1,2]
    assert select(np.array([.2,.1,.3]))[0].tolist()==[0,2]
    print("PROFIT LEARNING SELFTEST PASSED",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--block",choices=BLOCKS)
    p.add_argument("--family",choices=FAMILIES)
    p.add_argument("--reference",type=int,choices=(1,2,3))
    p.add_argument("--final",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:selftest()
    elif a.reference:baseline(a.reference)
    elif a.final:holdout()
    else:search(a.block,a.family)
