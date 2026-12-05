"""V20 breadth root-cause study. Freeze the actual deployed research policy.
No changes to its ticket set, thresholds, model, or production.
Fit diagnostic models only, and distinguish deterministic gate attribution
from statistical associations with realized loss. Historical holdout reused.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import importlib.util
import hashlib
import json
import numpy as np
import joblib
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
OUT=Path("breadth_output")
COST=.95
SEED=2501
EXPECTED="f91b9137a355368197bc9992ebe427b3dd1ee3c9f8078e95fec69eebd9547920"

def js(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)

def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=js,allow_nan=False))

def load_module():
    p=ROOT/"finals_pruning_v20/train.py"
    s=importlib.util.spec_from_file_location("v20_breadth",p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m

def log(x):return np.log(np.maximum(x,1e-12))
def norm(x):
    a=np.maximum(np.asarray(x,float),1e-14)
    return a/a.sum()

def select(s):
    ids=np.flatnonzero(s>COST)
    if len(ids)<2:ids=np.argsort(-s,kind="stable")[:2]
    return np.sort(ids)

def span(rows):
    return {"n":len(rows),"start":str(min(r["date"] for r in rows)),
            "end":str(max(r["date"] for r in rows))}

def source():
    a,b,c,h,manifest,meta=joblib.load("ablation_prepared/folds.joblib")
    assert list(map(len,(a,b,c,h)))==[106,125,325,324]
    days=sorted({r["date"] for r in c});d=set(days[:len(days)//2])
    fs=[a,b,[r for r in c if r["date"] in d],[r for r in c if r["date"] not in d],h]
    for x,y in zip(fs,fs[1:]):
        assert max(r["date"] for r in x)<min(r["date"] for r in y)
    assert len({r["rid"] for f in fs for r in f})==880
    return fs

def quant(x):
    return np.quantile(np.asarray(x,float),[0,.25,.5,.75,.9,1]).tolist()

def mass_summary(p,ids):
    v=np.bincount(np.asarray(ids,int),weights=p)
    return [float(np.max(v)),float(np.sum(v*v)),float(-np.sum(v*log(v)))]

def features(r,p,g,d,gs,ds,ids):
    f=p*g;s=np.minimum(f,d);n=len(s);k=len(ids)
    all_scores=np.column_stack([log(p),log(g),log(d),log(f),log(s)])
    # Features are computed without result or realized payout.
    assert "winner" not in r and "payout" not in r
    count=np.asarray([k,n,k/n,np.sum(f>COST),np.sum(d>COST),
                      np.sum((f>COST)&(d<=COST)),np.sum((d>COST)&(f<=COST))],float)
    race=np.asarray([np.log(n),*mass_summary(p,r["head"]),*mass_summary(p,r["pair"]),
                     *mass_summary(p,r["line"]),
                     float(-np.dot(p,log(p))),float(np.dot(p,p))])
    raw=np.asarray(r["X"][:,:55],float);raw=np.where(np.isfinite(raw),raw,np.nan)
    ok=np.isfinite(raw);den=ok.sum(0)
    mean=np.divide(np.where(ok,raw,0).sum(0),den,out=np.full(55,np.nan),where=den>0)
    std=np.sqrt(np.divide(np.where(ok,(raw-mean)**2,0).sum(0),den,
                         out=np.full(55,np.nan),where=den>0))
    base=np.r_[race,mean,std,den/n]
    score=np.r_[np.sum(p[ids]),np.sum(f[ids]),np.sum(d[ids]),np.sum(s[ids]),
                np.sum(f),np.sum(d),np.sum(s),
                np.quantile(all_scores,[0,.25,.5,.75,.9,1],axis=0).ravel(),
                np.quantile(all_scores[ids],[0,.25,.5,.75,.9,1],axis=0).ravel()]
    def component(a):
        return np.r_[np.quantile(log(a),[.1,.5,.9],axis=1).ravel(),
                     np.quantile(log(a[:,ids]),[.1,.5,.9],axis=1).ravel(),
                     np.mean(np.std(log(a),axis=0)),np.mean(np.std(log(a[:,ids]),axis=0))]
    components=np.r_[component(gs),component(ds),
                     np.sum(p[ids]*(gs[:,ids]),axis=1),ds[:,ids].sum(axis=1)]
    return {"count":count,"race":base,"score":score,"components":components}

def analyze(r,v20,m):
    x={k:v for k,v in r.items() if k not in ("winner","payout")}
    (masked,),keep=v20.masked([x],"v18_head_context")
    pp,gg,dd=v20.v18.predict(masked,m)
    p=norm(pp["conditional:0.03"])
    gs=np.stack([gg[k] for k in v20.GK]);ds=np.stack([dd[k] for k in v20.DK])
    g=np.median(gs,axis=0);d=np.median(ds,axis=0)
    assert np.allclose(g,gg["learned:q99"])
    f=p*g;s=np.minimum(f,d);ids=select(s)
    y=int(r["winner"]);pay=float(r["payout"]);hit=bool(y in ids)
    # Deterministic component deletion probes. These are not candidate policies;
    # no altered ticket set is deployed or chosen on any outcome.
    probes={}
    def probe(name,other):
        a=set(other.tolist())-set(ids.tolist());b=set(ids.tolist())-set(other.tolist())
        probes[name]={"count":len(other),"added":len(a),"removed":len(b),
                      "added_net":pay*(y in a)-COST*len(a),
                      "removed_net":pay*(y in b)-COST*len(b),
                      "delta":pay*((y in a)-(y in b))-COST*(len(a)-len(b))}
    for i,k in enumerate(v20.GK):
        probe("payout:"+k,select(np.minimum(p*np.median(np.delete(gs,i,axis=0),axis=0),d)))
    for i,k in enumerate(v20.DK):
        probe("direct:"+k,select(np.minimum(f,np.median(np.delete(ds,i,axis=0),axis=0))))
    # Gate decomposition: which estimator(s) constrain the selected candidates?
    lim=f[ids]<=d[ids]
    row={"rid":str(r["rid"]),"date":str(r["date"]),"group":str(r["group"]),
         "count":len(ids),"hit":hit,"winner":list(r["cs"][y]),"winning_payout":pay,
         "gross":pay*hit,"net":pay*hit-COST*len(ids),
         "selected":list(map(int,ids)),"expected_gross":float(s[ids].sum()),
         "expected_factor_gross":float(f[ids].sum()),"expected_direct_gross":float(d[ids].sum()),
         "coverage":float(p[ids].sum()),"factor_pass":int((f>COST).sum()),
         "direct_pass":int((d>COST).sum()),"both_pass":int(((f>COST)&(d>COST)).sum()),
         "factor_limited":int(lim.sum()),"direct_limited":int((~lim).sum()),
         "winner_factor":float(f[y]),"winner_direct":float(d[y]),
         "winner_probability":float(p[y]),"winner_estimated_payout":float(g[y]),
         "selected_score_quantiles":quant(s[ids]),"probes":probes,
         "features":features(x,p,g,d,gs,ds,ids)}
    assert row["count"]==max(2,row["both_pass"])
    assert np.isclose(row["net"],row["gross"]-COST*row["count"])
    # Per-ticket data for the same selected population; never input actual labels.
    row["candidate_audit"]=[{"ticket":list(r["cs"][i]),"p":float(p[i]),"g":float(g[i]),
        "d":float(d[i]),"consensus":float(s[i]),
        "payout_components":gs[:,i].tolist(),"direct_components":ds[:,i].tolist(),
        "hit":bool(i==y)} for i in ids]
    return row

def extract(window):
    fs=source();v20=load_module()
    tr=sum(fs[:window],[]);test=fs[window]
    if window==4:
        path=Path("v21/composition_model.joblib")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==EXPECTED
        z=joblib.load(path)
        _,keep=v20.masked([test[0]],"v18_head_context")
        assert list(z["keep"])==keep and tuple(z["payout_keys"])==v20.GK and tuple(z["direct_keys"])==v20.DK
        m=z["model"];info={"frozen":True,"hash":EXPECTED}
        saved={str(r["rid"]):r for r in json.loads(Path("v20/refit_v18_head_context_rows.json").read_text())}
    else:
        masked,_=v20.masked(tr,"v18_head_context")
        m,info=v20.v18.fit(masked)
        saved=None
    rows=[]
    for r in test:
        x=analyze(r,v20,m)
        if saved is not None:
            z=saved[x["rid"]]
            assert {tuple(r["cs"][i]) for i in x["selected"]}==set(map(tuple,z["tickets"]))
            assert x["hit"]==bool(z["hit"]) and len(x["selected"])==len(z["tickets"])
        rows.append(x)
    OUT.mkdir(exist_ok=True)
    joblib.dump({"window":window,"train":span(tr),"test":span(test),
                 "fit":info,"rows":rows},OUT/"extracted.joblib",compress=3)
    print("BREADTH_EXTRACTED",window,span(test),"max",max(r["count"] for r in rows),
          "21plus",sum(r["count"]>=21 for r in rows),flush=True)

def summarize(rows):
    if not rows:return {"races":0}
    k=sum(r["count"] for r in rows);cash=sum(r["gross"] for r in rows)
    exp=sum(r["expected_gross"] for r in rows)
    hits=sum(r["hit"] for r in rows);p=sum(r["coverage"] for r in rows)
    return {"races":len(rows),"tickets":k,"hits":hits,"hit_rate":hits/len(rows),
            "expected_hits":p,"observed_gross_yen":100*cash,
            "expected_gross_yen":100*exp,"net_yen":100*(cash-COST*k),
            "roi":100*cash/k+5,"mean_count":k/len(rows),
            "gross_calibration_ratio":cash/exp if exp else None,
            "coverage_calibration_ratio":hits/p if p else None,
            "mean_factor_pass":float(np.mean([r["factor_pass"] for r in rows])),
            "mean_direct_pass":float(np.mean([r["direct_pass"] for r in rows])),
            "factor_limited":sum(r["factor_limited"] for r in rows),
            "direct_limited":sum(r["direct_limited"] for r in rows),
            "probes":{k:{a:sum(r["probes"][k][a] for r in rows)*(100 if a.endswith("net") or a=="delta" else 1)
                          for a in ("added","removed","added_net","removed_net","delta")}
                      for k in rows[0]["probes"]}}

BLOCKS=("count","race","score","components")
DESIGNS={"count_only":("count",),"race_only":("race",),
         "scores_only":("score",),"components_only":("components",),
         "all":BLOCKS,**{"without_"+k:tuple(z for z in BLOCKS if z!=k) for k in BLOCKS}}
def matrix(rows,blocks):
    return np.stack([np.concatenate([r["features"][k] for k in blocks]) for r in rows])

def outcome(rows,target):
    if target=="gross":
        return np.array([r["gross"] for r in rows]),np.maximum([r["expected_gross"] for r in rows],1e-8)
    return np.array([r["hit"] for r in rows],float),np.clip([r["coverage"] for r in rows],1e-7,1-1e-7)

def link(base,target):
    return log(base) if target=="gross" else log(base)-np.log1p(-base)

def inverse(z,target):
    z=np.clip(z,-25,25)
    return np.exp(z) if target=="gross" else 1/(1+np.exp(-z))

def fit_predict(train,test,blocks,target,kind,reg):
    X=matrix(train,blocks);T=matrix(test,blocks)
    y,b=outcome(train,target);_,bt=outcome(test,target)
    z=link(b,target);zt=link(bt,target)
    if kind=="linear":
        im=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True)
        sc=StandardScaler()
        a=np.clip(sc.fit_transform(im.fit_transform(X)),-8,8)
        c=np.clip(sc.transform(im.transform(T)),-8,8)
        a=np.column_stack([np.ones(len(a)),a]);c=np.column_stack([np.ones(len(c)),c])
        scale=max(float(y.mean()),1.) if target=="gross" else 1.
        def fn(w):
            raw=z+a@w;cl=np.clip(raw,-25,25);mu=inverse(cl,target)
            loss=(mu-y*cl) if target=="gross" else np.logaddexp(0,cl)-y*cl
            extra=raw-cl
            grad=((mu-y)*(raw==cl)+extra)/scale
            return float(np.mean(loss+.5*extra**2)/scale+.5*reg*np.dot(w[1:],w[1:])),a.T@grad/len(a)+np.r_[0.,reg*w[1:]]
        opt=minimize(fn,np.zeros(a.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":500,"ftol":1e-10})
        assert np.isfinite(opt.x).all()
        return inverse(zt+c@opt.x,target)
    dm=xgb.DMatrix(X,label=y,base_margin=z)
    mt=xgb.DMatrix(T,base_margin=zt)
    m=xgb.train({"objective":"count:poisson" if target=="gross" else "binary:logistic",
                 "max_depth":2,"eta":.035,"lambda":reg,"min_child_weight":8,
                 "nthread":2,"seed":SEED,"max_bin":64},dm,num_boost_round=160)
    p=np.asarray(m.predict(mt),float)
    return np.maximum(p,1e-8) if target=="gross" else np.clip(p,1e-7,1-1e-7)

def losses(y,p,target):
    if target=="gross":
        p=np.maximum(p,1e-8)
        # Poisson deviance, also valid as a conditional mean scoring rule.
        return 2*(np.where(y>0,y*log(np.maximum(y,1e-12)/p),0)-y+p)
    p=np.clip(p,1e-7,1-1e-7)
    return -y*np.log(p)-(1-y)*np.log1p(-p)

def ci(rows,delta):
    d=defaultdict(list)
    for r,v in zip(rows,delta,strict=True):d[r["date"]].append(v)
    s=np.array([sum(x) for x in d.values()]);n=np.array([len(x) for x in d.values()])
    idx=np.random.default_rng(SEED).integers(0,len(s),size=(3000,len(s)))
    return np.quantile(s[idx].sum(1)/n[idx].sum(1),[.025,.975]).tolist()

def diagnostics(train,test,target):
    y,b=outcome(test,target);base=losses(y,b,target)
    out={}
    for name,blocks in DESIGNS.items():
        for kind,regs in (("linear",(.1,1.,10.)),("tree",(10.,40.))):
            for reg in regs:
                p=fit_predict(train,test,blocks,target,kind,reg)
                l=losses(y,p,target);delta=base-l
                wide=np.array([r["count"]>=21 for r in test])
                key=f"{name}:{kind}:{reg}"
                out[key]={"loss":float(l.mean()),"baseline":float(base.mean()),"gain":float(delta.mean()),
                          "ci95":ci(test,delta),"wide_races":int(wide.sum()),
                          "wide_actual_sum":float(y[wide].sum()),"wide_base_sum":float(b[wide].sum()),
                          "wide_pred_sum":float(p[wide].sum()),"wide_gain":float(delta[wide].mean()) if wide.any() else None}
    return out

def aggregate():
    paths=list(Path("all_breadth").rglob("extracted.joblib"));assert len(paths)==4
    data={x["window"]:x for x in map(joblib.load,paths)}
    assert set(data)=={1,2,3,4}
    folds=[data[i]["rows"] for i in range(1,5)]
    assert list(map(len,folds))==[125,167,158,324]
    # Full distribution + previously observed 21+ cohort; bins are reporting
    # only and never used as a purchasing rule.
    bands=((2,4),(5,7),(8,10),(11,15),(16,20),(21,999))
    summary={}
    for i,rows in enumerate(folds,1):
        s={"all":summarize(rows),"bands":{f"{a}-{b}":summarize([r for r in rows if a<=r["count"]<=b]) for a,b in bands}}
        s["wide_cases"]=[{k:v for k,v in r.items() if k not in ("features",)} for r in rows if r["count"]>=21]
        summary[str(i)]=s
        print("BREADTH_COHORT",i,json.dumps({k:v for k,v in s.items() if k!="wide_cases"},default=js),flush=True)
    results={}
    for target in ("gross","hit"):
        ds=[]
        for i in (1,2):
            tr=sum(folds[:i],[]);te=folds[i]
            assert max(r["date"] for r in tr)<min(r["date"] for r in te)
            ds.append(diagnostics(tr,te,target))
        keys=ds[0].keys()
        # Diagnostic choice only, based on both earlier windows. Retain all
        # candidates, including negative results and all drop-block comparisons.
        scores={k:{"gain":[x[k]["gain"] for x in ds],
                   "supported":all(x[k]["gain"]>0 for x in ds),
                   "mean_gain":float(np.mean([x[k]["gain"] for x in ds]))} for k in keys}
        picked=max(keys,key=lambda k:scores[k]["mean_gain"])
        frozen={"chosen":picked,"supported":scores[picked]["supported"],"scores":scores}
        name,kind,reg=picked.split(":")
        tr=sum(folds[:3],[]);te=folds[3];y,b=outcome(te,target)
        p=fit_predict(tr,te,DESIGNS[name],target,kind,float(reg))
        delta=losses(y,b,target)-losses(y,p,target)
        wide=np.array([r["count"]>=21 for r in te])
        report={"frozen":frozen,"development":ds,"holdout":{"gain":float(delta.mean()),"ci95":ci(te,delta),
                    "wide_races":int(wide.sum()),"wide_actual":float(y[wide].sum()),
                    "wide_baseline":float(b[wide].sum()),"wide_predicted":float(p[wide].sum()),
                    "wide_gain":float(delta[wide].mean()) if wide.any() else None}}
        results[target]=report
        print("BREADTH_LEARNING",target,json.dumps({"chosen":picked,"supported":frozen["supported"],
              "development_gains":scores[picked]["gain"],"holdout":report["holdout"]}),flush=True)
    dump(OUT/"summary.json",{"cohorts":summary,"learning":results,"historical_holdout_reused":True,
          "production_changed":False,"limits":["Small wide cohorts; no causal claim from associations.",
          "Leave-one-estimator probes show deterministic count sensitivity, not causal prediction error.",
          "Historical earlier folds use forward refits of the V20 specification, not the frozen final model.",
          "No new purchase rule, no cap, no recommendation to change version."]})
    print("BREADTH_CAUSE_STUDY_COMPLETE",flush=True)

def selftest():
    assert select(np.array([.2,.1,.3])).tolist()==[0,2]
    assert select(np.array([.96,1.2,3.])).tolist()==[0,1,2]
    def sample(i):
        k=i%4+2;hit=int(i%3==0)
        return {"date":f"2026-01-{i%28+1:02d}","count":k,"hit":hit,"gross":float(hit*10),
                "coverage":.3,"expected_gross":float(k),"features":{z:np.array([i%3,k],float) for z in BLOCKS}}
    tr=[sample(i) for i in range(80)];te=[sample(i) for i in range(80,100)]
    for target in ("gross","hit"):
        for kind in ("linear","tree"):
            p=fit_predict(tr,te,BLOCKS,target,kind,10.)
            assert np.isfinite(p).all() and len(p)==len(te)
    print("BREADTH_DIAGNOSTIC_SELFTEST_PASSED",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--extract",type=int,choices=(1,2,3,4))
    p.add_argument("--aggregate",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:selftest()
    elif a.aggregate:aggregate()
    else:extract(a.extract)
