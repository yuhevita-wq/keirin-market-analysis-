"""Frozen-model capability diagnosis, not a new ticket model or policy.
All 265 existing columns; forward-only diagnostic fits on previously scored races.
No race result, payout or winning index is provided to a forecast feature function.
Actual prefixes and winning tickets are used only to define conditional diagnostics.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
import joblib
import xgboost as xgb
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "finals_stage_frozen_v22"))
from trace_frozen import frozen_scores, load_module
from stage_training import make_features, rank, selection, fit_choice, predict_choice
OUT = Path("capability_output")
STAGES = ("first", "second_given_first", "third_given_first_two")
BLOCKS = {"all": slice(0,265), "original": slice(0,55),
          "derived": slice(55,265), "none": slice(0,0)}
SEED = 2121

def normalize(p):
    p = np.maximum(np.asarray(p,dtype=float),1e-14)
    return p/p.sum()

def pool(X, ix, p):
    x = X[ix]
    good = np.isfinite(x)
    w = normalize(p[ix])[:,None]
    den = (w*good).sum(0)
    return np.divide((np.where(good,x,0)*w).sum(0),den,
        out=np.full(x.shape[1],np.nan),where=den>0)

def prepare(row, p, g, d):
    f = make_features(row)
    X = np.asarray(row["X"],float)
    assert X.shape == (len(p),265)
    X = np.where(np.isfinite(X),X,np.nan)
    groups = {}
    for prefix, indices in f["cells"].items():
        options = f["groups"][prefix][2]
        probs = normalize([p[ix].sum() for ix in indices])
        groups[prefix] = (np.stack([pool(X,ix,p) for ix in indices]),probs,options)
    selected, forced = selection(np.minimum(p*g,d))
    # Race-level features never depend on the winner.
    finite = np.isfinite(X)
    count = finite.sum(0)
    mean = np.divide(np.where(finite,X,0).sum(0),count,
        out=np.full(265,np.nan),where=count>0)
    std = np.sqrt(np.divide(np.where(finite,(X-mean)**2,0).sum(0),count,
        out=np.full(265,np.nan),where=count>0))
    score = np.column_stack((p,g,d,p*g))
    scores = np.concatenate([np.quantile(score,q,axis=0) for q in (0,.25,.5,.75,1)])
    return {"f":f,"X":X,"groups":groups,"p":p,"g":g,"d":d,
            "selected":selected,"forced":forced,
            "race_features":np.r_[mean,std,count/len(p),scores,len(selected),forced]}

def targets(row, z):
    y = int(row["winner"])
    actual = z["f"]["tickets"][y]
    pay = float(row["payout"])
    hit = y in z["selected"]
    covered = rank(z["p"])[y] <= len(z["selected"])
    stages=[]
    for depth in range(3):
        X,p,options=z["groups"][actual[:depth]]
        stages.append((X,p,options.index(actual[depth])))
    return {"rid":str(row["rid"]),"date":str(row["date"]),"stages":stages,
            "hit":int(hit),"coverage":int(covered),
            "selection_exclusion":int(covered and not hit),
            "log_payout":float(np.log(pay)),
            "estimated_log_payout":float(np.log(max(z["g"][y],1e-14))),
            "winner_X":z["X"][y],
            "race_X":z["race_features"],"count":len(z["selected"])}

def examples(rows, stage, sl):
    return [(r["stages"][stage][0][:,sl],np.log(r["stages"][stage][1]),
             r["stages"][stage][2]) for r in rows]

def pack(ex):
    X=np.concatenate([np.column_stack((e[0],e[1])) for e in ex])
    X=np.where(np.isfinite(X),X,np.nan).astype(np.float32)
    offset=np.concatenate([e[1] for e in ex])
    lens=np.array([len(e[1]) for e in ex])
    start=np.r_[0,np.cumsum(lens)[:-1]]
    ys=start+np.asarray([e[2] for e in ex])
    label=np.zeros(len(X),dtype=np.float32)
    label[ys]=1
    return X,offset,lens,start,ys,label

def group_softmax(z,lens,start):
    mx=np.maximum.reduceat(z,start)
    e=np.exp(z-np.repeat(mx,lens))
    return e/np.repeat(np.add.reduceat(e,start),lens)

def tree_fit(ex):
    X,offset,lens,start,ys,label=pack(ex)
    dm=xgb.DMatrix(X,label=label,base_margin=offset)
    def objective(pred,dmat):
        p=group_softmax(np.asarray(pred,dtype=float),lens,start)
        grad=p-label
        return grad,np.maximum(2*p*(1-p),1e-6)
    model=xgb.train({"max_depth":2,"eta":.035,"min_child_weight":3,
                     "lambda":12,"subsample":1,"colsample_bytree":1,
                     "nthread":2,"seed":SEED,"disable_default_eval_metric":1},
                    dm,num_boost_round=120,obj=objective)
    return model

def tree_predict(ex,model):
    X,offset,lens,start,ys,label=pack(ex)
    margin=model.predict(xgb.DMatrix(X,base_margin=offset),output_margin=True)
    p=group_softmax(margin,lens,start)
    return [a for a in np.split(p,np.cumsum(lens)[:-1])]

def measure(ex, probs):
    base=np.asarray([-e[1][e[2]] for e in ex])
    loss=np.array([-np.log(max(p[e[2]],1e-14)) for e,p in zip(ex,probs,strict=True)])
    old=np.asarray([rank(np.exp(e[1]))[e[2]] for e in ex])
    new=np.asarray([rank(p)[e[2]] for e,p in zip(ex,probs,strict=True)])
    return {"nll":float(loss.mean()),"base_nll":float(base.mean()),
            "gain":float((base-loss).mean()),"top1":int((new==1).sum()),
            "old_top1":int((old==1).sum()),"recovered":int(((old>1)&(new==1)).sum()),
            "lost":int(((old==1)&(new>1)).sum()),"paired_gain":(base-loss).tolist()}

def bootstrap(rows,gains):
    by={}
    for r,g in zip(rows,gains,strict=True):
        by.setdefault(r["date"],[]).append(g)
    s=np.asarray([sum(v) for v in by.values()])
    n=np.asarray([len(v) for v in by.values()])
    idx=np.random.default_rng(SEED).integers(0,len(s),size=(3000,len(s)))
    return np.quantile(s[idx].sum(1)/n[idx].sum(1),[.025,.975]).tolist()

def chronology(rows):
    days=sorted({r["date"] for r in rows})
    chunks=[set(a) for a in np.array_split(days,4)]
    parts=[[r for r in rows if r["date"] in c] for c in chunks]
    assert all(parts)
    for i in range(1,len(parts)):
        train=sum(parts[:i],[])
        test=parts[i]
        assert max(r["date"] for r in train)<min(r["date"] for r in test)
        assert not {r["rid"] for r in train}&{r["rid"] for r in test}
        yield train,test

def finish_diagnosis(train,test):
    output={}
    for stage,name in enumerate(STAGES):
        output[name]={}
        for block,sl in BLOCKS.items():
            if block=="none":continue
            a,b=examples(train,stage,sl),examples(test,stage,sl)
            lin,info=fit_choice(a)
            pp=[predict_choice(lin,e[0],e[1]) for e in b]
            for kind,pr in (("linear",pp),("nonlinear",tree_predict(b,tree_fit(a)))):
                stats=measure(b,pr)
                stats["ci95"]=bootstrap(test,stats["paired_gain"])
                output[name][block+"_"+kind]=stats
    return output

def race_diagnosis(train,test):
    result={}
    a,b=[np.stack([r["race_X"] for r in q]) for q in (train,test)]
    for key in ("hit","coverage","selection_exclusion"):
        y,z=[np.asarray([r[key] for r in q]) for q in (train,test)]
        prior=(y.sum()+.5)/(len(y)+1)
        pred=np.full(len(z),prior)
        if len(np.unique(y))==2:
            m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=5,
                 min_samples_leaf=12,learning_rate=.04,l2_regularization=20,
                 random_state=SEED,early_stopping=False).fit(a,y)
            pred=m.predict_proba(b)[:,1]
        result[key]={"train_events":int(y.sum()),"test_events":int(z.sum()),
            "prior":float(prior),"baseline_nll":float(log_loss(z,np.full(len(z),prior),labels=[0,1])),
            "learned_nll":float(log_loss(z,pred,labels=[0,1])),
            "baseline_brier":float(brier_score_loss(z,np.full(len(z),prior))),
            "learned_brier":float(brier_score_loss(z,pred))}
    return result

def payout_diagnosis(train,test):
    a,b=[np.stack([np.r_[r["winner_X"],r["estimated_log_payout"]] for r in q]) for q in (train,test)]
    y,z=[np.array([r["log_payout"]-r["estimated_log_payout"] for r in q]) for q in (train,test)]
    imp=SimpleImputer(strategy="median",keep_empty_features=True)
    sc=StandardScaler()
    xa=sc.fit_transform(imp.fit_transform(a)); xb=sc.transform(imp.transform(b))
    pred=Ridge(alpha=100).fit(xa,y).predict(xb)
    tree=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=5,
                min_samples_leaf=12,learning_rate=.04,l2_regularization=20,
                random_state=SEED,early_stopping=False).fit(a,y).predict(b)
    return {"baseline_mae_log":float(np.mean(abs(z))),
            "linear_mae_log":float(np.mean(abs(z-pred))),
            "nonlinear_mae_log":float(np.mean(abs(z-tree))),
            "baseline_bias_log":float(z.mean()),
            "scope":"conditional on realized winning ticket; not a deployment forecast"}

def run():
    OUT.mkdir(exist_ok=True)
    v20=load_module(ROOT/"finals_pruning_v20/train.py","pruning_v20")
    paths={"v18_196":Path("v18/model.joblib"),"v20":Path("v21/composition_model.joblib")}
    expected={"v18_196":"739cbfe3a005445bf85646d23411236a77e92804111e2e355a98afa8ffb956f5",
              "v20":"f91b9137a355368197bc9992ebe427b3dd1ee3c9f8078e95fec69eebd9547920"}
    assert {k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}==expected
    _,_,_,source,_,_=joblib.load("ablation_prepared/folds.joblib")
    assert len(source)==324
    trace=json.loads(Path("frozen_exact/frozen_exact_races.json").read_text())
    report={}
    for version,path in paths.items():
        model=joblib.load(path)
        exact={str(r["rid"]):r for r in trace if r["version"]==version}
        assert len(exact)==len(source)
        rows=[]
        for row in source:
            p,g,d=frozen_scores(v20,row,model,version)
            z=prepare(row,p,g,d)
            r=targets(row,z)
            ref=exact[r["rid"]]
            assert r["hit"]==int(ref["hit"]) and r["count"]==ref["count"]
            for stage,name in enumerate(STAGES):
                _,q,y=r["stages"][stage]
                assert np.isclose(q[y],ref["finish"][name]["probability"])
            rows.append(r)
        assert len({r["rid"] for r in rows})==324
        print("EXACT_REPRODUCTION",version,len(rows),flush=True)
        baseline={}
        for stage,name in enumerate(STAGES):
            ex=examples(rows,stage,slice(0,0))
            baseline[name]=measure(ex,[np.exp(e[1]) for e in ex])
            baseline[name].pop("paired_gain")
        result=[]
        for i,(train,test) in enumerate(chronology(rows),1):
            entry={"window":i,"train":len(train),"test":len(test),
                   "train_end":max(r["date"] for r in train),
                   "test_start":min(r["date"] for r in test),
                   "test_end":max(r["date"] for r in test),
                   "finish":finish_diagnosis(train,test),
                   "payout":payout_diagnosis(train,test),
                   "race_errors":race_diagnosis(train,test)}
            result.append(entry)
            compact={k:{s:round(v["gain"],6) for s,v in m.items()} for k,m in entry["finish"].items()}
            print("FORWARD_DIAGNOSIS",version,i,len(train),len(test),json.dumps(compact),flush=True)
        combined={}
        for name in STAGES:
            combined[name]={}
            for key in result[0]["finish"][name]:
                vals=[r["finish"][name][key] for r in result]
                combined[name][key]={"gains":[v["gain"] for v in vals],
                    "all_windows_positive":all(v["gain"]>0 for v in vals),
                    "all_windows_ci_positive":all(v["ci95"][0]>0 for v in vals),
                    "recovered":sum(v["recovered"] for v in vals),
                    "lost":sum(v["lost"] for v in vals)}
        report[version]={"baseline":baseline,"windows":result,"combined":combined}
        print("CAPABILITY_SUMMARY",version,json.dumps({"baseline":baseline,"combined":combined,
            "payout":[r["payout"] for r in result],"race_errors":[r["race_errors"] for r in result]}),flush=True)
    (OUT/"summary.json").write_text(json.dumps({"versions":report,
        "historical_holdout_reused":True,"diagnostic_only":True,
        "no_ticket_changes":True,"input_hashes":expected,
        "limitations":["Same previously used 324 races; not independent validation.",
        "Conditional later finishes use realized prefixes for diagnosis only.",
        "Associations are not causal explanations. No tuning on test windows.",
        "Only existing data columns; missing real-world factors cannot be inferred as facts."]},
        indent=2,allow_nan=False))
    print("CAPABILITY_DIAGNOSIS_COMPLETE",flush=True)

def selftest():
    ex=[(np.array([[0.],[2.],[0.]]),np.log([.5,.3,.2]),1) for _ in range(100)]
    p=tree_predict(ex,tree_fit(ex))
    assert all(np.isclose(q.sum(),1) for q in p)
    assert measure(ex,p)["gain"]>0
    print("DIAGNOSTIC SELFTEST PASSED",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    selftest() if args.self_test else run()
