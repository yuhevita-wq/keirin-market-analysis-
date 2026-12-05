"""V23: supervised learning from actual finals outcomes, using all available
forward-scored V18 input folds. No production changes, ticket rules or stake tuning.
Model candidates are chosen only on earlier forward validation windows.
The previously reused final holdout is explicitly NOT an independent test.
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
import numpy as np
import joblib
import xgboost as xgb
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from collections import defaultdict

OUT=Path("foundation_output")
SEED=2301
BLOCKS={
    "raw":list(range(55)),
    "upstream":list(range(113)),
    "derived":list(range(113,265)),
    "all":list(range(265)),
}
CONFIGS=list(itertools.product((2,4),(8.,32.),(.03,.07)))
ROUNDS=(80,200,400)
EPS=1e-14

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2))

def norm(p):
    p=np.maximum(np.asarray(p,dtype=float),EPS)
    return p/p.sum()

def grouped(z,lengths,starts):
    mx=np.maximum.reduceat(z,starts)
    exp=np.exp(z-np.repeat(mx,lengths))
    return exp/np.repeat(np.add.reduceat(exp,starts),lengths)

def softmax(z):
    return np.exp(z-logsumexp(z))

def rank(p,y):
    return int(np.flatnonzero(np.argsort(-p,kind="stable")==y)[0])+1

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def load():
    path=Path("ablation_prepared/folds.joblib")
    a,b,c,h,manifest,meta=joblib.load(path)
    assert [len(x) for x in (a,b,c,h)]==[106,125,325,324]
    allrows=a+b+c+h
    assert len({str(r["rid"]) for r in allrows})==len(allrows)
    for r in allrows:
        assert r["X"].shape==(r["n"],265)
        assert len(r["cs"])==len(set(map(tuple,r["cs"])))==r["n"]
        assert 0<=r["winner"]<r["n"] and np.isfinite(r["payout"]) and r["payout"]>0
        for key in ("p","p5","frozen_p"):
            assert len(r[key])==r["n"] and np.all(np.isfinite(r[key])) and np.min(r[key])>=0
            assert np.isclose(np.sum(r[key]),1.)
    ds=sorted({r["date"] for r in c})
    cut=set(ds[:len(ds)//2])
    folds=[a,b,[r for r in c if r["date"] in cut],[r for r in c if r["date"] not in cut],h]
    for old,new in zip(folds,folds[1:]):
        assert max(r["date"] for r in old)<min(r["date"] for r in new)
    print("SOURCE",json.dumps({"folds":[span(r) for r in folds],"hash":sha(path)}),flush=True)
    return folds,sha(path)

def span(rows):
    return {"races":len(rows),"start":str(min(r["date"] for r in rows)),
            "end":str(max(r["date"] for r in rows))}

def prepare(r,cols):
    X=np.asarray(r["X"][:,cols],np.float32)
    X=np.where(np.isfinite(X),X,np.nan)
    p=norm(r["p"])
    # Existing upstream forecasts are available for each race without its result.
    p5=norm(r["p5"]); pf=norm(r["frozen_p"])
    X=np.column_stack((X,np.log(p),np.log(p5),np.log(pf))).astype(np.float32)
    tickets=tuple(map(tuple,r["cs"]))
    groups=[np.asarray(ix,dtype=int) for ix in r["groups"]]
    assert np.array_equal(np.sort(np.concatenate(groups)),np.arange(len(p)))
    assert all(len({tickets[i][:2] for i in ix})==1 for ix in groups)
    mass=np.asarray([p[ix].sum() for ix in groups])
    context=[]
    for ix in groups:
        xx=X[ix];w=norm(p[ix])[:,None];ok=np.isfinite(xx)
        den=np.sum(w*ok,axis=0)
        mean=np.divide(np.sum(w*np.where(ok,xx,0),axis=0),den,
                       out=np.full(xx.shape[1],np.nan),where=den>0)
        mx=np.max(np.where(ok,xx,-np.inf),axis=0)
        context.append(np.r_[mean,np.where(np.isfinite(mx),mx,np.nan)])
    return {"X":X,"p":p,"p5":p5,"pf":pf,"groups":groups,"GX":np.asarray(context,np.float32),
            "gp":norm(mass),"tickets":tickets,"rid":str(r["rid"]),"date":str(r["date"])}

def examples(f,y,mode,training):
    if mode=="joint":
        return [(f["X"],np.log(f["p"]),y)]
    if mode=="prefix":
        g=next((i for i,ix in enumerate(f["groups"]) if y in ix),0) if y is not None else 0
        return [(f["GX"],np.log(f["gp"]),g)]
    if mode=="third":
        out=[]
        for ix in f["groups"]:
            if training and y not in ix:continue
            k=int(np.flatnonzero(ix==y)[0]) if y is not None and y in ix else 0
            out.append((f["X"][ix],np.log(norm(f["p"][ix])),k))
        return out
    raise ValueError(mode)

def pack(ex):
    lengths=np.asarray([len(z[1]) for z in ex],dtype=int)
    starts=np.r_[0,np.cumsum(lengths)[:-1]]
    X=np.concatenate([z[0] for z in ex])
    margin=np.concatenate([z[1] for z in ex])
    y=starts+np.asarray([z[2] for z in ex])
    label=np.zeros(len(X),dtype=np.float32);label[y]=1.
    dm=xgb.DMatrix(X,label=label,base_margin=margin)
    return dm,lengths,starts,label

def train(ex,config):
    dm,lens,starts,y=pack(ex)
    depth,reg,eta=config
    def obj(pred,dmat):
        p=grouped(np.asarray(pred,dtype=float),lens,starts)
        return p-y,np.maximum(2*p*(1-p),1e-7)
    model=xgb.train({"max_depth":depth,"lambda":reg,"eta":eta,
        "min_child_weight":5,"max_bin":128,"tree_method":"hist","nthread":2,
        "seed":SEED,"disable_default_eval_metric":1},dm,num_boost_round=max(ROUNDS),obj=obj)
    return model,{"groups":len(ex),"candidate_rows":int(len(y))}

def infer_groups(model,ex,rounds):
    dm,lens,starts,_=pack(ex)
    z=model.predict(dm,output_margin=True,iteration_range=(0,rounds))
    p=grouped(z.astype(float),lens,starts)
    return np.split(p,np.cumsum(lens)[:-1])

def training_examples(rows,mode):
    return [e for f,y,_ in rows for e in examples(f,y,mode,True)]

def predict(rows,models,architecture,rounds):
    if architecture=="joint":
        ex=[examples(f,None,"joint",False)[0] for f,_,_ in rows]
        return infer_groups(models[0],ex,rounds)
    a=[examples(f,None,"prefix",False)[0] for f,_,_ in rows]
    b=[e for f,_,_ in rows for e in examples(f,None,"third",False)]
    p1=infer_groups(models[0],a,rounds)
    p2=iter(infer_groups(models[1],b,rounds))
    out=[]
    for (f,_,_),p in zip(rows,p1,strict=True):
        q=np.zeros(len(f["p"]))
        for ix,m in zip(f["groups"],p,strict=True):
            q[ix]=m*next(p2)
        assert np.isclose(q.sum(),1)
        out.append(q)
    return out

def fit_models(rows,arch,config):
    modes=("joint",) if arch=="joint" else ("prefix","third")
    models=[];details=[]
    for mode in modes:
        m,d=train(training_examples(rows,mode),config)
        models.append(m);details.append({"stage":mode,**d})
    return models,details

def per_race(f,y,p):
    p=norm(p);t=f["tickets"];actual=t[y]
    cond=[]
    for depth in range(3):
        masses=defaultdict(float)
        for ticket,q in zip(t,p,strict=True):
            if ticket[:depth]==actual[:depth]:
                masses[ticket[depth]]+=float(q)
        keys=sorted(masses)
        q=norm([masses[k] for k in keys]);yi=keys.index(actual[depth])
        cond.append({"loss":float(-np.log(q[yi])),"top1":int(rank(q,yi)==1)})
    return {"rid":f["rid"],"date":f["date"],"nll":float(-np.log(p[y])),
        "rank":rank(p,y),"brier":float(np.dot(p,p)-2*p[y]+1),
        "conditional":cond}

def summarize(rr):
    n=len(rr)
    return {"races":n,"nll":float(np.mean([r["nll"] for r in rr])),
        "brier":float(np.mean([r["brier"] for r in rr])),
        "mean_rank":float(np.mean([r["rank"] for r in rr])),
        "mrr":float(np.mean([1/r["rank"] for r in rr])),
        "coverage":{str(k):float(np.mean([r["rank"]<=k for r in rr])) for k in (1,2,5,10,20)},
        "conditional":[{"nll":float(np.mean([r["conditional"][i]["loss"] for r in rr])),
                        "top1":float(np.mean([r["conditional"][i]["top1"] for r in rr]))}
                       for i in range(3)]}

def paired(rr,base):
    assert [r["rid"] for r in rr]==[r["rid"] for r in base]
    days=defaultdict(list)
    for r,b in zip(rr,base,strict=True):days[r["date"]].append(b["nll"]-r["nll"])
    s=np.asarray([sum(x) for x in days.values()]);n=np.asarray([len(x) for x in days.values()])
    idx=np.random.default_rng(SEED).integers(0,len(s),size=(4000,len(s)))
    return {"gain":float(s.sum()/n.sum()),"ci95":np.quantile(s[idx].sum(1)/n[idx].sum(1),[.025,.975]).tolist()}

def evaluate(rows,p):
    rr=[per_race(f,y,q) for (f,y,_),q in zip(rows,p,strict=True)]
    return summarize(rr),rr

def make_rows(rows,cols):
    # Labels are kept outside prepare(), which is called with no outcome fields.
    return [(prepare({k:v for k,v in r.items() if k not in ("winner","payout")},cols),
             int(r["winner"]),float(r["payout"])) for r in rows]

def probability(block,arch):
    folds,digest=load()
    data=[make_rows(r,BLOCKS[block]) for r in folds[:4]]
    records={}
    for i in range(1,4):
        train_rows=sum(data[:i],[]);test=data[i]
        base,base_rows=evaluate(test,[f["p"] for f,_,_ in test])
        for config in CONFIGS:
            start=time.monotonic()
            models,details=fit_models(train_rows,arch,config)
            for rounds in ROUNDS:
                m,rr=evaluate(test,predict(test,models,arch,rounds))
                key=":".join(map(str,(*config,rounds)))
                entry=records.setdefault(key,{"config":list(config),"rounds":rounds,"validation":[]})
                entry["validation"].append({"window":i,"train_races":len(train_rows),
                    "test_races":len(test),"metrics":m,"baseline":base,"gain":paired(rr,base_rows),
                    "fits":details})
            print("FIT",block,arch,i,config,details,round(time.monotonic()-start,2),flush=True)
    assert all(len(r["validation"])==3 for r in records.values())
    # Predeclared proper-scoring selection, based on development alone.
    def score(r):
        v=r["validation"]
        return sum(x["metrics"]["nll"]*x["test_races"] for x in v)/sum(x["test_races"] for x in v)
    for r in records.values():
        r["validation_nll"]=score(r)
        r["all_windows_gain"]=all(x["gain"]["gain"]>0 for x in r["validation"])
    best=min(records.values(),key=score)
    write(OUT/"development.json",{"block":block,"architecture":arch,"all":records,"chosen":best,
          "input_sha256":digest})
    print("FROZEN_DEVELOPMENT",block,arch,json.dumps(best),flush=True)
    hold=make_rows(folds[4],BLOCKS[block])
    models,details=fit_models(sum(data,[]),arch,tuple(best["config"]))
    p=predict(hold,models,arch,best["rounds"])
    m,rr=evaluate(hold,p)
    comparisons={}
    for key in ("p","p5","pf"):
        bm,br=evaluate(hold,[f[key] for f,_,_ in hold])
        comparisons[key]={"metrics":bm,"paired":paired(rr,br)}
    write(OUT/"holdout.json",{"block":block,"architecture":arch,"chosen":best,
          "metrics":m,"upstream_comparisons":comparisons,"fits":details,"rows":rr,
          "predictions":[{"rid":f["rid"],"tickets":[list(t) for t in f["tickets"]],
                          "probability":q.tolist()} for (f,_,_),q in zip(hold,p,strict=True)],
          "historical_holdout_reused":True})
    print("HOLDOUT",block,arch,json.dumps({"metrics":m,"comparisons":comparisons}),flush=True)

def payout():
    folds,digest=load()
    variants=list(itertools.product(BLOCKS,("ridge","poisson","log_tree"),(8.,32.,128.)))
    def pack_rows(rows,block):
        X=[];y=[];b=[]
        for r in rows:
            i=r["winner"];p=norm(r["p"])
            z=np.r_[r["X"][i,BLOCKS[block]],np.log(max(r["gbase"][i],EPS)),
                    np.log(max(r["direct"][i],EPS)),np.log(p[i])]
            X.append(z);y.append(r["payout"]);b.append(max(r["gbase"][i],EPS))
        return np.asarray(X),np.asarray(y),np.asarray(b)
    def fit_eval(train_rows,test,block,kind,reg):
        a,y,b=pack_rows(train_rows,block);x,z,base=pack_rows(test,block)
        a=np.where(np.isfinite(a),a,np.nan);x=np.where(np.isfinite(x),x,np.nan)
        if kind=="ridge":
            imp=SimpleImputer(strategy="median",keep_empty_features=True)
            sc=StandardScaler()
            aa=sc.fit_transform(imp.fit_transform(a));xx=sc.transform(imp.transform(x))
            m=Ridge(alpha=reg).fit(aa,np.log(y/b))
            q=base*np.exp(np.clip(m.predict(xx),-8,8))
        elif kind=="poisson":
            m=HistGradientBoostingRegressor(loss="poisson",max_iter=300,max_leaf_nodes=7,
                min_samples_leaf=15,l2_regularization=reg,learning_rate=.04,early_stopping=False,
                random_state=SEED).fit(a,y)
            q=m.predict(x)
        else:
            m=HistGradientBoostingRegressor(loss="squared_error",max_iter=300,max_leaf_nodes=7,
                min_samples_leaf=15,l2_regularization=reg,learning_rate=.04,early_stopping=False,
                random_state=SEED).fit(a,np.log(y/b))
            q=base*np.exp(np.clip(m.predict(x),-8,8))
        def metric(v):
            v=np.maximum(v,EPS)
            return {"log_mae":float(np.mean(np.abs(np.log(v/z)))),
                "poisson_deviance":float(np.mean(2*(z*np.log(z/v)-z+v))),
                "mae_yen":float(100*np.mean(np.abs(v-z))),
                "predicted_mean_yen":float(100*np.mean(v)),"actual_mean_yen":float(100*np.mean(z))}
        return {"metrics":metric(q),"baseline":metric(base),"test_races":len(z)}
    rec=[]
    for block,kind,reg in variants:
        v=[fit_eval(sum(folds[:i],[]),folds[i],block,kind,reg) for i in range(1,4)]
        score=sum(x["metrics"]["poisson_deviance"]*x["test_races"] for x in v)/sum(x["test_races"] for x in v)
        rec.append({"block":block,"model":kind,"regularization":reg,"validation":v,"score":score})
        print("PAYOUT_FIT",block,kind,reg,score,flush=True)
    best=min(rec,key=lambda x:x["score"])
    write(OUT/"payout_development.json",{"all":rec,"chosen":best,"hash":digest})
    h=fit_eval(sum(folds[:4],[]),folds[4],best["block"],best["model"],best["regularization"])
    write(OUT/"payout_holdout.json",{"chosen":best,"holdout":h,
          "scope":"actual winning ticket conditional payout only; not observed pre-race odds"})
    print("PAYOUT_HOLDOUT",json.dumps(h),flush=True)

def selftest():
    ex=[(np.array([[0.],[3.],[0.]],np.float32),np.log([.5,.3,.2]),1) for _ in range(100)]
    m,_=train(ex,(2,8.,.07))
    p=infer_groups(m,ex,400)
    assert all(np.isclose(q.sum(),1) for q in p) and p[0][1]>.3
    print("GROUPED PROBABILITY TEST PASSED",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--block",choices=BLOCKS)
    p.add_argument("--architecture",choices=("joint","factorized"))
    p.add_argument("--payout",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:selftest()
    elif a.payout:payout()
    else:probability(a.block,a.architecture)
