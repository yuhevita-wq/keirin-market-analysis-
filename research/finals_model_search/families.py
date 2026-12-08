"""Fit diverse ticket policies and score one strictly later month."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from scipy.special import expit, logit, softmax
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent.parent
for directory in ("finals_monthly_adaptive","finals_meeting_history_scale"):
    sys.path.insert(0,str(ROOT/directory))
from monthly_rankers import make_features
from features import Race, centered, key

SEED=1827
THREADS=2


def inputs(race):
    views=make_features(race,race.data["history"])
    extras=views["meet"][:,views["base"].shape[1]:]
    return np.column_stack((centered(race.view("riders")),centered(race.view("lines")),extras)).astype(np.float32)


def light(cls,**kwargs):
    return cls(n_estimators=55,learning_rate=.07,num_leaves=15,max_depth=5,min_child_samples=24,
               reg_lambda=4,verbosity=-1,n_jobs=THREADS,random_state=SEED,**kwargs)


def raw_model(model,data):
    if hasattr(model,"booster_"):
        return model.booster_.predict(data,raw_score=True,num_threads=THREADS)
    return model.predict(data,prediction_type="RawFormulaVal")


def positional_fit(data,sizes,pays):
    blocks=[[],[],[]]
    labels=[[],[],[]]
    for x,n,pay in zip(data,sizes,pays,strict=True):
        cube=x.reshape(n,n-1,n-2,-1)
        placed=pay.reshape(n,n-1,n-2)>0
        pair=np.sum(cube,axis=2)/(n-2)
        first=np.sum(pair,axis=1)/(n-1)
        a=placed.any(axis=2)
        heads=a.any(axis=1)
        blocks[0].append(first); labels[0].append(heads)
        blocks[1].append(pair[heads].reshape(-1,x.shape[1])); labels[1].append(a[heads].ravel())
        blocks[2].append(cube[a].reshape(-1,x.shape[1])); labels[2].append(placed[a].ravel())
    models=[]
    for x,y in zip(blocks,labels,strict=True):
        m=light(LGBMClassifier)
        m.fit(np.concatenate(x),np.concatenate(y))
        models.append(m)
    return models


def positional_predict(models,x,n):
    cube=x.reshape(n,n-1,n-2,-1)
    pair=np.sum(cube,axis=2)/(n-2)
    first=np.sum(pair,axis=1)/(n-1)
    p=softmax(raw_model(models[0],first))
    q=softmax(raw_model(models[1],pair.reshape(-1,x.shape[1])).reshape(n,n-1),axis=1)
    r=softmax(raw_model(models[2],x).reshape(n,n-1,n-2),axis=2)
    return (p[:,None,None]*q[:,:,None]*r).ravel()


def fit_all(xs,races):
    pay=[r.pay for r in races]
    group=np.array([len(x) for x in xs])
    x=np.concatenate(xs)
    y=np.concatenate([r.pay>0 for r in races]).astype(int)
    p=np.concatenate(pay)
    assert np.all(p>=0)
    distribution=np.repeat(210/group,group)
    full={}
    for name,typ in [("lgbm_class",LGBMClassifier),("lgbm_rank",LGBMRanker),("direct_yen",LGBMRegressor)]:
        m=light(typ,**({"objective":"tweedie","tweedie_variance_power":1.4} if name=="direct_yen" else {}))
        extra={"group":group} if name=="lgbm_rank" else {"sample_weight":distribution}
        m.fit(x,p/100 if name=="direct_yen" else y,**extra)
        full[name]=m
    winners=y.astype(bool)
    prize=light(LGBMRegressor,objective="regression_l1")
    prize.fit(x[winners],np.log(p[winners]))
    positions=positional_fit(xs,[r.n for r in races],pay)
    rng=np.random.default_rng(SEED)
    take=[]
    cur=0
    for g in group:
        box=np.arange(cur,cur+g)
        negative=box[y[box]==0]
        take.extend(np.r_[box[y[box]>0],rng.choice(negative,size=min(26,len(negative)),replace=False)])
        cur+=g
    xsmall,ysmall=x[take],y[take]
    clean=np.nan_to_num(xsmall,nan=0,posinf=0,neginf=0)
    scaler=StandardScaler().fit(clean)
    scaled=scaler.transform(clean)
    other={
        "extra_trees":ExtraTreesClassifier(n_estimators=48,max_depth=10,min_samples_leaf=15,
                                            n_jobs=THREADS,random_state=SEED,class_weight="balanced"),
        "neural_mlp":MLPClassifier(hidden_layer_sizes=(32,16),max_iter=23,random_state=SEED,
                                    early_stopping=True,validation_fraction=.12,n_iter_no_change=4),
        "regularized_logit":LogisticRegression(C=.08,max_iter=220,class_weight="balanced"),
    }
    for name,model in other.items():
        model.fit(clean if name=="extra_trees" else scaled,ysmall)
    c=CatBoostClassifier(iterations=65,depth=5,learning_rate=.12,l2_leaf_reg=8,
                         thread_count=THREADS,verbose=False,allow_writing_files=False,random_seed=SEED)
    c.fit(xsmall,ysmall)
    return full, prize, positions, scaler, other, c


def score(models,race,x):
    full,prize,positions,scaler,other,cat=models
    base={n:softmax(raw_model(m,x)) for n,m in full.items()}
    base["conditional_finish"]=positional_predict(positions,x,race.n)
    base["catboost"]=softmax(raw_model(cat,x))
    clean=np.nan_to_num(x,nan=0,posinf=0,neginf=0)
    norm=scaler.transform(clean)
    for name,m in other.items():
        prob=m.predict_proba(clean if name=="extra_trees" else norm)[:,1]
        base[name]=softmax(logit(np.clip(prob,1e-7,1-1e-7)))
    conditional_yen=raw_model(prize,x)
    for name in ("lgbm_class","conditional_finish","catboost"):
        for power in (.35,.7,1.):
            base[f"{name}_value_{power:g}"]=softmax(np.log(np.maximum(base[name],1e-15))+power*conditional_yen)
    for label,members in {
        "ensemble_finish":("lgbm_class","conditional_finish","catboost","regularized_logit"),
        "ensemble_value":("lgbm_class_value_0.7","conditional_finish_value_0.7","catboost_value_0.7","direct_yen"),
        "ensemble_diverse":("lgbm_rank","conditional_finish","extra_trees","neural_mlp","catboost"),
    }.items():
        base[label]=sum(base[n] for n in members)/len(members)
    return base


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--source",required=True,type=Path)
    cli.add_argument("--month",required=True)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    with gzip.open(args.source,"rt",encoding="utf-8") as f:
        archive=list(map(json.loads,f))
    month=args.month
    test=[r for r in archive if r["date"].startswith(month)]
    meetings={r["id"][:10] for r in test}
    train=[r for r in archive if r["date"]<month and r["id"][:10] not in meetings]
    if args.smoke:
        train,test=train[-85:],test[:8]
    assert train and test
    training=[Race(r) for r in train]
    models=fit_all([inputs(r) for r in training],training)
    args.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(args.out/f"{month}.jsonl.gz","wt",encoding="utf-8") as f:
        f.write(json.dumps({"month":month,"train":len(train),"test":len(test),"train_last":max(r["date"] for r in train)})+"\n")
        for r in map(Race,test):
            scores=score(models,r,inputs(r))
            choices={n:[key(r.tickets[i]) for i in np.argsort(-v,kind="stable")[:20]] for n,v in scores.items()}
            shape=max(p[2] for p in r.data["roles"].values())
            f.write(json.dumps({"id":r.data["id"],"date":r.data["date"],"grade":r.data["grade"],
                                "field":r.n,"max_line":shape,"payouts":r.data["payouts"],"choices":choices},
                               separators=(",",":"))+"\n")
    print("MONTH",month,"TRAIN",len(train),"TEST",len(test),"POLICIES",len(scores),flush=True)


if __name__=="__main__":
    main()
