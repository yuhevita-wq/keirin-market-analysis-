"""V26: learn conditional shrinkage of V20's linear-supported direct return.
Only original V20 selected tickets can be retained. No cap, fixed count or
new ticket generation. The factor side and original V20 outputs are immutable.
All decisions are frozen on earlier forward windows before the historical
evaluation is accessed. If no candidate qualifies, keep V20 unchanged.
"""
import argparse
import itertools
import json
import time
from pathlib import Path
from collections import defaultdict,Counter
import joblib
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

OUT=Path("adaptive_output")
COST=.95
EPS=1e-9
SEED=2601
# The V25 audit stores the V20 direct components in this exact order:
# three regularized offset regressions, then two tree estimators.
DIRECT_KEYS=("direct:q99:0.03","direct:q99:0.15","direct:q99:0.75","tree:q99:7","tree:q99:15")
PAYOUT_KEYS=("q99:0.03","q99:0.15","q99:0.75","tree:q99:7","tree:q99:15")
DESIGNS={
 "constant":(),
 "ticket":("ticket",),
 "ticket_count":("ticket","count"),
 "ticket_scores":("ticket","score","components"),
 "ticket_race":("ticket","race"),
 "all":("ticket","count","score","components","race"),
 "without_count":("ticket","score","components","race"),
 "without_components":("ticket","count","score","race")
}
REGS=(.03,.3,3.,30.)
TREE_REGS=(10.,40.)
ROUNDS=(60,180,360)
BANDS=((2,4),(5,7),(8,10),(11,15),(16,20),(21,999))

def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))

def log(x):return np.log(np.maximum(x,EPS))
def ranks(x):
    a=np.empty(len(x));a[np.argsort(-x,kind="stable")]=np.arange(len(x))/max(len(x)-1,1)
    return a

def input_features(a,ctx):
    # Explicit feature allowlist. No winner, hit or payout enters inference.
    p=np.array([c["p"] for c in a],float)
    g=np.array([c["g"] for c in a],float)
    d=np.array([c["d"] for c in a],float)
    dc=np.asarray([c["direct_components"] for c in a],float)
    pc=np.asarray([c["payout_components"] for c in a],float)
    assert dc.shape==pc.shape==(len(p),5)
    assert np.allclose(np.median(dc,axis=1),d) and np.allclose(np.median(pc,axis=1),g)
    lin=np.median(dc[:,:3],axis=1);tree=np.median(dc[:,3:],axis=1)
    factor=p*g;score=np.minimum(factor,d)
    assert np.allclose(score,[c["consensus"] for c in a])
    # Only downward correction attributable to linear support. If both
    # tree estimators support the original score, the ticket is unchanged.
    lower=np.minimum(score,tree)
    assert np.all(lower<=score+1e-10)
    gap=score-lower
    feat=np.column_stack([log(p),log(g),log(d),log(factor),log(score),log(lin),log(tree),
        log(lin)-log(tree),log(d)-log(tree),log(factor)-log(d),
        log(dc),log(pc),log(dc)-log(tree[:,None]),
        np.std(log(dc),axis=1),np.std(log(pc),axis=1),
        np.sum(dc>COST,axis=1),np.sum(dc[:,:3]>COST,axis=1),
        np.sum(dc[:,3:]>COST,axis=1),
        ranks(score),ranks(p),ranks(d),ranks(factor),gap,
        gap/np.maximum(score,EPS),score-COST,lower-COST])
    out={"ticket":feat}
    for k in ("count","score","components","race"):
        v=np.asarray(ctx[k],float)
        out[k]=np.repeat(v[None,:],len(p),axis=0)
    return {"base":score,"lower":lower,"p":p,"g":g,"d":d,
            "linear":lin,"tree":tree,"blocks":out}

def prepare(r):
    a=r["candidate_audit"];n=len(a)
    assert n==r["count"]>=2
    safe=[{k:c[k] for k in ("p","g","d","consensus","payout_components","direct_components")} for c in a]
    f=input_features(safe,r["features"])
    win=np.array([bool(c["hit"]) for c in a],bool)
    y=win.astype(float)*float(r["winning_payout"])
    assert win.sum()==int(r["hit"]) and np.isclose(y.sum(),r["gross"])
    assert np.isclose(f["base"].sum(),r["expected_gross"])
    return {**f,"rid":str(r["rid"]),"date":str(r["date"]),"group":str(r["group"]),
        "tickets":[list(c["ticket"]) for c in a],"y":y,"winning":win,
        "winning_payout":float(r["winning_payout"]),"n":n}

def load():
    files=list(Path("v25_source").rglob("extracted.joblib"))
    assert len(files)==4
    data={x["window"]:x for x in map(joblib.load,files)}
    assert set(data)=={1,2,3,4}
    fs=[[prepare(r) for r in data[i]["rows"]] for i in (1,2,3,4)]
    assert [len(f) for f in fs]==[125,167,158,324]
    assert [sum(r["n"] for r in f) for f in fs]==[941,852,1017,2085]
    assert [sum(int(r["winning"].sum()) for r in f) for f in fs]==[17,19,21,40]
    for a,b in zip(fs,fs[1:]):
        assert max(r["date"] for r in a)<min(r["date"] for r in b)
    assert len({r["rid"] for f in fs for r in f})==774
    print("SOURCE",json.dumps([{"races":len(f),"tickets":sum(r["n"] for r in f),
        "wide":sum(r["n"]>=21 for r in f),"adjustable":sum(int((r["base"]>r["lower"]+1e-9).sum()) for r in f),
        "start":min(r["date"] for r in f),"end":max(r["date"] for r in f)} for f in fs]),flush=True)
    return fs

def pack(rows,design,weight):
    lens=np.array([r["n"] for r in rows],int)
    if DESIGNS[design]:
        X=np.concatenate([np.column_stack([r["blocks"][b] for b in DESIGNS[design]]) for r in rows])
    else:X=np.empty((lens.sum(),0))
    X=np.where(np.isfinite(X),X,np.nan).astype(np.float32)
    b=np.concatenate([r["base"] for r in rows]);l=np.concatenate([r["lower"] for r in rows])
    y=np.concatenate([r["y"] for r in rows])
    w=np.ones(len(y)) if weight=="ticket" else np.repeat(1/lens,lens)
    w=w/w.sum()
    assert len(X)==len(b)==len(l)==len(y)
    return X,b,l,y,w,lens

def mix_fit(train,design,reg,weight,cap):
    X,b,l,y,w,_=pack(train,design,weight)
    if cap=="q99":
        ceiling=np.quantile([r["winning_payout"] for r in train if r["winning"].any()],.99)
        y=np.minimum(y,ceiling)
    if X.shape[1]:
        im=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True)
        sc=StandardScaler()
        X=np.clip(sc.fit_transform(im.fit_transform(X)),-8,8)
    else:im=sc=None
    X=np.column_stack([np.ones(len(X)),X]).astype(float)
    gap=b-l
    # Fit a bounded, conditional mixing coefficient via Poisson
    # quasi-likelihood of realized monetary returns (including true zeros).
    scale=max(float(np.dot(w,y)),.1)
    def objective(coef):
        alpha=expit(X@coef)
        mu=np.maximum(b-gap*alpha,EPS)
        loss=np.dot(w,mu-y*log(mu))/scale+.5*reg*np.dot(coef[1:],coef[1:])
        der=-(1-y/mu)*gap*alpha*(1-alpha)*(mu>EPS)*w/scale
        grad=X.T@der+np.r_[0.,reg*coef[1:]]
        return float(loss),grad
    start=np.zeros(X.shape[1]);start[0]=-2.
    opt=minimize(objective,start,jac=True,method="L-BFGS-B",
                 bounds=[(-12.,12.)]+[(None,None)]*(len(start)-1),
                 options={"maxiter":500,"ftol":1e-11,"gtol":1e-7})
    assert np.isfinite(opt.fun) and np.isfinite(opt.x).all()
    return {"coef":opt.x,"im":im,"sc":sc,"design":design,"weight":weight,
        "info":{"races":len(train),"candidate_rows":len(y),"positive_labels":int((y>0).sum()),
                "iterations":int(opt.nit),"converged":bool(opt.success),"objective":float(opt.fun)}}

def mix_predict(m,test):
    X,b,l,_,_,lens=pack(test,m["design"],m["weight"])
    if m["im"] is not None:X=np.clip(m["sc"].transform(m["im"].transform(X)),-8,8)
    X=np.column_stack([np.ones(len(X)),X])
    s=b-(b-l)*expit(X@m["coef"])
    return np.split(np.clip(s,l,b),np.cumsum(lens)[:-1])

def tree_fit(train,design,reg,weight,cap):
    X,b,l,y,w,_=pack(train,design,weight)
    assert X.shape[1]>0
    if cap=="q99":
        y=np.minimum(y,np.quantile([r["winning_payout"] for r in train if r["winning"].any()],.99))
    dm=xgb.DMatrix(X,label=y,base_margin=log(b),weight=w*len(w))
    m=xgb.train({"objective":"count:poisson","eta":.035,"max_depth":2,
        "lambda":reg,"min_child_weight":5,"max_bin":64,"nthread":2,
        "seed":SEED,"tree_method":"hist"},dm,num_boost_round=max(ROUNDS))
    return m,{"races":len(train),"candidate_rows":len(y),"positive_labels":int((y>0).sum()),"rounds":max(ROUNDS)}

def tree_predict(m,test,design,weight,rounds):
    X,b,l,_,_,lens=pack(test,design,weight)
    dm=xgb.DMatrix(X,base_margin=log(b))
    p=np.asarray(m.predict(dm,iteration_range=(0,rounds)),float)
    assert np.isfinite(p).all()
    return np.split(np.clip(p,l,b),np.cumsum(lens)[:-1])

def choose(row,score):
    # Keep the existing 95-yen net-cost threshold, and minimum two.
    # Only V20's original set is in scope. No cap or count target.
    assert len(score)==row["n"] and np.all(score<=row["base"]+1e-8)
    assert np.all(score>=row["lower"]-1e-8)
    ids=np.flatnonzero(score>COST)
    if len(ids)<2:ids=np.argsort(-score,kind="stable")[:2]
    return np.sort(ids)

def record(row,ids):
    ids=np.asarray(ids,int);n=len(ids)
    assert 2<=n<=row["n"] and len(set(ids.tolist()))==n
    hit=int(row["winning"][ids].any())
    gross=float(row["y"][ids].sum())
    removed=np.setdiff1d(np.arange(row["n"]),ids)
    before=float(row["y"].sum()-COST*row["n"])
    net=gross-COST*n
    removed_net=float(row["y"][removed].sum()-COST*len(removed))
    assert np.isclose(net-before,-removed_net)
    return {"rid":row["rid"],"date":row["date"],"group":row["group"],"old_count":row["n"],
        "count":n,"hit":hit,"old_hit":int(row["winning"].any()),"gross":gross*100,
        "old_gross":float(row["y"].sum())*100,"net":net*100,"old_net":before*100,
        "delta":(net-before)*100,"removed_net":removed_net*100,
        "removed":len(removed),"ids":ids.tolist()}

def evaluate(rows,scores):
    return [record(r,choose(r,s)) for r,s in zip(rows,scores,strict=True)]

def base_rows(rows):
    return [record(r,np.arange(r["n"])) for r in rows]

def metrics(rr,old=False):
    if not rr:return {"races":0}
    k="old_count" if old else "count"
    grosskey="old_gross" if old else "gross";hitkey="old_hit" if old else "hit";netkey="old_net" if old else "net"
    n=len(rr);stake=100*sum(r[k] for r in rr);pay=sum(r[grosskey] for r in rr)
    day=defaultdict(float)
    for r in rr:day[r["date"]]+=r[netkey]
    eq=np.r_[0.,np.cumsum([day[d] for d in sorted(day)])]
    net=sum(day.values())
    return {"races":n,"hits":sum(r[hitkey] for r in rr),"hit_rate":sum(r[hitkey] for r in rr)/n,
        "tickets":stake//100,"mean_count":stake/100/n,"max_count":max(r[k] for r in rr),
        "stake":stake,"payout":pay,"net":net,"roi":100*pay/stake+5,
        "roi_without_rebate":100*pay/stake,"drawdown":float(np.max(np.maximum.accumulate(eq)-eq)),
        "net_without_largest_payout":net-max(r[grosskey] for r in rr),
        "count_distribution":dict(Counter(str(r[k]) for r in rr))}

def paired(rr):
    if not rr:return {"races":0}
    day=defaultdict(float)
    for r in rr:day[r["date"]]+=r["delta"]
    d=np.asarray(list(day.values()))
    idx=np.random.default_rng(SEED).integers(0,len(d),size=(3000,len(d)))
    total=float(d.sum())
    return {"races":len(rr),"net_delta":total,"delta_without_best_day":total-max(0,float(d.max())),
        "ci95":np.quantile(d[idx].sum(1),[.025,.975]).tolist(),
        "removed":sum(r["removed"] for r in rr),
        "lost_hits":sum(r["old_hit"]-r["hit"] for r in rr),
        "changed_races":sum(r["removed"]>0 for r in rr),
        "removed_net":sum(r["removed_net"] for r in rr)}

def scoring(rows,scores):
    # Report calibration of the conditional mean as a diagnostic; selection
    # is by actual paired monetary performance on development windows.
    y=np.concatenate([r["y"] for r in rows]);p=np.maximum(np.concatenate(scores),EPS)
    b=np.maximum(np.concatenate([r["base"] for r in rows]),EPS)
    def dev(v):return float(np.mean(2*(np.where(y>0,y*log(np.maximum(y,EPS)/v),0)-y+v)))
    return {"deviance":dev(p),"baseline_deviance":dev(b)}

def report(rows,scores):
    rr=evaluate(rows,scores)
    return {"metrics":metrics(rr),"baseline":metrics(rr,True),"paired":paired(rr),
        "calibration":scoring(rows,scores),
        "wide":paired([r for r in rr if r["old_count"]>=21])}

def specs(kind):
    for design,weight,cap in itertools.product(DESIGNS,("ticket","race"),("raw","q99")):
        if kind=="tree" and design=="constant":continue
        for reg in (REGS if kind=="mix" else TREE_REGS):
            for rounds in ((0,) if kind=="mix" else ROUNDS):
                yield {"kind":kind,"design":design,"weight":weight,"cap":cap,"reg":reg,"rounds":rounds}

def train_predict(s,train,test):
    if s["kind"]=="mix":
        model=mix_fit(train,s["design"],s["reg"],s["weight"],s["cap"])
        return mix_predict(model,test),model["info"]
    model,info=tree_fit(train,s["design"],s["reg"],s["weight"],s["cap"])
    return tree_predict(model,test,s["design"],s["weight"],s["rounds"]),info

def search(kind):
    fs=load();records=[]
    # 125 -> 167; 292 -> 158. Neither uses July-October outcomes.
    for s in specs(kind):
        start=time.monotonic();windows=[]
        for i in (1,2):
            train=sum(fs[:i],[]);test=fs[i]
            scores,info=train_predict(s,train,test)
            windows.append({"window":i+1,"fit":info,**report(test,scores)})
        records.append({"spec":s,"windows":windows})
        if len(records)%16==0:
            print("DIAGNOSTIC_FITS",kind,len(records),"last_seconds",round(time.monotonic()-start,2),flush=True)
    dump(OUT/"development.json",{"kind":kind,"records":records})
    print("DEVELOPMENT_DONE",kind,len(records),flush=True)

def final():
    paths=list(Path("all_adaptive").rglob("development.json"));assert len(paths)==2
    allrec=[r for p in paths for r in json.loads(p.read_text())["records"]]
    assert len(allrec)==sum(len(list(specs(k))) for k in ("mix","tree"))
    for r in allrec:
        v=[w["paired"] for w in r["windows"]]
        r["supported"]=all(w["net_delta"]>0 and w["delta_without_best_day"]>=-1e-7 for w in v)
        r["worst_delta_per_race"]=min(w["net_delta"]/w["races"] for w in v)
        r["total_delta"]=sum(w["net_delta"] for w in v)
    supported=[r for r in allrec if r["supported"]]
    # No holdout-driven selection. Only supported improvement is eligible.
    best=max(supported or allrec,key=lambda r:(r["worst_delta_per_race"],r["total_delta"]))
    frozen={"candidates":len(allrec),"supported":len(supported),"selected":best,
            "selection":"positive paired profit in both development windows; best-day sensitivity",
            "keep_original_if_unsupported":not bool(supported)}
    dump(OUT/"frozen.json",frozen)
    dump(OUT/"all_development.json",allrec)
    print("FROZEN_ADAPTIVE",json.dumps(frozen),flush=True)
    fs=load();train=sum(fs[:3],[]);test=fs[3]
    scores,info=train_predict(best["spec"],train,test)
    rr=evaluate(test,scores);base=metrics(rr,True);new=metrics(rr)
    assert base["tickets"]==2085 and base["hits"]==40 and np.isclose(base["net"],171615)
    bands={}
    for a,b in BANDS:
        sub=[r for r in rr if a<=r["old_count"]<=b]
        bands[f"{a}-{b}"]={"baseline":metrics(sub,True),"learned":metrics(sub),"paired":paired(sub)}
    # Per-race count and retained ticket identities. Labels only for audit.
    detailed=[]
    for row,score,result in zip(test,scores,rr,strict=True):
        kept=set(result["ids"])
        detailed.append({**result,"tickets":[{"ticket":t,"old_score":float(row["base"][i]),
            "tree_lower":float(row["lower"][i]),"learned_score":float(score[i]),
            "retained":i in kept,"hit":bool(row["winning"][i])} for i,t in enumerate(row["tickets"])]})
    result={"frozen":frozen,"fit":info,"baseline":base,"learned":new,
        "paired":paired(rr),"bands":bands,
        "wide_cases":[{k:v for k,v in r.items() if k!="ids"} for r in rr if r["old_count"]>=21],
        "historical_holdout_reused":True,"production_changed":False,
        "limits":["Only shrink where the direct tree median is below the V20 consensus.",
          "No new tickets, no imposed count cap, all finals and minimum two retained.",
          "Historical payouts are realized labels, not live odds.",
          "Only 11 original 21+ races across all four windows.",
          "No claim of true optimal count or independent out-of-sample confirmation."]}
    dump(OUT/"summary.json",result)
    dump(OUT/"race_audit.json",detailed)
    print("ADAPTIVE_RESULT",json.dumps(result),flush=True)

def selftest():
    rng=np.random.default_rng(SEED)
    def example(i):
        n=4
        x=np.array([[1.,0.],[2.,0.],[0.,1.],[0.,2.]])
        y=np.array([5. if i%2==0 else 0.,0.,0.,0.])
        return {"n":n,"rid":str(i),"date":f"2026-01-{i%28+1:02d}","group":"test",
            "base":np.array([1.5,1.3,1.2,1.1]),"lower":np.array([1.5,.4,.5,.8]),
            "blocks":{k:x.copy() for k in ("ticket","count","score","components","race")},
            "y":y,"winning":y>0,"winning_payout":5.,"tickets":[[1,2,3],[1,3,2],[2,1,3],[2,3,1]]}
    rows=[example(i) for i in range(60)]
    for kind in ("mix","tree"):
        s={"kind":kind,"design":"all","weight":"ticket","cap":"q99","reg":.3 if kind=="mix" else 10.,"rounds":60}
        p,info=train_predict(s,rows[:40],rows[40:])
        rr=evaluate(rows[40:],p);assert all(2<=r["count"]<=4 for r in rr)
        assert np.isclose(paired(rr)["net_delta"],-paired(rr)["removed_net"])
        assert all(np.all(x<=r["base"]+1e-8) for r,x in zip(rows[40:],p))
    print("ADAPTIVE_BREADTH_SELFTEST_PASSED",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--search",choices=("mix","tree"))
    p.add_argument("--final",action="store_true")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:selftest()
    elif a.final:final()
    else:search(a.search)
