"""V28: relearn ordered podium probability for V20 sparse races only.
Train on complete legal ticket sets and actual winners, not selected tickets.
Compare fresh grouped choice, residual choice and hierarchical first/second/third.
Use equal-count replacement and monetary selection; freeze on earlier windows.
No production edits; no holdout tuning; keep all original >4-ticket races.
"""
import argparse, itertools, json, time, importlib.util
from pathlib import Path
from collections import defaultdict
import numpy as np
import joblib
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location("v27",ROOT/"finals_v20_sparse_v27/train.py")
v27=importlib.util.module_from_spec(s);s.loader.exec_module(v27)
OUT=Path("rerank_output");COST=.95;SEED=2801
DESIGNS=("base55","base113","gate","all_context")
ARCHS=("joint","sequential")
MODES=("fresh","offset")
REGS=(.03,.3,3.)
TREE_CONFIGS=list(itertools.product((2,4),(10.,40.)))
ROUNDS=(80,240)
POLICIES=("same_probability","same_value","same_consensus","ev_value","ev_consensus")
EPS=1e-12

def dump(p,x):v27.dump(p,x)
def log(x):return np.log(np.maximum(x,EPS))
def soft(x):return np.exp(x-logsumexp(x))
def norm(x):
    x=np.maximum(np.asarray(x,float),EPS);return x/x.sum()
def order(x):return np.argsort(-x,kind="stable")
def load():
    fs=v27.load()
    for f in fs:
        for r in f:
            if r["count"]>4:continue
            assert len(r["tickets"])==len(r["p"])==len(r["selected"])
            assert len(set(map(tuple,r["tickets"])))==len(r["p"])
            assert len(r["tickets"])>=2 and np.isclose(r["p"].sum(),1.)
            assert 0<=r["winner"]<len(r["p"]) and r["payout"]>0
    return fs

def candidate_x(r,design):
    if design=="base55":a=r["raw"][:,:55]
    elif design=="base113":a=r["raw"]
    elif design=="gate":a=r["gate"]
    else:
        a=np.column_stack([r["all_raw"],r["gate"],
                            np.repeat(r["context"][None,:],len(r["p"]),axis=0)])
    return np.where(np.isfinite(a),a,np.nan).astype(np.float32)

def groups(tickets):
    heads=defaultdict(list);pairs=defaultdict(list)
    for i,t in enumerate(tickets):
        heads[t[0]].append(i);pairs[tuple(t[:2])].append(i)
    return [np.asarray(x,int) for x in heads.values()],[np.asarray(x,int) for x in pairs.values()]
def group_x(X,ix,p,mode):
    a=X[ix];ok=np.isfinite(a)
    w=norm(p[ix]) if mode=="offset" else np.full(len(ix),1/len(ix))
    den=(ok*w[:,None]).sum(0)
    mean=np.divide((np.where(ok,a,0)*w[:,None]).sum(0),den,out=np.full(X.shape[1],np.nan),where=den>0)
    maximum=np.max(np.where(ok,a,-np.inf),axis=0);maximum[~np.isfinite(maximum)]=np.nan
    return np.r_[len(ix),mean,maximum]
def make_example(r,design,mode,arch,training):
    # Labels passed separately. No actual result is used to form inference features.
    X=candidate_x(r,design);p=norm(r["p"]) if mode=="offset" else np.full(len(X),1/len(X))
    y=int(r["winner"]) if training else None
    def group_example(g):
        Z=np.stack([group_x(X,ix,p,mode) for ix in g])
        q=norm([p[ix].sum() for ix in g])
        target=next(i for i,ix in enumerate(g) if y in ix) if training else None
        return Z,q,target
    if arch=="joint":return {"joint":(X,p,y)}
    h,pa=groups(r["tickets"])
    # First winner, second conditional on first, third conditional on pair.
    # Construct all branches during inference, only the realized branch in training.
    pair_by_head=[[ix for ix in pa if r["tickets"][ix[0]][0]==r["tickets"][hi[0]][0]] for hi in h]
    if training:
        hi=next(i for i,ix in enumerate(h) if y in ix)
        pi=next(ix for ix in pair_by_head[hi] if y in ix)
        return {"first":group_example(h),"second":group_example(pair_by_head[hi]),
                "third":(X[pi],norm(p[pi]),int(np.flatnonzero(pi==y)[0]))}
    return {"first":group_example(h),
            "second":[group_example(g) for g in pair_by_head],
            "third":[[(X[ix],norm(p[ix]),None) for ix in g] for g in pair_by_head],
            "indices":pair_by_head,"n":len(X)}

def pack(ex,training):
    lens=np.array([len(q) for _,q,_ in ex],int);starts=np.r_[0,np.cumsum(lens)[:-1]]
    X=np.concatenate([a for a,_,_ in ex]).astype(np.float32);z=np.concatenate([log(q) for _,q,_ in ex])
    targets=None
    if training:
        assert all(y is not None for _,_,y in ex)
        targets=starts+np.asarray([y for _,_,y in ex],int)
    else:assert all(y is None for _,_,y in ex)
    return X,z,lens,starts,targets

def grouped_prob(raw,lens,starts):
    mx=np.maximum.reduceat(raw,starts)
    e=np.exp(raw-np.repeat(mx,lens));den=np.add.reduceat(e,starts)
    return e/np.repeat(den,lens)

def fit_linear(ex,reg):
    X,z,lens,starts,y=pack(ex,True)
    im=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True);sc=StandardScaler()
    a=np.clip(sc.fit_transform(im.fit_transform(X)),-8,8).astype(np.float32)
    def obj(w):
        raw=z+a@w.astype(np.float32);mx=np.maximum.reduceat(raw,starts)
        e=np.exp(raw-np.repeat(mx,lens));den=np.add.reduceat(e,starts)
        p=e/np.repeat(den,lens);p[y]-=1.
        loss=float(np.mean(mx+np.log(den)-raw[y])+.5*reg*np.dot(w,w))
        grad=(a.T@p.astype(np.float32)).astype(float)/len(ex)+reg*w
        return loss,grad
    o=minimize(obj,np.zeros(a.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":300,"ftol":1e-9,"gtol":1e-6})
    assert np.isfinite(o.x).all() and np.isfinite(o.fun)
    return {"kind":"linear","coef":o.x,"im":im,"sc":sc,
            "info":{"groups":len(ex),"candidates":len(X),"iterations":int(o.nit),"converged":bool(o.success)}}

def fit_tree(ex,depth,reg):
    X,z,lens,starts,y=pack(ex,True)
    labels=np.zeros(len(X));labels[y]=1.
    dm=xgb.DMatrix(X,label=labels,base_margin=z)
    def obj(raw,_):
        p=grouped_prob(np.asarray(raw,float),lens,starts)
        grad=p-labels;hess=np.maximum(2*p*(1-p),1e-7)
        return grad,hess
    m=xgb.train({"objective":"reg:squarederror","max_depth":depth,"eta":.035,"lambda":reg,
        "min_child_weight":1.,"max_bin":64,"tree_method":"hist","nthread":2,"seed":SEED},
        dm,num_boost_round=max(ROUNDS),obj=obj)
    return {"kind":"tree","model":m,"info":{"groups":len(ex),"candidates":len(X),"rounds":max(ROUNDS)}}

def predict_groups(m,ex,rounds):
    X,z,lens,starts,_=pack(ex,False)
    if m["kind"]=="linear":
        a=np.clip(m["sc"].transform(m["im"].transform(X)),-8,8).astype(np.float32)
        raw=z+a@m["coef"].astype(np.float32)
    else:
        dm=xgb.DMatrix(X,base_margin=z)
        raw=m["model"].predict(dm,output_margin=True,iteration_range=(0,rounds))
    p=grouped_prob(raw,lens,starts)
    assert np.isfinite(p).all()
    return np.split(p,np.cumsum(lens)[:-1])

def fit_probability(rows,s):
    ex=[make_example(r,s["design"],s["mode"],s["arch"],True) for r in rows if r["count"]<=4]
    stages=("joint",) if s["arch"]=="joint" else ("first","second","third")
    models={}
    for k in stages:
        data=[e[k] for e in ex]
        models[k]=fit_linear(data,s["reg"]) if s["kind"]=="linear" else fit_tree(data,s["depth"],s["reg"])
    return models

def predict_probability(rows,s,models,rounds):
    sparse=[r for r in rows if r["count"]<=4]
    ex=[make_example(r,s["design"],s["mode"],s["arch"],False) for r in sparse]
    if s["arch"]=="joint":
        pred=predict_groups(models["joint"],[e["joint"] for e in ex],rounds)
    else:
        head=predict_groups(models["first"],[e["first"] for e in ex],rounds)
        pairs=iter(predict_groups(models["second"],[v for e in ex for v in e["second"]],rounds))
        third=iter(predict_groups(models["third"],[v for e in ex for a in e["third"] for v in a],rounds))
        pred=[]
        for e,h in zip(ex,head,strict=True):
            p=np.zeros(e["n"])
            for hp,g in zip(h,e["indices"],strict=True):
                pp=next(pairs)
                for p2,ix in zip(pp,g,strict=True):p[ix]=hp*p2*next(third)
            pred.append(p)
        assert next(pairs,None) is None and next(third,None) is None
    assert all(np.isclose(p.sum(),1.,rtol=1e-6) and len(p)==len(r["p"]) for p,r in zip(pred,sparse,strict=True))
    return pred

def payout_fit(rows,kind):
    # A conditional payout model is fitted on actual winners only, with
    # known pre-race features. Never use the result of an evaluation race.
    rr=[r for r in rows if r["count"]<=4]
    X=np.stack([np.r_[r["gate"][r["winner"]],r["raw"][r["winner"],:55]] for r in rr])
    y=np.array([r["payout"] for r in rr]);b=np.array([r["g"][r["winner"]] for r in rr])
    im=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True);sc=StandardScaler()
    a=np.clip(sc.fit_transform(im.fit_transform(np.where(np.isfinite(X),X,np.nan))),-8,8)
    # Poisson conditional mean correction, using actual payout units.
    z=log(b);scale=max(y.mean(),1.);reg=float(kind)
    def obj(w):
        raw=z+w[0]+a@w[1:];cl=np.clip(raw,-25,25);mu=np.exp(cl);ex=raw-cl
        g=((mu-y)*(raw==cl)+ex)/scale
        return float(np.mean(mu-y*cl+.5*ex**2)/scale+.5*reg*np.dot(w[1:],w[1:])),np.r_[g.mean(),a.T@g/len(a)]+np.r_[0.,reg*w[1:]]
    o=minimize(obj,np.zeros(a.shape[1]+1),jac=True,method="L-BFGS-B",options={"maxiter":300})
    assert np.isfinite(o.x).all()
    return im,sc,o.x
def payouts(rows,model):
    rr=[r for r in rows if r["count"]<=4]
    if model is None:return [r["g"] for r in rr]
    im,sc,w=model;out=[]
    for r in rr:
        x=np.column_stack([r["gate"],r["raw"][:,:55]])
        a=np.clip(sc.transform(im.transform(np.where(np.isfinite(x),x,np.nan))),-8,8)
        out.append(np.exp(np.clip(log(r["g"])+w[0]+a@w[1:],-25,25)))
    return out

def record(r,ids):
    old=set(np.flatnonzero(r["selected"]).tolist());new=set(map(int,ids))
    assert len(new)==len(ids)>=2
    assert min(new)>=0 and max(new)<len(r["selected"])
    if r["count"]>4:assert new==old
    a=new-old;d=old-new;y=r["winner"];pay=r["payout"]*100
    gross=pay*(y in new);old_gross=pay*(y in old)
    net=gross-95*len(new);old_net=old_gross-95*len(old)
    added_net=pay*(y in a)-95*len(a);removed_net=pay*(y in d)-95*len(d)
    assert np.isclose(net-old_net,added_net-removed_net)
    return {"rid":r["rid"],"date":r["date"],"group":r["group"],"old_count":len(old),
        "forced":r["forced"],"count":len(new),"hit":int(y in new),"old_hit":int(y in old),
        "payout":gross,"old_payout":old_gross,"net":net,"old_net":old_net,
        "delta":net-old_net,"added":len(a),"removed":len(d),"added_net":added_net,
        "removed_net":removed_net,"ids":sorted(new),"old_ids":sorted(old)}

def evaluate(rows,probs,gs,policy):
    rr=[];i=0
    for r in rows:
        if r["count"]>4:rr.append(record(r,np.flatnonzero(r["selected"])));continue
        p,g=probs[i],gs[i];i+=1
        value=p*g;consensus=np.minimum(value,r["d"])
        score=p if policy=="same_probability" else value if policy.endswith("value") else consensus
        if policy.startswith("same"):ids=order(score)[:r["count"]]
        else:
            ids=np.flatnonzero(score>COST)
            if len(ids)<2:ids=order(score)[:2]
        rr.append(record(r,ids))
    assert i==len(probs)==len(gs)
    return rr
def paired(rr):
    if not rr:return {"races":0}
    day=defaultdict(float)
    for r in rr:day[r["date"]]+=r["delta"]
    v=np.array(list(day.values()));ix=np.random.default_rng(SEED).integers(0,len(v),(2000,len(v)))
    delta=float(v.sum())
    return {"races":len(rr),"net_delta":delta,"without_best_day":delta-max(0,float(v.max())),
        "ci95":np.quantile(v[ix].sum(1),[.025,.975]).tolist(),
        "added":sum(r["added"] for r in rr),"removed":sum(r["removed"] for r in rr),
        "added_net":sum(r["added_net"] for r in rr),"removed_net":sum(r["removed_net"] for r in rr),
        "recovered_hits":sum(r["hit"]>r["old_hit"] for r in rr),"lost_hits":sum(r["hit"]<r["old_hit"] for r in rr),
        "changed_races":sum(r["added"]+r["removed"]>0 for r in rr)}
def accuracy(rows,ps):
    rr=[r for r in rows if r["count"]<=4]
    def one(p,r):
        y=r["winner"];ts=r["tickets"];win=ts[y]
        first=np.array([t[0]==win[0] for t in ts]);pair=np.array([tuple(t[:2])==tuple(win[:2]) for t in ts])
        a=float(p[first].sum());b=float(p[pair].sum());c=float(p[y])
        rank=1+int((p>p[y]).sum())
        return [float(-log(c)),float(-log(a)),float(-log(b/max(a,EPS))),float(-log(c/max(b,EPS))),rank,int(rank<=r["count"])]
    vals=np.asarray([one(p,r) for p,r in zip(ps,rr,strict=True)])
    base=np.asarray([one(r["p"],r) for r in rr])
    keys=("nll","first_nll","second_nll","third_nll","mean_rank","same_count_probability_hits_rate")
    return {"learned":dict(zip(keys,vals.mean(0).tolist())),"baseline":dict(zip(keys,base.mean(0).tolist()))}
def specs(kind,design,arch):
    for mode in MODES:
        if kind=="linear":
            for reg in REGS:yield dict(kind=kind,design=design,arch=arch,mode=mode,reg=reg)
        else:
            for depth,reg in TREE_CONFIGS:yield dict(kind=kind,design=design,arch=arch,mode=mode,depth=depth,reg=reg)

def search(kind,design,arch):
    fs=load();results={}
    for i in (1,2):
        tr=sum(fs[:i],[]);te=fs[i]
        gp={"frozen":payouts(te,None),**{str(k):payouts(te,payout_fit(tr,k)) for k in (.3,3.)}}
        for s in specs(kind,design,arch):
            start=time.monotonic();m=fit_probability(tr,s)
            for rounds in ((0,) if kind=="linear" else ROUNDS):
                ps=predict_probability(te,s,m,rounds);acc=accuracy(te,ps)
                for pn,gs in gp.items():
                    for policy in POLICIES:
                        if policy=="same_probability" and pn!="frozen":continue
                        config={**s,"rounds":rounds,"payout":pn,"policy":policy}
                        rr=evaluate(te,ps,gs,policy)
                        w={"window":i+1,"all":v27.metrics(rr),"sparse":v27.metrics([r for r in rr if r["old_count"]<=4]),
                           "paired":paired(rr),"accuracy":acc}
                        key=json.dumps(config,sort_keys=True)
                        results.setdefault(key,{"spec":config,"windows":[]})["windows"].append(w)
            print("PROBABILITY_FIT",i,s,{k:v["info"] for k,v in m.items()},"seconds",round(time.monotonic()-start,2),flush=True)
    assert all(len(r["windows"])==2 for r in results.values())
    dump(OUT/"development.json",list(results.values()))
    print("SEARCH_DONE",kind,design,arch,len(results),flush=True)

def final():
    paths=list(Path("v28_dev").rglob("development.json"));assert len(paths)==16
    rec=[r for p in paths for r in json.loads(p.read_text())]
    assert len(rec)==8*(6+16)*13
    for r in rec:
        w=[x["paired"] for x in r["windows"]]
        r["supported"]=all(x["net_delta"]>0 and x["without_best_day"]>=-1e-7 for x in w)
        r["worst_delta_per_race"]=min(x["net_delta"]/x["races"] for x in w)
        r["total_delta"]=sum(x["net_delta"] for x in w)
    good=[r for r in rec if r["supported"]]
    best=max(good or rec,key=lambda r:(r["worst_delta_per_race"],r["total_delta"]))
    frozen={"total":len(rec),"supported":len(good),"chosen":best,"diagnostic_only":not bool(good)}
    dump(OUT/"frozen.json",frozen);dump(OUT/"all_development.json",rec)
    print("FROZEN_RERANK",json.dumps(frozen),flush=True)
    fs=load();tr=sum(fs[:3],[]);te=fs[3];s=best["spec"]
    model=fit_probability(tr,s);ps=predict_probability(te,s,model,s["rounds"])
    pm=None if s["payout"]=="frozen" else payout_fit(tr,float(s["payout"]))
    rr=evaluate(te,ps,payouts(te,pm),s["policy"])
    base=v27.metrics(rr,True);new=v27.metrics(rr)
    assert base["tickets"]==2085 and base["hits"]==40 and np.isclose(base["net"],171615.)
    cohorts={}
    for name,sub in [("2-4",[r for r in rr if r["old_count"]<=4]),("forced",[r for r in rr if r["forced"]>0]),
         ("natural",[r for r in rr if r["old_count"]<=4 and r["forced"]==0]),
         *[(str(k),[r for r in rr if r["old_count"]==k]) for k in (2,3,4)]]:
        cohorts[name]={"baseline":v27.metrics(sub,True),"learned":v27.metrics(sub),"paired":paired(sub)}
    report={"frozen":frozen,"baseline":base,"learned":new,"paired":paired(rr),"cohorts":cohorts,
            "accuracy":accuracy(te,ps),"fit":{k:v["info"] for k,v in model.items()},
            "historical_holdout_reused":True,"production_changed":False,
            "limits":["Only original V20 2-4-ticket races are relearned. No other race modified.",
                      "Same-count policies compare composition at original cost; EV policies can change count without a cap.",
                      "First55/113 are saved feature blocks, not a newly collected rider database.",
                      "Conditional payout uses historical labels rather than live odds.",
                      "Only 225 earlier sparse races for final fit; reused 153 sparse holdout. No deployment decision."]}
    dump(OUT/"summary.json",report);dump(OUT/"race_audit.json",rr)
    joblib.dump({"spec":s,"probability":model,"payout":pm},OUT/"research_model.joblib",compress=3)
    print("RERANK_RESULT",json.dumps(report),flush=True)

def selftest():
    ts=list(itertools.permutations(range(1,5),3));n=len(ts)
    rows=[]
    for i in range(24):
        X=np.array([[t[0],t[1],t[2],int(t[0]==1)] for t in ts],np.float32)
        X=np.tile(X,(1,67))[:,:265]
        r={"rid":str(i),"date":f"2026-01-{i+1:02d}","group":"test","tickets":ts,
           "raw":X[:,:113],"all_raw":X,"gate":X[:,:28],"context":np.ones(4),
           "count":2,"forced":0,"selected":np.arange(n)<2,
           "winner":i%3,"payout":5.,"p":np.full(n,1/n),"g":np.full(n,10.),"d":np.full(n,1.1)}
        rows.append(r)
    for arch,kind in itertools.product(ARCHS,("linear","tree")):
        s={"arch":arch,"kind":kind,"design":"base55","mode":"fresh","reg":.3 if kind=="linear" else 10.,"depth":2}
        m=fit_probability(rows[:18],s);p=predict_probability(rows[18:],s,m,0 if kind=="linear" else 80)
        rr=evaluate(rows[18:],p,payouts(rows[18:],None),"same_probability")
        assert all(r["count"]==2 for r in rr)
        assert np.isclose(paired(rr)["net_delta"],paired(rr)["added_net"]-paired(rr)["removed_net"])
    for k in (.3,3.):
        m=payout_fit(rows[:18],k);assert all(np.isfinite(p).all() for p in payouts(rows[18:],m))
    print("RERANK_SELFTEST_PASSED",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--kind",choices=("linear","tree"));p.add_argument("--design",choices=DESIGNS)
    p.add_argument("--arch",choices=ARCHS);p.add_argument("--final",action="store_true");p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:selftest()
    elif a.final:final()
    else:search(a.kind,a.design,a.arch)
