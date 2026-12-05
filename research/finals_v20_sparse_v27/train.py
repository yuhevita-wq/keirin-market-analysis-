"""V27: exact V20 sparse-race audit and forward learning of omitted ticket value.
Scope defined by user's question: original V20 count 2-4, not a new count cap.
Preserve all other races and all existing selected tickets. Test additions only.
Use actual realized gross labels, zero for losing tickets. No holdout selection.
"""
import argparse, hashlib, importlib.util, itertools, json, time
from collections import Counter, defaultdict
from pathlib import Path
import joblib
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
OUT=Path("sparse_output")
COST=.95
SEED=2701
spec=importlib.util.spec_from_file_location("breadth",ROOT/"finals_v20_breadth_v25/diagnose.py")
v25=importlib.util.module_from_spec(spec);spec.loader.exec_module(v25)
def log(x):return np.log(np.maximum(x,1e-10))
def dump(p,x):v25.dump(p,x)
def rank(x):
    r=np.empty(len(x),float);r[np.argsort(-x,kind="stable")]=np.arange(len(x))/max(1,len(x)-1)
    return r
def inputs(r,p,g,d,gs,ds,ids):
    assert "winner" not in r and "payout" not in r
    f=p*g;s=np.minimum(f,d)
    selected=np.zeros(len(p),bool);selected[ids]=True
    base=np.maximum(s,1e-8)
    gate=np.column_stack([log(p),log(g),log(d),log(f),log(base),log(f)-log(d),
        log(gs.T),log(ds.T),np.std(log(gs),axis=0),np.std(log(ds),axis=0),
        np.sum(gs*p[None,:]>COST,axis=0),np.sum(ds>COST,axis=0),
        rank(p),rank(g),rank(f),rank(d),rank(s),f>COST,d>COST])
    race=v25.features(r,p,g,d,gs,ds,ids)
    ctx=np.concatenate([race[k] for k in ("count","race","score","components")])
    return {"base":base,"p":p,"g":g,"d":d,"factor":f,"selected":selected,
        "gate":gate.astype(np.float32),"raw":np.asarray(r["X"][:,:113],np.float32),
        "all_raw":np.asarray(r["X"],np.float32),
        "context":ctx.astype(np.float32),
        "forced":max(0,2-int(np.sum(s>COST))),"count":len(ids)}
def extract(window):
    fs=v25.source();v20=v25.load_module()
    tr=sum(fs[:window],[]);te=fs[window]
    if window==4:
        path=Path("v21/composition_model.joblib")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==v25.EXPECTED
        z=joblib.load(path);m=z["model"]
        _,keep=v20.masked([te[0]],"v18_head_context")
        assert list(z["keep"])==keep and tuple(z["direct_keys"])==v20.DK and tuple(z["payout_keys"])==v20.GK
        saved={str(r["rid"]):r for r in json.loads(Path("v20/refit_v18_head_context_rows.json").read_text())}
    else:
        rr,_=v20.masked(tr,"v18_head_context");m,_=v20.v18.fit(rr);saved=None
    rows=[]
    for r in te:
        safe={k:v for k,v in r.items() if k not in ("winner","payout")}
        (masked,),_=v20.masked([safe],"v18_head_context")
        pp,gg,dd=v20.v18.predict(masked,m)
        p=v25.norm(pp["conditional:0.03"])
        gs=np.stack([gg[k] for k in v20.GK]);ds=np.stack([dd[k] for k in v20.DK])
        g=gg["learned:q99"];d=np.median(ds,axis=0)
        assert np.allclose(g,np.median(gs,axis=0))
        ids=v25.select(np.minimum(p*g,d));y=int(r["winner"]);pay=float(r["payout"])
        if saved is not None:
            z=saved[str(r["rid"])]
            assert {tuple(r["cs"][i]) for i in ids}==set(map(tuple,z["tickets"]))
        x=inputs(safe,p,g,d,gs,ds,ids)
        # Keep all legal candidates in sparse races; compact other races.
        if len(ids)>4:
            x={k:x[k] for k in ("count","selected","forced")}
        rows.append({**x,"rid":str(r["rid"]),"date":str(r["date"]),"group":str(r["group"]),
                     "winner":y,"payout":pay,"tickets":list(map(tuple,r["cs"])) if len(ids)<=4 else None})
    OUT.mkdir(exist_ok=True);joblib.dump({"window":window,"rows":rows},OUT/"extracted.joblib",compress=3)
    print("EXTRACTED",window,len(rows),"sparse",sum(r["count"]<=4 for r in rows),"forced",sum(r["forced"]>0 for r in rows),flush=True)
def load():
    ps=list(Path("v27_source").rglob("extracted.joblib"));assert len(ps)==4
    d={x["window"]:x["rows"] for x in map(joblib.load,ps)}
    fs=[d[i] for i in (1,2,3,4)]
    assert list(map(len,fs))==[125,167,158,324]
    assert [sum(r["count"]<=4 for r in f) for f in fs]==[56,98,71,153]
    for a,b in zip(fs,fs[1:]):assert max(r["date"] for r in a)<min(r["date"] for r in b)
    return fs
def record(r,extra=()):
    ids=np.flatnonzero(r["selected"]);new=np.asarray(extra,int)
    assert len(set(new.tolist()))==len(new) and not r["selected"][new].any()
    hit=int(r["selected"][r["winner"]]);added_hit=int(r["winner"] in new)
    assert hit+added_hit<=1
    return {"rid":r["rid"],"date":r["date"],"group":r["group"],"old_count":len(ids),"forced":r["forced"],
            "count":len(ids)+len(new),"hit":hit+added_hit,"old_hit":hit,
            "payout":r["payout"]*100*(hit+added_hit),"old_payout":r["payout"]*100*hit,
            "net":100*r["payout"]*(hit+added_hit)-95*(len(ids)+len(new)),
            "old_net":100*r["payout"]*hit-95*len(ids),
            "delta":100*r["payout"]*added_hit-95*len(new),"added":len(new),
            "extra_ids":new.tolist()}
def metrics(rr,old=False):
    if not rr:return {"races":0}
    n=len(rr);k=sum(r["old_count" if old else "count"] for r in rr);p=sum(r["old_payout" if old else "payout"] for r in rr)
    day=defaultdict(float)
    for r in rr:day[r["date"]]+=r["old_net" if old else "net"]
    v=np.r_[0,np.cumsum([day[d] for d in sorted(day)])]
    hits=sum(r["old_hit" if old else "hit"] for r in rr)
    return {"races":n,"hits":hits,"hit_rate":hits/n,"tickets":k,"stake":100*k,"payout":p,
            "net":p-95*k,"roi":100*p/(100*k)+5,"mean_count":k/n,"max_count":max(r["old_count" if old else "count"] for r in rr),
            "drawdown":float(np.max(np.maximum.accumulate(v)-v)),
            "net_without_largest_payout":p-95*k-max(r["old_payout" if old else "payout"] for r in rr)}
def pair(rr):
    if not rr:return {"races":0}
    day=defaultdict(float)
    for r in rr:day[r["date"]]+=r["delta"]
    v=np.asarray(list(day.values()));ix=np.random.default_rng(SEED).integers(0,len(v),(3000,len(v)))
    return {"races":len(rr),"net_delta":float(v.sum()),"without_best_day":float(v.sum()-max(0,v.max())),
            "ci95":np.quantile(v[ix].sum(1),[.025,.975]).tolist(),"added":sum(r["added"] for r in rr),
            "recovered_hits":sum(r["hit"]-r["old_hit"] for r in rr),"changed_races":sum(r["added"]>0 for r in rr)}
def audit(rows):
    out={}
    for name,rr in [("all",rows),("2-4",[r for r in rows if r["count"]<=4]),
                    ("forced",[r for r in rows if r["count"]<=4 and r["forced"]>0]),
                    ("natural",[r for r in rows if r["count"]<=4 and r["forced"]==0]),
                    *[(str(k),[r for r in rows if r["count"]==k]) for k in sorted({r["count"] for r in rows})]]:
        b=metrics([record(r) for r in rr],True)
        if name in ("2-4","forced","natural","2","3","4") and rr:
            miss=[r for r in rr if not r["selected"][r["winner"]]]
            gates=Counter();top=Counter();oracle=Counter();rankings=[];payouts=[]
            for r in miss:
                y=r["winner"];f=r["factor"][y];d=r["d"][y]
                g="both" if f<=COST and d<=COST else "factor" if f<=COST else "direct" if d<=COST else "neither"
                gates[g]+=1;payouts.append(r["payout"]*100)
                pr=int(np.sum(r["p"]>r["p"][y])+1);sr=int(np.sum(r["base"]>r["base"][y])+1)
                rankings.append((pr,sr))
                for k in (2,4,6,10,20):
                    top["p_top_"+str(k)]+=int(pr<=k);top["consensus_top_"+str(k)]+=int(sr<=k)
                oracle["actual_payout_clears_factor_only"]+=int(f<=COST and r["p"][y]*r["payout"]>COST)
            b.update(missed=len(miss),miss_gates=dict(gates),miss_rank=dict(top),
                     median_winner_ranks=np.median(rankings,axis=0).tolist() if rankings else None,
                     missed_winner_payout_total=sum(payouts),oracle_diagnostic=dict(oracle))
        out[name]=b
    return out
DESIGNS=("gate","gate_context","gate_raw","gate_all","gate_raw_context")
def mat(r,design):
    a=[r["gate"]]
    if "all" in design:a.append(r["all_raw"])
    elif "raw" in design:a.append(r["raw"])
    if "context" in design:a.append(np.repeat(r["context"][None,:],len(r["base"]),axis=0))
    return np.column_stack(a)
def pack(rows,design,weight,offset):
    xx=[];yy=[];bb=[];ww=[];lens=[]
    for r in rows:
        if r["count"]>4:continue
        ix=np.flatnonzero(~r["selected"]);y=np.zeros(len(ix))
        y[ix==r["winner"]]=r["payout"]
        b={"consensus":r["base"],"factor":r["factor"],"direct":r["d"]}[offset]
        xx.append(mat(r,design)[ix]);yy.append(y);bb.append(np.maximum(b[ix],1e-8))
        ww.append(np.full(len(ix),1/len(ix) if weight=="race" else 1.));lens.append(len(ix))
    X=np.concatenate(xx).astype(np.float32);X=np.where(np.isfinite(X),X,np.nan)
    return X,np.concatenate(yy),np.concatenate(bb),np.concatenate(ww),lens
def fit_predict(tr,te,s):
    X,y,b,w,_=pack(tr,s["design"],s["weight"],s["offset"])
    T,_,bt,_,lens=pack(te,s["design"],s["weight"],s["offset"])
    if s["cap"]=="q99":y=np.minimum(y,np.quantile(y[y>0],.99))
    w=w/w.mean()
    if s["kind"]=="tree":
        dm=xgb.DMatrix(X,label=y,base_margin=log(b),weight=w)
        mt=xgb.DMatrix(T,base_margin=log(bt))
        m=xgb.train({"objective":"count:poisson","max_depth":s["depth"],"eta":.035,"lambda":s["reg"],
                      "min_child_weight":10,"max_bin":64,"nthread":2,"seed":SEED},dm,num_boost_round=s["rounds"])
        pred=m.predict(mt)
    else:
        im=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True);sc=StandardScaler()
        a=np.clip(sc.fit_transform(im.fit_transform(X)),-8,8).astype(np.float32)
        t=np.clip(sc.transform(im.transform(T)),-8,8).astype(np.float32)
        z=log(b);wt=w/w.sum();scale=max(float(np.dot(wt,y)),.1)
        def objective(q):
            raw=z+q[0]+a@q[1:].astype(np.float32);cl=np.clip(raw,-25,25);mu=np.exp(cl)
            ex=raw-cl;der=wt*((mu-y)*(raw==cl)+ex)/scale
            return float(np.dot(wt,mu-y*cl+.5*ex**2)/scale+.5*s["reg"]*np.dot(q[1:],q[1:])),np.r_[der.sum(),a.T@der]+np.r_[0.,s["reg"]*q[1:]]
        o=minimize(objective,np.zeros(a.shape[1]+1),jac=True,method="L-BFGS-B",options={"maxiter":200})
        assert np.isfinite(o.x).all()
        pred=np.exp(np.clip(log(bt)+o.x[0]+t@o.x[1:].astype(np.float32),-25,25))
    assert np.isfinite(pred).all()
    chunks=iter(np.split(pred,np.cumsum(lens)[:-1]));rr=[]
    for r in te:
        if r["count"]<=4:
            score=next(chunks);ix=np.flatnonzero(~r["selected"])
            # Existing selected set untouched; newly positive expected
            # contribution only, with the same real 95-yen net cost.
            extra=ix[score>COST]
            rr.append(record(r,extra))
        else:rr.append(record(r))
    assert next(chunks,None) is None
    return rr
def specs(kind,design):
    for offset,weight,cap in itertools.product(("consensus","factor","direct"),("race","ticket"),("raw","q99")):
        if kind=="linear":
            for reg in (.03,.3,3.):
                yield dict(kind=kind,design=design,offset=offset,weight=weight,cap=cap,reg=reg)
        else:
            for dep,reg,rounds in itertools.product((2,4),(10.,40.),(100,300)):
                yield dict(kind=kind,design=design,offset=offset,weight=weight,cap=cap,depth=dep,reg=reg,rounds=rounds)
def learn(kind,design):
    fs=load();out=[]
    for s in specs(kind,design):
        w=[]
        for i in (1,2):
            rr=fit_predict(sum(fs[:i],[]),fs[i],s)
            w.append({"window":i+1,"all":metrics(rr),"sparse":metrics([r for r in rr if r["old_count"]<=4]),
                      "paired":pair(rr)})
        out.append({"spec":s,"windows":w})
        if len(out)%12==0:print("FIT",kind,design,len(out),flush=True)
    dump(OUT/"development.json",out);print("DEVELOPMENT_COMPLETE",kind,design,len(out),flush=True)
def final():
    fs=load()
    reports={str(i):audit(f) for i,f in enumerate(fs,1)}
    print("SPARSE_AUDIT",json.dumps(reports),flush=True)
    ps=list(Path("v27_dev").rglob("development.json"));assert len(ps)==10
    rec=[x for p in ps for x in json.loads(p.read_text())]
    assert len(rec)==sum(len(list(specs(k,d))) for k in ("tree","linear") for d in DESIGNS)
    for r in rec:
        w=[x["paired"] for x in r["windows"]]
        r["supported"]=all(x["net_delta"]>0 and x["without_best_day"]>=-1e-7 for x in w)
        r["worst_delta_per_race"]=min(x["net_delta"]/x["races"] for x in w)
    good=[r for r in rec if r["supported"]]
    best=max(good or rec,key=lambda r:r["worst_delta_per_race"])
    frozen={"total":len(rec),"supported":len(good),"chosen":best,"diagnostic_only":not bool(good)}
    dump(OUT/"frozen.json",frozen);dump(OUT/"development_all.json",rec)
    rr=fit_predict(sum(fs[:3],[]),fs[3],best["spec"])
    assert metrics(rr,True)["tickets"]==2085 and metrics(rr,True)["hits"]==40
    result={"frozen":frozen,"baseline":metrics(rr,True),"learned":metrics(rr),"paired":pair(rr),
            "cohorts":{name:{"baseline":metrics(sub,True),"learned":metrics(sub),"paired":pair(sub)}
                for name,sub in [("2-4",[r for r in rr if r["old_count"]<=4]),
                                 ("forced",[r for r in rr if r["old_count"]<=4 and r["forced"]>0]),
                                 ("natural",[r for r in rr if r["old_count"]<=4 and r["forced"]==0]),
                                 *[(str(k),[r for r in rr if r["old_count"]==k]) for k in (2,3,4)]]},
            "historical_holdout_reused":True,"production_changed":False,
            "limits":["Only additions to original 2-4 ticket races; all original bets retained.",
                      "No imposed new count target or cap. Actual payout labels, no live odds.",
                      "Same historical evaluation reused. No independent confirmation."]}
    dump(OUT/"summary.json",{"audit":reports,"result":result})
    dump(OUT/"race_audit.json",rr)
    print("SPARSE_LEARNING_RESULT",json.dumps(result),flush=True)
def selftest():
    r={"rid":"test","date":"2026-01-01","group":"x","selected":np.array([True,True,False,False]),
       "count":2,"forced":1,"winner":2,"payout":6.}
    assert record(r,[2])["delta"]==505 and record(r,[3])["delta"]==-95
    assert metrics([record(r,[2])])["net"]==315
    print("SPARSE_SELFTEST_PASSED",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--extract",type=int,choices=(1,2,3,4))
    p.add_argument("--kind",choices=("tree","linear"));p.add_argument("--design",choices=DESIGNS)
    p.add_argument("--final",action="store_true");p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:selftest()
    elif a.extract:extract(a.extract)
    elif a.final:final()
    else:learn(a.kind,a.design)
