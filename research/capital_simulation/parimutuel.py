"""Phase 7: pari-mutuel residual research, not a live betting system.
Use actual settled payout labels and complete final quote books (retrospective).
Separate calibrated market-only and market+ability/line models on the same races.
No second deduction of takeout; reciprocal-odds overround is an observed proxy,
not an exact published statutory takeout rate.
"""
from reach_policy import load, grids, MARKETS
from phase1 import ROOT,AUDIT,STARTS,TARGET,race_day
from race_gate import context,flat,paths
from collections import Counter,defaultdict
from datetime import date
from pathlib import Path
import gzip,hashlib,json,math
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.optimize import minimize
OUT=Path("capital-parimutuel-results")
M=("3連単","3連複")
MODES=("market","combined")
POINTS=(2,3,4,5)
FRACTIONS=(1.,.50,.25,.10,.05,.02,.01)
def join(rows):
    by={r[2]:r for r in rows};out=[];audit=Counter()
    for year in (2025,2026):
        p=ROOT/f"data/odds_only/odds_{year}.jsonl.gz"
        with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==AUDIT["years"][str(year)]["sha256"]
        seen=set()
        with gzip.open(p,"rt") as f:
            for line in f:
                a=json.loads(line);rid=str(a["race_id"]);audit["odds_rows"]+=1
                if rid in seen:raise RuntimeError("duplicate archived odds id")
                seen.add(rid)
                if rid not in by:continue
                day,dt,_,card,pay=by[rid]
                if day!=race_day(rid):audit["date_conflict"]+=1;continue
                g=grids(card);fs=[]
                try:
                    for j,m in enumerate(M):
                        keys,X,names=g[3,j==0]
                        sep="-" if j==0 else "="
                        kk=[sep.join(map(str,k)) for k in keys]
                        book=a["odds"][m]
                        if set(kk)!=set(book):raise ValueError("incomplete odds")
                        price=np.array([float(book[k]) for k in kk])
                        if not np.isfinite(price).all() or price.min()<1:raise ValueError("invalid price")
                        y=np.array([pay[m].get(k,0) for k in keys],float)
                        if (y>0).sum()!=1:raise ValueError("abnormal payout")
                        i=int(np.argmax(y));audit[f"{m}_actual_payout_matches_quote"]+=int(abs(y[i]-100*price[i])<.01)
                        q=1/price;q/=q.sum()
                        fs.append((keys,X,price,q,y,i))
                    # Independent other-pool market information, at the same
                    # unknown final snapshot (not a verified live signal).
                    uk={k:i for i,k in enumerate(fs[1][0])}
                    ix=np.array([uk[tuple(sorted(k))] for k in fs[0][0]])
                    t,u=fs[0][3],fs[1][3];cross=np.bincount(ix,weights=t,minlength=len(u))
                    alt=(u[ix]*t/np.maximum(cross[ix],1e-15),cross)
                    new=[]
                    for j,(keys,X,price,q,y,i) in enumerate(fs):
                        lp=np.log(q);z=np.log(price);d=np.clip(np.log(np.maximum(alt[j],1e-15))-lp,-8,8)
                        O=np.column_stack([z/5,(z/5)**2,d,d*d/5,z*d/5,(lp-lp.max())/5])
                        # Fit scaling on train later. Include market interactions
                        # with structural evidence; no actual payout in input.
                        A=X.astype(np.float32,copy=False)
                        new.append((keys,price,q,y,i,O,A))
                    cx,_=context(card);out.append((day,dt,rid,cx,new));audit["matched"]+=1
                except (KeyError,ValueError,TypeError):audit["invalid"]+=1
    print("PARI_JOIN",json.dumps(dict(audit),ensure_ascii=False),flush=True)
    return sorted(out,key=lambda r:r[:3]),dict(audit)
def design(fs,mode,scale=None):
    keys,price,q,y,i,O,A=fs
    if mode=="market":return O
    if scale is None:raise RuntimeError("missing fit-only scaling")
    mean,std=scale;z=np.clip((A-mean)/std,-6,6)
    return np.column_stack([O,z,z*O[:,0,None],z*O[:,2,None]])
def fit(rows):
    models={}
    for j,m in enumerate(M):
        a=np.concatenate([r[4][j][6] for r in rows])
        scale=(a.mean(axis=0),np.maximum(a.std(axis=0),.1));del a
        for mode in MODES:
            # Group equal ticket counts to vectorize race-conditional softmax.
            # Maximize likelihood relative to market, never independent ticket probabilities.
            groups=defaultdict(list)
            for r in rows:
                f=r[4][j];groups[len(f[0])].append(f)
            batches=[]
            for group in groups.values():
                for start in range(0,len(group),128):
                    gg=group[start:start+128]
                    X=np.stack([design(f,mode,scale) for f in gg]).astype(np.float32)
                    lp=np.stack([np.log(f[2]) for f in gg]);ix=np.array([f[4] for f in gg])
                    batches.append((X,lp,ix))
            n=len(rows);dim=batches[0][0].shape[2]
            def loss(w):
                obj=0.;grad=np.zeros(dim)
                for X,lp,ix in batches:
                    s=lp+X@w;mx=s.max(axis=1,keepdims=True);e=np.exp(s-mx);p=e/e.sum(axis=1,keepdims=True)
                    ind=np.arange(len(ix));obj+=float(np.sum(np.log(e.sum(axis=1))+mx[:,0]-s[ind,ix]))
                    grad+=np.einsum("bt,btd->d",p,X)-X[ind,ix].sum(axis=0)
                return obj/n+.005*(w@w),grad/n+.01*w
            opt=minimize(loss,np.zeros(dim),jac=True,method="L-BFGS-B",options={"maxiter":60,"ftol":1e-8})
            if not np.isfinite(opt.fun):raise RuntimeError("nonfinite optimizer")
            models[(m,mode)]=(opt.x,scale)
            del batches
            print("PARI_FIT",m,mode,n,float(opt.fun),bool(opt.success),str(opt.message),flush=True)
    return models
def predict(fs,m,mode,models):
    w,scale=models[(m,mode)];s=np.log(fs[2])+design(fs,mode,scale)@w;s-=s.max();p=np.exp(s);return p/p.sum()
def examples(rows,models,label):
    ex=defaultdict(list);metrics=defaultdict(lambda:np.zeros(3));pool=defaultdict(list)
    for day,dt,rid,cx,fs in rows:
        for j,m in enumerate(M):
            f=fs[j];keys,price,q,y,i,O,A=f
            S=float(np.sum(1/price));ret=1/S
            pool[m].append(ret)
            ps={mode:predict(f,m,mode,models) for mode in MODES}
            for mode,p in (("raw_market",q),*ps.items()):
                metrics[(m,mode)]+=[-math.log(max(p[i],1e-15)),int(np.argmax(p)==i),np.sum((p-np.eye(1,len(p),i)[0])**2)]
            for mode,p in ps.items():
                ev=p*price;lift=p/q
                order=np.argsort(-ev,kind="stable")[:max(POINTS)]
                other=ps["market"]
                for k in POINTS:
                    ids=order[:k];score=float(ev[ids].mean())
                    gross=int(y[ids].sum());net=gross/(100*k)
                    features=np.r_[cx,ret,score,ev[ids].min(),ev[ids].max(),lift[ids].mean(),p[ids].sum(),q[ids].sum(),other[ids].sum(),np.log(price[ids]).mean(),np.log(price[ids]).std(),q.max(),-q@np.log(q),A[ids].mean(axis=0)]
                    ex[(m,mode,k)].append((day,dt,rid,m,k,gross,tuple(keys[z] for z in ids),score,features,net))
    met={m:{mode:dict(zip(("logloss","top1","brier"),(metrics[(m,mode)]/len(rows)).tolist())) for mode in ("raw_market",*MODES)} for m in M}
    pm={m:{"mean_implied_market_return":float(np.mean(v)),"median_implied_market_return":float(np.median(v))} for m,v in pool.items()}
    print("PARI_PROBABILITY",label,len(rows),json.dumps(met,ensure_ascii=False),flush=True)
    print("PARI_POOL",label,json.dumps(pm,ensure_ascii=False),flush=True)
    return ex,met,pm
def train_gate(ex):
    gates={}
    for key,rs in ex.items():
        X=np.stack([r[8] for r in rs]);y=np.array([r[9]-r[7] for r in rs])
        # Learn realized return residual, not hit rate. Shrink toward zero via
        # limited depth and strong regularization. Separate time block.
        gate=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=20,learning_rate=.05,random_state=2026).fit(X,y)
        gates[key]=gate
    return gates
def scored(ex,gates):
    out={}
    for key,rs in ex.items():
        correction=gates[key].predict(np.stack([r[8] for r in rs]))
        for mode in ("ev","residual_gate"):
            out[(*key,mode)]=[(float(r[7]+(d if mode=="residual_gate" else 0)),*r[:6],"free",r[6]) for r,d in zip(rs,correction)]
    return out
def select(rs,cut):return [r for r in rs if r[0]>=cut]
def main():
    OUT.mkdir(exist_ok=True);raw,ca,cov=load();rows,audit=join(raw);del raw
    fitrows=[r for r in rows if r[0]<"2025-07-01"];gate=[r for r in rows if "2025-07-01"<=r[0]<"2025-10-01"];val=[r for r in rows if "2025-10-01"<=r[0]<"2026-01-01"];test=[r for r in rows if r[0]>="2026-01-01"]
    if min(map(len,(fitrows,gate,val,test)))<500:raise RuntimeError("insufficient matched dates")
    print("PARI_SPLITS",list(map(len,(fitrows,gate,val,test))),flush=True)
    models=fit(fitrows)
    g,gm,gp=examples(gate,models,"gate_fit");gates=train_gate(g);del g
    v,vm,vp=examples(val,models,"validation");vs=scored(v,gates);del v
    # Candidate thresholds are selected on 2025 only. All candidates must
    # predict at least break-even; never force wagers in a negative-return pool.
    grid=[]
    for key,rs in vs.items():
        vals=np.array([r[0] for r in rs])
        for frac in FRACTIONS:
            cut=max(1.,float(np.quantile(vals,1-frac)))
            f=flat(select(rs,cut))
            if f["roi_lower"] is None:continue
            grid.append({"key":key,"fraction":frac,"cut":cut,"validation":f})
    def best_for(mode):
        gg=[a for a in grid if a["key"][1]==mode]
        return max(gg,key=lambda a:(a["validation"]["roi_lower"],a["validation"]["races"])) if gg else None
    chosen={m:best_for(m) for m in MODES}
    print("PARI_VALIDATION_SELECTED",json.dumps(chosen,ensure_ascii=False),flush=True)
    t,tm,tp=examples(test,models,"2026_H1");ts=scored(t,gates);del t
    result={}
    for mode,p in chosen.items():
        if p is None:result[mode]={"status":"NO_VALIDATION_CANDIDATES"};continue
        rs=ts[tuple(p["key"])];ss=select(rs,p["cut"]);f=flat(ss)
        # Frozen diagnostic even if validation fails. No recommendation.
        valid=p["validation"]["roi_lower"]>1
        res={"validation":p,"test":f,"all_same_portfolios":flat(rs),"validated_gate":valid,"capital_diagnostic":{str(i):paths(ss,date(2026,1,1),date(2026,6,30),i) for i in STARTS},"status":"RESEARCH_ONLY"}
        result[mode]=res
        print("PARI_RESULT",mode,json.dumps(res,ensure_ascii=False),flush=True)
    print("PARI_NO_BET_REFERENCE",json.dumps({str(i):i for i in STARTS}),flush=True)
    summary={"status":"COMPLETE","real_money":False,"not_live_usable":True,"market_quote":"final only; no executable pre-close timestamps","actual_payout_labels":True,"markets":M,"audit":audit,"card_audit":ca,"splits":list(map(len,(fitrows,gate,val,test))),"probability":{"gate_fit":gm,"validation":vm,"test":tm},"implied_pool_return":{"gate_fit":gp,"validation":vp,"test":tp},"validation_grid":grid,"results":result,"limitations":["other five markets lack matched accessible full quote books in this run","2026 H1 previously examined","final quote counterfactual only, not pre-close price or liquidity proof","2–5 ticket candidate search, not exhaustive","daily clustered lower bound descriptive and not adjusted for policy search","no-bet reference retained; no promise of reaching target"]}
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
