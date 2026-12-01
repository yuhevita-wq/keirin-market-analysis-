"""Phase 12: outcome-only learning and selective prediction.
No payout amounts in any fitting, hyperparameter choice or mask selection.
Final realized payout amounts used solely after all policies are frozen.
Fixed Phase 7 four-ticket construction, but NO old payout-trained race gate.
Research only, final quotes, reused historical diagnostic, no real wagers.
"""
from parimutuel import load,join,fit,predict
from race_gate import flat
from allocation_roi import risk
from collections import defaultdict
from pathlib import Path
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
import json,numpy as np
OUT=Path("capital-outcome-learning-results")
COST=400
FRACS=(1.,.75,.50,.25,.10)
def structural(f):
    a=f[6]
    # Individual abilities, roles, and pair interactions for all orderings.
    z=a.copy().astype(np.float32)
    pairs=[]
    for i,j,k in ((0,1,54),(0,2,55),(1,2,56)):
        x=a[:,18*i:18*i+18];y=a[:,18*j:18*j+18]
        same=a[:,k]
        for c in (0,1,5,6,7,8,9,12,13,14,15,16):
            pairs.extend([x[:,c]-y[:,c],(x[:,c]-y[:,c])*same])
        pairs.extend([same*(x[:,13]+y[:,13]),same*(x[:,13]-y[:,13])])
    return np.column_stack([z,*pairs]).astype(np.float32)
def soft(s):
    s=s-s.max(axis=-1,keepdims=True);p=np.exp(s);return p/p.sum(axis=-1,keepdims=True)
def structure_fit(rs):
    groups=defaultdict(list)
    for r in rs:groups[len(r[4][0][0])].append(r[4][0])
    # Global train-only feature scaling via streaming moments.
    total=0;sumx=None;sum2=None
    for rr in groups.values():
        for f in rr:
            x=structural(f).astype(float)
            s=x.sum(axis=0);s2=(x*x).sum(axis=0)
            sumx=s if sumx is None else sumx+s;sum2=s2 if sum2 is None else sum2+s2
            total+=len(x)
    mu=sumx/total;sd=np.sqrt(np.maximum(sum2/total-mu*mu,.01))
    batches=[]
    for rr in groups.values():
        for start in range(0,len(rr),96):
            ff=rr[start:start+96]
            x=np.stack([np.clip((structural(f)-mu)/sd,-6,6).astype(np.float32) for f in ff])
            batches.append((x,np.array([f[4] for f in ff])))
    n=len(rs)
    def loss(w):
        value=0.;g=np.zeros(len(w))
        for x,y in batches:
            p=soft(x@w);i=np.arange(len(y))
            value-=np.log(np.maximum(p[i,y],1e-30)).sum()
            g+=np.einsum("nt,ntd->d",p,x)-x[i,y].sum(axis=0)
        return float(value/n+.02*(w@w)),g/n+.04*w
    opt=minimize(loss,np.zeros(len(mu)),jac=True,method="L-BFGS-B",options={"maxiter":70,"ftol":1e-8})
    if not np.isfinite(opt.fun):raise RuntimeError("nonfinite structure model")
    print("OUTCOME_STRUCTURE_FIT",n,bool(opt.success),str(opt.message),flush=True)
    return mu,sd,opt.x
def lp(p,i):return float(np.log(max(p[i],1e-15)))
def bern(p,y):
    p=np.clip(p,1e-9,1-1e-9)
    return float(np.log(p if y else 1-p))
def entropy(p):return float(-np.sum(p*np.log(np.maximum(p,1e-15))))
def kl(p,q):return float(np.sum(p*np.log(np.maximum(p,1e-15)/np.maximum(q,1e-15))))
def prepare(rs,models,st):
    mu,sd,w=st;out=[]
    for day,dt,rid,cx,fs in rs:
        f=fs[0];keys,price,q,paid,y,O,A=f
        p=predict(f,"3連単","combined",models)
        m=predict(f,"3連単","market",models)
        a=soft(np.clip((structural(f)-mu)/sd,-6,6)@w)
        # Keep exactly Phase 7's four-ticket generator, not old race gate.
        ix=np.argsort(-(p*price),kind="stable")[:4]
        hit=int(y in ix);ps=float(p[ix].sum());ms=float(m[ix].sum());ss=float(a[ix].sum())
        # Line-podium pattern: the three pairwise same-line indicators.
        pattern=(A[:,54]+2*A[:,55]+4*A[:,56]).astype(int)
        line=[np.bincount(pattern,weights=d,minlength=8) for d in (p,m,a)]
        ly=pattern[y]
        # Outcome-only learning targets, no realized money.
        targets=np.array([lp(p,y)-lp(m,y),bern(ps,hit)-bern(ms,hit),
            lp(line[0],ly)-lp(line[1],ly),lp(a,y)-lp(m,y)])
        X=np.r_[cx, [p.max(),m.max(),a.max(),entropy(p),entropy(m),entropy(a),
              kl(p,m),kl(a,m),kl(p,a),ps,ms,ss,ps-ms,ss-ms,
              np.sum(np.abs(p-m)),np.sum(np.abs(a-m)),
              np.sum(np.abs(line[0]-line[1])),np.sum(np.abs(line[2]-line[1]))],
              p[ix],m[ix],a[ix],np.log(np.maximum(p[ix],1e-15)/np.maximum(m[ix],1e-15)),
              *line,A[ix].mean(axis=0)]
        metrics=np.array([-lp(p,y),-lp(m,y),-lp(a,y),-bern(ps,hit),-bern(ms,hit),
            -lp(line[0],ly),-lp(line[1],ly),-lp(line[2],ly),hit,ps,ms,ss])
        out.append(dict(day=day,time=dt,rid=rid,keys=tuple(keys[j] for j in ix),
            X=X,targets=targets,metrics=metrics,paid=int(paid[ix].sum())))
    return sorted(out,key=lambda r:(r["day"],r["time"],r["rid"]))
def fit_meta(rs):
    X=np.stack([r["X"] for r in rs]);Y=np.stack([r["targets"] for r in rs])
    mu=X.mean(axis=0);sd=np.maximum(X.std(axis=0),.05);Z=np.clip((X-mu)/sd,-6,6)
    models={}
    for j,name in enumerate(("full_skill","portfolio_skill","line_skill","structure_skill")):
        for alpha in (1000.,10000.):
            models[name+"_ridge"+str(int(alpha))]=Ridge(alpha=alpha).fit(Z,Y[:,j])
        models[name+"_tree"]=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=4,min_samples_leaf=200,
            l2_regularization=30,learning_rate=.05,random_state=2026).fit(Z,Y[:,j])
    print("OUTCOME_META_FIT",len(rs),len(models),flush=True)
    return models,mu,sd
def scores(rs,model):
    models,mu,sd=model;X=np.stack([r["X"] for r in rs]);Z=np.clip((X-mu)/sd,-6,6)
    out={k:m.predict(Z) for k,m in models.items()}
    out["portfolio_ensemble"]=np.mean([x for k,x in out.items() if k.startswith("portfolio_skill")],axis=0)
    return out
NAMES=("combined_logloss","market_logloss","structure_logloss","combined_portfolio_logloss",
       "market_portfolio_logloss","combined_line_logloss","market_line_logloss","structure_line_logloss",
       "actual_hit_rate","combined_hit_probability","market_hit_probability","structure_hit_probability")
def quality(rs,mask):
    selected=[r for r,b in zip(rs,mask) if b]
    if not selected:return {"races":0}
    met=np.stack([r["metrics"] for r in selected])
    out=dict(zip(NAMES,met.mean(axis=0).tolist()))
    out["races"]=len(selected);out["fraction"]=len(selected)/len(rs)
    out["portfolio_log_skill"]=out["market_portfolio_logloss"]-out["combined_portfolio_logloss"]
    out["full_log_skill"]=out["market_logloss"]-out["combined_logloss"]
    out["line_log_skill"]=out["market_line_logloss"]-out["combined_line_logloss"]
    # Uncertainty diagnostic on proper-score improvement, NOT on money.
    by=defaultdict(lambda:[0.,0])
    for r in selected:
        b=by[r["day"]];b[0]+=float(r["targets"][1]);b[1]+=1
    err=np.array([s-out["portfolio_log_skill"]*n for s,n in by.values()])
    out["portfolio_skill_lower"]=float(out["portfolio_log_skill"]-1.96*np.sqrt(len(err)*np.var(err,ddof=1))/len(selected)) if len(err)>1 else -1e30
    months=defaultdict(list)
    for r in selected:months[r["day"][:7]].append(float(r["targets"][1]))
    out["months"]={m:{"races":len(x),"portfolio_skill":float(np.mean(x))} for m,x in sorted(months.items())}
    return out
def financial(rs,mask):
    a=[r for r,b in zip(rs,mask) if b]
    if not a:return dict(races=0,stake=0,payout=0,net=0,roi=None,max_drawdown_yen=0)
    led=[(0.,r["day"],r["time"],r["rid"],"3連単",4,r["paid"],"free",r["keys"]) for r in a]
    out=flat(led);out["net"]=out["payout"]-out["stake"]
    out.update(risk(a,COST,np.array([r["paid"] for r in a],np.int64)))
    return out
def main():
    OUT.mkdir(exist_ok=True);raw,ca,cov=load();rows,audit=join(raw);del raw
    a=[r for r in rows if r[0]<"2025-07-01"]
    g=[r for r in rows if "2025-07-01"<=r[0]<"2025-10-01"]
    v=[r for r in rows if "2025-10-01"<=r[0]<"2026-01-01"]
    t=[r for r in rows if "2026-01-01"<=r[0]<"2026-07-01"]
    print("OUTCOME_SPLITS",list(map(len,(a,g,v,t))),flush=True)
    models=fit(a);st=structure_fit(a)
    gr=prepare(g,models,st);vr=prepare(v,models,st);tr=prepare(t,models,st)
    del rows,a,g,v,t
    meta=fit_meta(gr);del gr
    vs=scores(vr,meta);ts=scores(tr,meta)
    grid=[]
    # Thresholds and ranking use only October-December proper scores.
    for name,sc in vs.items():
        for frac in FRACS:
            cut=float(np.quantile(sc,1-frac)) if frac<1 else -1e30
            mask=sc>=cut;q=quality(vr,mask)
            if q["races"]<300 or len(q["months"])!=3 or min(x["races"] for x in q["months"].values())<50:continue
            grid.append({"model":name,"fraction":frac,"cut":cut,"quality":q})
    if not grid:raise RuntimeError("no candidates")
    chosen=max(grid,key=lambda x:(x["quality"]["portfolio_skill_lower"],x["quality"]["portfolio_log_skill"],x["quality"]["races"]))
    print("OUTCOME_CHOICE",json.dumps(chosen,ensure_ascii=False),flush=True)
    masks_v={"all":np.ones(len(vr),bool),"selected":vs[chosen["model"]]>=chosen["cut"]}
    masks_t={"all":np.ones(len(tr),bool),"selected":ts[chosen["model"]]>=chosen["cut"]}
    # First finish and freeze all nonfinancial policy comparisons.
    reports={}
    for label,rs,mm in (("2025_Q4",vr,masks_v),("2026_H1",tr,masks_t)):
        reports[label]={k:{"quality":quality(rs,m)} for k,m in mm.items()}
    # Only now evaluate realized money. No financial feedback into training.
    for label,rs,mm in (("2025_Q4",vr,masks_v),("2026_H1",tr,masks_t)):
        for k,m in mm.items():
            reports[label][k]["financial"]=financial(rs,m)
            print("OUTCOME_RESULT",label,k,json.dumps(reports[label][k],ensure_ascii=False),flush=True)
    # All-race phase7 reference must match the earlier published result.
    ref=reports["2026_H1"]["all"]["financial"]
    if (ref["races"],ref["stake"],ref["payout"])!=(9517,3806800,3462960):
        raise RuntimeError("frozen phase7 four-ticket generator drift")
    payload=dict(status="COMPLETE",research_only=True,real_wagers=False,capital_target=None,
        actual_payout_used_only_in_evaluation=True,old_payout_gate_used=False,
        audit=audit,choice=chosen,validation_quality_grid=grid,reports=reports,
        limitations=["winner tuple is recovered from official settled result keys, not payout amount",
        "fixed phase7 four-ticket ranking uses probability times final quote; no payout-based selector",
        "structure model uses matched races only; same-line podium pattern is not observed race tactics or causal effect",
        "meta labels are noisy single outcomes, proper scoring reduces payout-driven variance but cannot identify true individual race probability",
        "selection candidate coverage fractions and min counts predeclared experimental assumptions",
        "2026 H1 reused and final quotes lack preclose timestamps",
        "no test-time tuning or production changes; positive skill need not imply profit"])
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
