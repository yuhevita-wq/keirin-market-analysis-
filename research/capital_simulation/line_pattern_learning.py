"""Phase 13: direct masked five-class line-podium modeling.
All training and model/threshold choice use observed outcome classes or
proper probability scores, never realized payout or profit.
Fixed phase7 tickets; evaluate realized money only after freezing all masks.
Research only; no real bets, no production change.
"""
from parimutuel import load,join,fit,predict
from outcome_learning import structural,financial,soft
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from pathlib import Path
from collections import defaultdict
import json,numpy as np
OUT=Path("capital-line-pattern-results")
CLASSES=("all_same","same_12","same_13","same_23","all_different")
CODES=np.array([7,1,2,4,0])
FRACS=(1.,.75,.50,.25,.10)
def distribution(p,c):
    return np.bincount(c,weights=p,minlength=5)
def encode(f,cx):
    keys,price,q,paid,y,O,A=f
    code=(A[:,54]+2*A[:,55]+4*A[:,56]).astype(int)
    c=np.full(len(code),-1,int)
    for j,k in enumerate(CODES):c[code==k]=j
    if (c<0).any():raise RuntimeError("invalid line partition")
    x=structural(f).astype(float)
    # Per-class summaries of the possible podiums, their roles, and pair
    # interactions. Uniform summaries are independent of market.
    u=np.bincount(c,minlength=5)/len(c)
    qm=distribution(q,c);valid=u>0
    F=[];G=[]
    for j in range(5):
        sel=c==j
        if not sel.any():
            F.append(None);G.append(None);continue
        z=x[sel];w=q[sel]/qm[j]
        mean=z.mean(axis=0)
        # All feasible outcomes participate; no observed outcome in features.
        a=np.r_[mean,z.std(axis=0),z.min(axis=0),z.max(axis=0),cx,
            np.log(u[j]),u[j],np.eye(5)[j],
            np.outer(np.eye(5)[j],cx).ravel()]
        b=np.r_[a,w@z,np.log(qm[j]),qm[j],np.log(qm[j]/u[j]),
            (w@z)-mean,np.max(q[sel])/qm[j],
            -np.sum(w*np.log(np.maximum(w,1e-15)))]
        F.append(a);G.append(b)
    def fill(lst):
        d=len(next(v for v in lst if v is not None))
        return np.stack([v if v is not None else np.zeros(d) for v in lst]).astype(np.float32)
    return c,u,qm,valid,fill(F),fill(G)
def prepare(rows,base):
    out=[]
    for day,dt,rid,cx,fs in rows:
        f=fs[0];keys,price,q,paid,y,O,A=f
        c,u,qm,valid,F,G=encode(f,cx)
        p=predict(f,"3連単","combined",base)
        m=predict(f,"3連単","market",base)
        ix=np.argsort(-(p*price),kind="stable")[:4]
        pc=distribution(p,c);mc=distribution(m,c)
        # For evaluation, reweight class totals while retaining conditional
        # phase7 ordering. Only four ticket probabilities are needed.
        cond=p[ix]/np.maximum(pc[c[ix]],1e-15)
        out.append(dict(day=day,time=dt,rid=rid,keys=tuple(keys[k] for k in ix),
            y=int(c[y]),hit=int(y in ix),u=u,q=qm,valid=valid,F=F,G=G,
            p=pc,m=mc,cp=c[ix],cond=cond,ph=float(p[ix].sum()),
            mh=float(m[ix].sum()),paid=int(paid[ix].sum())))
    return sorted(out,key=lambda r:(r["day"],r["time"],r["rid"]))
def stack(rs,key,offset):
    X=np.stack([r[key] for r in rs]);valid=np.stack([r["valid"] for r in rs])
    prior=np.stack([r[offset] for r in rs])
    y=np.array([r["y"] for r in rs])
    return X,valid,prior,y
def model_fit(rs,key,offset,reg):
    X,valid,prior,y=stack(rs,key,offset)
    mu=X[valid].mean(axis=0);sd=np.maximum(X[valid].std(axis=0),.05)
    Z=np.clip((X-mu)/sd,-6,6).astype(np.float32)
    lp=np.where(valid,np.log(np.maximum(prior,1e-30)),-1e30)
    n=len(y);ii=np.arange(n)
    def loss(w):
        p=soft(lp+Z@w)
        l=-np.log(np.maximum(p[ii,y],1e-30)).mean()+reg*(w@w)
        grad=(np.einsum("nt,ntd->d",p,Z)-Z[ii,y].sum(axis=0))/n+2*reg*w
        return float(l),grad
    opt=minimize(loss,np.zeros(Z.shape[-1]),jac=True,method="L-BFGS-B",options={"maxiter":100,"ftol":1e-8})
    if not np.isfinite(opt.fun):raise RuntimeError("invalid model")
    print("LINE_FIT",key,offset,reg,len(rs),bool(opt.success),flush=True)
    return key,offset,mu,sd,opt.x
def model_predict(rs,model):
    key,offset,mu,sd,w=model
    X,valid,prior,y=stack(rs,key,offset)
    return soft(np.where(valid,np.log(np.maximum(prior,1e-30)),-1e30)+np.clip((X-mu)/sd,-6,6)@w)
def logloss(p,y):
    return -np.log(np.maximum(p[np.arange(len(y)),y],1e-30))
def binary(p,y):
    p=np.clip(p,1e-12,1-1e-12)
    return -(y*np.log(p)+(1-y)*np.log(1-p))
def prob_report(rs,p):
    y=np.array([r["y"] for r in rs]);one=np.eye(5)[y]
    h=np.array([r["hit"] for r in rs])
    ph=np.array([np.sum(z[r["cp"]]*r["cond"]) for r,z in zip(rs,p)])
    detail={}
    for j,name in enumerate(CLASSES):
        detail[name]={"actual_count":int(one[:,j].sum()),"actual_rate":float(one[:,j].mean()),
            "predicted_rate":float(p[:,j].mean()),"brier":float(np.mean((p[:,j]-one[:,j])**2)),
            "recall":float(np.mean(p.argmax(axis=1)[y==j]==j)) if (y==j).any() else None}
    return dict(races=len(y),logloss=float(logloss(p,y).mean()),brier=float(np.mean(np.sum((p-one)**2,axis=1))),
        accuracy=float(np.mean(p.argmax(axis=1)==y)),classes=detail,
        fixed_portfolio_logloss=float(binary(ph,h).mean()),fixed_portfolio_predicted_hit=float(ph.mean()),
        fixed_portfolio_actual_hit=float(h.mean()))
def meta_features(rs,ps):
    out=[]
    for i,r in enumerate(rs):
        # Use structural summaries and prediction disagreement; no payout.
        u=r["valid"];z=r["F"][u];g=r["G"][u]
        probs=[ps[k][i] for k in ("direct_structure","direct_market","market","combined")]
        out.append(np.r_[z.mean(axis=0),z.std(axis=0),g.mean(axis=0)[-4:],
            *probs,probs[1]-probs[2],probs[0]-probs[2],probs[3]-probs[2],
            [np.sum(x*x) for x in probs],r["ph"],r["mh"]])
    return np.stack(out)
def predictions(rs,sm,mm):
    return {"raw_market":np.stack([r["q"] for r in rs]),
            "market":np.stack([r["m"] for r in rs]),
            "combined":np.stack([r["p"] for r in rs]),
            "direct_structure":model_predict(rs,sm),"direct_market":model_predict(rs,mm)}
def meta_targets(rs,ps):
    y=np.array([r["y"] for r in rs]);h=np.array([r["hit"] for r in rs])
    direct=ps["direct_market"];market=ps["market"];combined=ps["combined"]
    pp=np.array([np.sum(z[r["cp"]]*r["cond"]) for r,z in zip(rs,direct)])
    ph=np.array([r["ph"] for r in rs]);mh=np.array([r["mh"] for r in rs])
    return np.column_stack([logloss(market,y)-logloss(direct,y),
        logloss(market,y)-logloss(combined,y),
        binary(mh,h)-binary(pp,h),binary(mh,h)-binary(ph,h)])
def meta_fit(X,Y):
    mu=X.mean(axis=0);sd=np.maximum(X.std(axis=0),.05);Z=np.clip((X-mu)/sd,-6,6)
    models={}
    for j,name in enumerate(("direct_line","combined_line","direct_portfolio","original_portfolio")):
        models[name+"_ridge"]=Ridge(alpha=3000).fit(Z,Y[:,j])
        models[name+"_tree"]=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=4,min_samples_leaf=150,
            l2_regularization=30,learning_rate=.05,random_state=13).fit(Z,Y[:,j])
    return models,mu,sd
def meta_score(X,model):
    models,mu,sd=model;Z=np.clip((X-mu)/sd,-6,6)
    return {k:m.predict(Z) for k,m in models.items()}
def skill(rs,y,mask):
    if not mask.any():return {"races":0}
    z=y[mask];days=defaultdict(lambda:[np.zeros(y.shape[1]),0])
    for r,row in zip((r for r,b in zip(rs,mask) if b),z):
        a=days[r["day"]];a[0]+=row;a[1]+=1
    mean=z.mean(axis=0)
    err=np.stack([s-mean*n for s,n in days.values()])
    low=mean-1.96*np.sqrt(len(err)*err.var(axis=0,ddof=1))/len(z) if len(err)>1 else np.full(len(mean),-1e30)
    return {"races":len(z),"mean":mean.tolist(),"lower":low.tolist()}
def main():
    OUT.mkdir(exist_ok=True);raw,ca,cov=load();rows,audit=join(raw);del raw
    a=[r for r in rows if r[0]<"2025-07-01"]
    g=[r for r in rows if "2025-07-01"<=r[0]<"2025-10-01"]
    v=[r for r in rows if "2025-10-01"<=r[0]<"2026-01-01"]
    t=[r for r in rows if "2026-01-01"<=r[0]<"2026-07-01"]
    print("LINE_SPLITS",list(map(len,(a,g,v,t))),flush=True)
    base=fit(a)
    ar=prepare(a,base);gr=prepare(g,base);vr=prepare(v,base);tr=prepare(t,base)
    del rows,a,g,v,t
    # July is for direct-model selection only; Aug-Sep for meta training.
    july=[r for r in gr if r["day"]<"2025-08-01"]
    later=[r for r in gr if r["day"]>="2025-08-01"]
    selected={};trials={}
    for key,offset in (("F","u"),("G","q")):
        candidates=[]
        for reg in (.01,.1,1.):
            model=model_fit(ar,key,offset,reg)
            z=model_predict(july,model);y=np.array([r["y"] for r in july])
            candidates.append((float(logloss(z,y).mean()),reg,model))
        best=min(candidates,key=lambda x:x[0])
        selected[key]=best[2];trials[key]={"chosen":best[1],"july":[[x[1],x[0]] for x in candidates]}
    print("LINE_MODEL_CHOICE",json.dumps(trials),flush=True)
    del ar,july,gr
    sm,mm=selected["F"],selected["G"]
    gp=predictions(later,sm,mm);vp=predictions(vr,sm,mm);tp=predictions(tr,sm,mm)
    meta=meta_fit(meta_features(later,gp),meta_targets(later,gp));del later,gp
    vs=meta_score(meta_features(vr,vp),meta);ts=meta_score(meta_features(tr,tp),meta)
    vy=meta_targets(vr,vp);ty=meta_targets(tr,tp)
    grid=[]
    for name,s in vs.items():
        for f in FRACS:
            cut=float(np.quantile(s,1-f)) if f<1 else -1e30
            mask=s>=cut
            if mask.sum()<300:continue
            counts=[sum(b and r["day"].startswith(m) for r,b in zip(vr,mask)) for m in ("2025-10","2025-11","2025-12")]
            if min(counts)<50:continue
            grid.append({"model":name,"fraction":f,"cut":cut,"quality":skill(vr,vy,mask)})
    # Predeclare separate objectives: line classification and fixed-ticket
    # probability. Neither uses payout or monetary ranking.
    picks={}
    for name,j in (("line_skill",0),("portfolio_skill",2)):
        picks[name]=max(grid,key=lambda x:(x["quality"]["lower"][j],x["quality"]["mean"][j],x["quality"]["races"]))
    print("LINE_SELECTOR_CHOICE",json.dumps(picks),flush=True)
    masks={}
    reports={}
    for label,rs,ps,ss,yy in (("2025_Q4",vr,vp,vs,vy),("2026_H1",tr,tp,ts,ty)):
        mask={"all":np.ones(len(rs),bool)}
        for k,p in picks.items():mask[k]=ss[p["model"]]>=p["cut"]
        masks[label]=mask
        reports[label]={"probabilities":{k:prob_report(rs,z) for k,z in ps.items()},
            "selectors":{k:skill(rs,yy,b) for k,b in mask.items()}}
        print("LINE_PROBABILITY",label,json.dumps(reports[label]["probabilities"],ensure_ascii=False),flush=True)
        print("LINE_SKILL",label,json.dumps(reports[label]["selectors"]),flush=True)
    # All fitting and policy choice finished before monetary audit.
    for label,rs in (("2025_Q4",vr),("2026_H1",tr)):
        reports[label]["financial"]={}
        for k,b in masks[label].items():
            r=financial(rs,b);reports[label]["financial"][k]=r
            print("LINE_FINANCIAL",label,k,json.dumps(r,ensure_ascii=False),flush=True)
    ref=reports["2026_H1"]["financial"]["all"]
    if (ref["races"],ref["stake"],ref["payout"])!=(9517,3806800,3462960):
        raise RuntimeError("phase7 portfolio drift")
    payload=dict(status="COMPLETE",research_only=True,real_wagers=False,capital_target=None,
        payout_only_final_audit=True,classes=CLASSES,model_trials=trials,selectors=picks,
        selector_grid=grid,reports=reports,audit=audit,
        limitations=["same-line podium relation is not observed racing tactics or causal effect",
            "fixed phase7 portfolios use final quote ranking; quote timestamps not verified preclose",
            "2026 H1 repeatedly inspected; no pristine holdout",
            "class prior masks impossible patterns; no unseen class probability",
            "model selection on July log loss, Aug-Sep meta fit, Q4 threshold choice",
            "coverage and minimum counts are predeclared experiment choices",
            "conditional ticket probabilities retain phase7 within-class distribution",
            "proper-score gains need not imply positive return; no production changes"])
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
