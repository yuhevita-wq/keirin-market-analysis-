"""Phase 14: independent binary specialists for podium line events.
No payout amounts in model fitting, thresholds or selectors. Research only.
Compare five event specialists separately, including ranking and calibration;
also predict each specific line's zero-podium and three-podium outcomes.
Fixed phase7 four-ticket portfolio; no monetary tuning or deployment.
"""
from parimutuel import load,join,fit,predict
from line_pattern_learning import prepare,CLASSES,binary,skill,prob_report
from outcome_learning import financial
from reach_policy import riders
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score,balanced_accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from scipy.special import expit,logit
from scipy.optimize import minimize
from pathlib import Path
import json,numpy as np
OUT=Path("capital-line-specialists-results")
FRACS=(1.,.75,.5,.25,.1)
def arrays(rs,j,kind):
    valid=np.array([r["valid"][j] for r in rs],bool)
    y=np.array([r["y"]==j for r in rs],int)
    key,prior=("F","u") if kind=="structure" else ("G","q")
    X=np.stack([r[key][j] for r in rs])
    p=np.array([r[prior][j] for r in rs])
    if np.any(y[~valid]):raise RuntimeError("impossible event")
    return X,p,y,valid
def offset_fit(X,p,y,valid,reg):
    X=X[valid].astype(float);p=p[valid];y=y[valid]
    mu=X.mean(axis=0);sd=np.maximum(X.std(axis=0),.05)
    Z=np.column_stack([np.ones(len(y)),np.clip((X-mu)/sd,-6,6)])
    lp=logit(np.clip(p,1e-8,1-1e-8))
    def obj(w):
        s=lp+Z@w
        l=np.mean(np.logaddexp(0,s)-y*s)+reg*np.dot(w,w)
        return float(l),Z.T@(expit(s)-y)/len(y)+2*reg*w
    opt=minimize(obj,np.zeros(Z.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":150,"ftol":1e-9})
    if not np.isfinite(opt.fun):raise RuntimeError("nonfinite binary fit")
    return mu,sd,opt.x,bool(opt.success)
def offset_predict(X,p,valid,model):
    mu,sd,w,_=model
    Z=np.column_stack([np.ones(len(p)),np.clip((X-mu)/sd,-6,6)])
    out=expit(logit(np.clip(p,1e-8,1-1e-8))+Z@w)
    # A class with no possible combinations is exactly zero; one feasible
    # class is exactly one, regardless of classifier.
    return np.where(~valid,0.,np.where(p>=1-1e-12,1.,out))
def tree_fit(X,p,y,valid):
    Z=np.column_stack([X,logit(np.clip(p,1e-8,1-1e-8))])
    return HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=100,
        l2_regularization=20,learning_rate=.05,random_state=14).fit(Z[valid],y[valid])
def tree_predict(X,p,valid,m):
    z=np.column_stack([X,logit(np.clip(p,1e-8,1-1e-8))])
    return np.where(~valid,0.,np.where(p>=1-1e-12,1.,m.predict_proba(z)[:,1]))
def threshold(y,p):
    # Compare equal sensitivity/specificity operating points, without
    # forcing probabilities or using payouts. Freeze July threshold.
    if len(np.unique(y))<2:return .5
    cuts=np.unique(np.r_[np.quantile(p,np.linspace(.05,.95,37)),.5])
    return float(max(cuts,key=lambda c:(balanced_accuracy_score(y,p>=c),c)))
def metrics(y,p,cut,valid):
    a=p>=cut
    yv=y[valid];pv=p[valid]
    return dict(n=len(y),feasible=int(valid.sum()),positives=int(y.sum()),actual=float(y.mean()),
        predicted=float(p.mean()),logloss=float(binary(p,y).mean()),brier=float(np.mean((p-y)**2)),
        auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        ap=float(average_precision_score(y,p)) if y.sum()>0 else None,
        feasible_auc=float(roc_auc_score(yv,pv)) if len(np.unique(yv))==2 else None,
        feasible_ap=float(average_precision_score(yv,pv)) if yv.sum()>0 else None,
        cut=cut,precision=float(precision_score(y,a,zero_division=0)),recall=float(recall_score(y,a,zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(y,a)),
        predicted_positive=int(a.sum()))
def fit_candidates(train,dev,kind):
    X,p,y,valid=train;U,q,z,ok=dev
    candidates=[]
    for reg in (.01,.1,1.):
        m=offset_fit(X,p,y,valid,reg)
        pr=offset_predict(U,q,ok,m)
        candidates.append((float(binary(pr,z).mean()),"offset_"+str(reg),m,pr,m[3]))
    m=tree_fit(X,p,y,valid);pr=tree_predict(U,q,ok,m)
    candidates.append((float(binary(pr,z).mean()),"tree",m,pr,True))
    # Non-converged candidates remain recorded but are not selected.
    best=min((x for x in candidates if x[4]),key=lambda x:x[0])
    return best,[[x[1],x[0],x[4]] for x in candidates]
def apply(a,best):
    X,p,y,valid=a
    return tree_predict(X,p,valid,best[2]) if best[1]=="tree" else offset_predict(X,p,valid,best[2])
def specific_lines(rows,cards):
    out=[]
    for day,dt,rid,cx,fs in rows:
        card=cards[rid];cars,v,lines=card
        R,g,names=riders(card);idx={c:i for i,c in enumerate(cars)}
        f=fs[0];keys,price,q,paid,y,O,A=f
        kk=np.array([[idx[c] for c in k] for k in keys])
        for j,l in enumerate(lines):
            ids=np.array([idx[c] for c in l]);other=np.array([i for i in range(len(cars)) if i not in set(ids)])
            count=(g[kk]==j).sum(axis=1)
            freq=np.bincount(count,minlength=4)/len(count)
            market=np.bincount(count,weights=q,minlength=4)
            a=R[ids];b=R[other] if len(other) else a
            # All members and competing riders summarized, with separate
            # leading role and within-line skill dispersion.
            x=np.r_[cx,len(ids),a[0],a.mean(axis=0),a.std(axis=0),a.min(axis=0),a.max(axis=0),
                b.mean(axis=0),b.max(axis=0),a.mean(axis=0)-b.mean(axis=0),
                freq,market]
            out.append(dict(day=day,rid=rid,X=x,actual=int(count[y]),u=freq,q=market))
    return out
def line_arrays(rs,event):
    X=np.stack([r["X"] for r in rs]);p=np.array([r["q"][event] for r in rs])
    y=np.array([r["actual"]==event for r in rs],int)
    valid=np.array([r["u"][event]>0 for r in rs])
    return X,p,y,valid
def main():
    OUT.mkdir(exist_ok=True);raw,ca,cov=load()
    cards={r[2]:r[3] for r in raw};rows,audit=join(raw);del raw
    blocks=[[r for r in rows if lo<=r[0]<hi] for lo,hi in (
      ("2025-01-01","2025-07-01"),("2025-07-01","2025-08-01"),
      ("2025-08-01","2025-10-01"),("2025-10-01","2026-01-01"),("2026-01-01","2026-07-01"))]
    print("SPECIAL_SPLITS",list(map(len,blocks)),flush=True)
    base=fit(blocks[0])
    # Additional actual line identity tasks: 0 and 3 podium finishers.
    line_blocks=[specific_lines(b,cards) for b in (blocks[0],blocks[1],blocks[3],blocks[4])]
    del cards
    line_report={}
    for event in (0,3):
        aa=[line_arrays(b,event) for b in line_blocks]
        best,trials=fit_candidates(aa[0],aa[1],"line")
        c=threshold(aa[1][2],best[3]);bc=threshold(aa[1][2],aa[1][1])
        res={"chosen":best[1],"trials":trials}
        for label,a in zip(("validation","test"),aa[2:]):
            X,p,y,ok=a;res[label]={"market":metrics(y,p,bc,ok),"specialist":metrics(y,apply(a,best),c,ok)}
        line_report[str(event)]=res
        print("SPECIAL_LINE_OCCUPANCY",event,json.dumps(res),flush=True)
    del line_blocks
    ar,jr,gr,vr,tr=[prepare(b,base) for b in blocks];del rows,blocks
    # Five independently fitted heads, each tuned only by July binary
    # log loss. The financial evaluation cannot choose a head.
    reports={};pred={k:{"structure":np.zeros((len(rs),5)),"market":np.zeros((len(rs),5))}
                       for k,rs in (("gate",gr),("validation",vr),("test",tr))}
    for j,name in enumerate(CLASSES):
        reports[name]={}
        for kind in ("structure","market"):
            train=arrays(ar,j,kind);dev=arrays(jr,j,kind)
            best,trials=fit_candidates(train,dev,kind)
            cut=threshold(dev[2],best[3])
            baseline_cut=threshold(dev[2],np.array([r["m"][j] for r in jr]))
            raw_cut=threshold(dev[2],np.array([r["q"][j] for r in jr]))
            res={"chosen":best[1],"trials":trials,"validation_cut":cut}
            for label,rs in (("gate",gr),("validation",vr),("test",tr)):
                aa=arrays(rs,j,kind);p=apply(aa,best);pred[label][kind][:,j]=p
                if label=="gate":continue
                _,_,y,ok=aa
                res[label]={"specialist":metrics(y,p,cut,ok),
                    "market":metrics(y,np.array([r["m"][j] for r in rs]),baseline_cut,ok),
                    "raw_market":metrics(y,np.array([r["q"][j] for r in rs]),raw_cut,ok)}
            reports[name][kind]=res
            print("SPECIAL_EVENT",name,kind,json.dumps(res),flush=True)
    del ar,jr
    # Independent probabilities may not sum to one; report raw metrics
    # separately and use normalized probabilities for joint evaluation.
    def normalize(p,rs):
        p=p*np.stack([r["valid"] for r in rs]);s=p.sum(axis=1,keepdims=True)
        if (s<=0).any():raise RuntimeError("invalid normalization")
        return p/s
    def joint(label,rs):
        raw=pred[label];p=normalize(raw["market"],rs);s=normalize(raw["structure"],rs)
        old=np.stack([r["p"] for r in rs]);m=np.stack([r["m"] for r in rs])
        return {"independent_market":p,"independent_structure":s,"combined":old,"market":m}
    gp=joint("gate",gr);vp=joint("validation",vr);tp=joint("test",tr)
    def meta_input(rs,p):
        x=[]
        for i,r in enumerate(rs):
            d=p["independent_market"][i];s=p["independent_structure"][i];m=r["m"];o=r["p"]
            x.append(np.r_[r["F"][r["valid"]].mean(axis=0),d,s,m,o,d-m,s-m,o-m,
                r["ph"],r["mh"],np.sum(d[r["cp"]]*r["cond"])])
        return np.stack(x)
    def meta_y(rs,p):
        d=p["independent_market"];y=np.array([r["y"] for r in rs]);h=np.array([r["hit"] for r in rs])
        dp=np.array([np.sum(z[r["cp"]]*r["cond"]) for r,z in zip(rs,d)])
        mp=np.array([r["mh"] for r in rs]);op=np.array([r["ph"] for r in rs])
        return np.column_stack([np.log(np.maximum(d[np.arange(len(y)),y],1e-15))-np.log(np.maximum(p["market"][np.arange(len(y)),y],1e-15)),
            binary(mp,h)-binary(dp,h),binary(mp,h)-binary(op,h)])
    X=meta_input(gr,gp);Y=meta_y(gr,gp);models={}
    for j,name in enumerate(("line","portfolio","original")):
        models[name]=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=4,min_samples_leaf=150,
          l2_regularization=30,learning_rate=.05,random_state=14).fit(X,Y[:,j])
    vs={k:m.predict(meta_input(vr,vp)) for k,m in models.items()}
    ts={k:m.predict(meta_input(tr,tp)) for k,m in models.items()}
    vy=meta_y(vr,vp);ty=meta_y(tr,tp)
    grid=[]
    for k,s in vs.items():
        for frac in FRACS:
            cut=float(np.quantile(s,1-frac)) if frac<1 else -1e30
            mask=s>=cut
            if mask.sum()<300:continue
            if min(sum(b and r["day"].startswith(m) for r,b in zip(vr,mask)) for m in ("2025-10","2025-11","2025-12"))<50:continue
            grid.append(dict(model=k,fraction=frac,cut=cut,quality=skill(vr,vy,mask)))
    picks={k:max(grid,key=lambda x:(x["quality"]["lower"][j],x["quality"]["mean"][j],x["quality"]["races"]))
           for k,j in (("line_skill",0),("portfolio_skill",1))}
    print("SPECIAL_SELECTOR",json.dumps(picks),flush=True)
    final={}
    masks={}
    for label,rs,p,sc,y in (("validation",vr,vp,vs,vy),("test",tr,tp,ts,ty)):
        mm={"all":np.ones(len(rs),bool)}
        for k,b in picks.items():mm[k]=sc[b["model"]]>=b["cut"]
        masks[label]=mm
        final[label]={"joint":{k:prob_report(rs,z) for k,z in p.items()},
                      "skill":{k:skill(rs,y,m) for k,m in mm.items()}}
        print("SPECIAL_JOINT",label,json.dumps(final[label]),flush=True)
    # Payout amounts enter evaluation only, after masks are frozen.
    for label,rs in (("validation",vr),("test",tr)):
        final[label]["financial"]={}
        for k,m in masks[label].items():
            a=financial(rs,m);final[label]["financial"][k]=a
            print("SPECIAL_FINANCIAL",label,k,json.dumps(a),flush=True)
    ref=final["test"]["financial"]["all"]
    if (ref["races"],ref["stake"],ref["payout"])!=(9517,3806800,3462960):raise RuntimeError("reference drift")
    payload=dict(status="COMPLETE",research_only=True,real_wagers=False,payout_only_final_audit=True,
        classes=reports,line_occupancy=line_report,selectors=picks,results=final,audit=audit,
        limitations=["binary specialists are independent fits, not independent real events",
        "zero podium is not proof of on-track collapse; no video or race position traces",
        "line occupancy market features use final odds, not verified executable snapshots",
        "same 2026 H1 already inspected; no pristine holdout",
        "thresholds selected by July balanced accuracy, not probability inflation or returns",
        "binary probability coupling by normalization is heuristic",
        "no causal identification; no production changes; financial metrics are historical accounting only"])
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
