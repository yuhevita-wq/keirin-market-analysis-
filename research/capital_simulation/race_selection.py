"""Phase 10: retrospective additional race-selection attribution.
Exact phase 7 portfolios, 4 x 100 yen. No target, real wagers, or production changes.
The existing gate is kept fixed; only a second-stage filter is evaluated.
2025 July-Sep trains independent return models; Oct-Dec selects rules;
2026 H1 is a frozen, reused diagnostic (not a fresh holdout).
"""
from parimutuel import load,join,fit,examples,train_gate,scored,predict
from ticket_allocation import EXPECTED,KEY,CUTOFF
from allocation_roi import risk
from race_gate import flat
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from pathlib import Path
from collections import defaultdict
import json,math
import numpy as np
OUT=Path("capital-race-selection-results")
FRACS=(1.,.8,.6,.4,.3,.2,.1,.05,.02)
COST=400
def records(rows,model,ex):
    by={r[2]:r for r in ex}
    out=[]
    for day,dt,rid,cx,fs in rows:
        e=by[rid];f=fs[0];keys,price,q,y,i,O,A=f
        p=predict(f,"3連単","combined",model)
        pm=predict(f,"3連単","market",model)
        ix=np.argsort(-(p*price),kind="stable")[:4]
        if tuple(keys[j] for j in ix)!=e[6] or int(y[ix].sum())!=e[5]:raise RuntimeError("portfolio mismatch")
        # Preserve individual tickets and field information, market discrepancy,
        # combined-odds implied cost, concentration and dispersion of price.
        # Actual outcome/payout is used only as the supervised target.
        pr=price[ix];pp=p[ix];qq=q[ix];mm=pm[ix]
        v=np.r_[e[8],np.log(pr),pp,qq,mm,pp*pr,mm*pr,
            np.log(pp/qq),np.log(pp/mm),1/np.sum(1/pr),
            np.log(pr.max()/pr.min()),pp.sum(),qq.sum(),mm.sum(),
            np.sum((pp-qq)*pr),np.sum((pp-mm)*pr),
            A[ix].reshape(-1)]
        out.append((day,dt,rid,int(y[ix].sum()),float(e[7]),v))
    return sorted(out,key=lambda r:r[:3])
def data(rs):return np.stack([r[5] for r in rs]),np.array([r[3]/COST for r in rs]),np.array([r[4] for r in rs])
def train(rs):
    X,y,ev=data(rs)
    mu=X.mean(axis=0);sd=np.maximum(X.std(axis=0),.01)
    Z=np.clip((X-mu)/sd,-8,8)
    models={}
    for alpha in (1000.,10000.):
        m=Ridge(alpha=alpha).fit(Z,y-ev)
        models["ridge_residual_"+str(int(alpha))]=("residual",m)
    for leaf in (4,8,16):
        pars=dict(max_iter=100,max_leaf_nodes=leaf,min_samples_leaf=150,l2_regularization=30,learning_rate=.05,random_state=19)
        m=HistGradientBoostingRegressor(**pars).fit(Z,y-ev)
        models["tree_residual_"+str(leaf)]=("residual",m)
        # Hurdle model: expected actual payout = probability of hit x
        # conditional payout. Fit separately; no outcome information at scoring.
        hit=y>0
        if hit.sum()>300:
            h=HistGradientBoostingClassifier(**pars).fit(Z,hit)
            # Raw conditional return, not log-transformed.
            p=HistGradientBoostingRegressor(**{**pars,"min_samples_leaf":60}).fit(Z[hit],y[hit])
            models["hurdle_"+str(leaf)]=("hurdle",(h,p))
    print("SELECT_FIT",len(rs),int((y>0).sum()),list(models),flush=True)
    return models,mu,sd
def score(rs,trained):
    models,mu,sd=trained;X,y,ev=data(rs);Z=np.clip((X-mu)/sd,-8,8)
    out={"original_ev":ev}
    for k,(typ,m) in models.items():
        if typ=="residual":out[k]=ev+m.predict(Z)
        else:out[k]=m[0].predict_proba(Z)[:,1]*np.maximum(0,m[1].predict(Z))
    # Average of independent model families; no weights tuned on test.
    out["ensemble"]=np.mean([v for k,v in out.items() if k!="original_ev"],axis=0)
    return out
def result(rs,mask):
    sel=[r for r,ok in zip(rs,mask) if ok]
    if not sel:return dict(races=0,stake=0,payout=0,net=0,roi=None,max_drawdown_yen=0,max_cumulative_deficit_yen=0)
    vals=np.array([r[3] for r in sel],dtype=np.int64)
    ledger=[(0.,r[0],r[1],r[2],"3連単",4,r[3],"free",()) for r in sel]
    f=flat(ledger);f["net"]=f["payout"]-f["stake"]
    f.update(risk([{"day":r[0]} for r in sel],COST,vals))
    f["selection_fraction"]=len(sel)/len(rs)
    return f
def paired(rs,mask,reference):
    # Report change in net profit at fixed exposure per selected race,
    # plus daily-cluster uncertainty of selected ROI from flat().
    base=result(rs,reference);a=result(rs,mask)
    a["delta_roi_vs_phase7"]=None if a["roi"] is None else a["roi"]-base["roi"]
    a["delta_net_vs_phase7"]=a["net"]-base["net"]
    return a
def main():
    OUT.mkdir(exist_ok=True)
    raw,ca,cov=load();rows,audit=join(raw);del raw
    fitrows=[r for r in rows if r[0]<"2025-07-01"]
    gate=[r for r in rows if "2025-07-01"<=r[0]<"2025-10-01"]
    val=[r for r in rows if "2025-10-01"<=r[0]<"2026-01-01"]
    test=[r for r in rows if "2026-01-01"<=r[0]<"2026-07-01"]
    model=fit(fitrows);ek=KEY[:3]
    eg,_,_=examples(gate,model,"selector_fit");gates=train_gate(eg)
    ev,_,_=examples(val,model,"selector_validation");et,_,_=examples(test,model,"selector_test")
    vg=scored(ev,gates)[KEY];tg=scored(et,gates)[KEY]
    vm=flat([r for r in vg if r[0]>=CUTOFF]);tm=flat([r for r in tg if r[0]>=CUTOFF])
    replay=(vm["races"],vm["stake"],vm["payout"],tm["races"],tm["stake"],tm["payout"])
    print("SELECT_REPLAY",replay,flush=True)
    if replay!=EXPECTED:raise RuntimeError("phase 7 reproduction mismatch")
    gr=records(gate,model,eg[ek]);vr=records(val,model,ev[ek]);tr=records(test,model,et[ek])
    del rows,eg,ev,et,gate,val,test
    vmap={r[3]:r[0] for r in vg};tmap={r[3]:r[0] for r in tg}
    vb=np.array([vmap[r[2]]>=CUTOFF for r in vr]);tb=np.array([tmap[r[2]]>=CUTOFF for r in tr])
    trained=train(gr);del gr
    vs=score(vr,trained);ts=score(tr,trained)
    vs["phase7_score"]=np.array([vmap[r[2]] for r in vr])
    ts["phase7_score"]=np.array([tmap[r[2]] for r in tr])
    vbase=result(vr,vb);tbase=result(tr,tb)
    print("SELECT_BASE",json.dumps({"validation":vbase,"test":tbase},ensure_ascii=False),flush=True)
    grid=[]
    for name,ss in vs.items():
        for frac in FRACS:
            # Only compare stricter subgroups of the original gate, never
            # change the four tickets or introduce excluded races.
            cut=float(np.quantile(ss[vb],1-frac)) if frac<1 else -1e30
            mask=vb&(ss>=cut);a=paired(vr,mask,vb)
            months=a.get("months",{})
            if len(months)!=3 or min(m["races"] for m in months.values())<20:continue
            a["worst_month_roi"]=min(m["roi"] for m in months.values())
            a["positive_months"]=sum(m["roi"]>1 for m in months.values())
            grid.append(dict(model=name,fraction=frac,cut=cut,validation=a))
    if not grid:raise RuntimeError("no validation candidates")
    # Predefine two diagnostic choices. Stability primary: lower bound,
    # then worst month. Profit-only comparator helps expose overfitting.
    stable=max(grid,key=lambda x:(x["validation"]["roi_lower"],x["validation"]["worst_month_roi"],x["validation"]["races"]))
    profit=max(grid,key=lambda x:(x["validation"]["roi"],x["validation"]["races"]))
    # Do not classify a model as validated unless positive lower bound AND
    # all three chronological validation months positive. No-bet stays available.
    valid=[x for x in grid if x["validation"]["roi_lower"]>1 and x["validation"]["positive_months"]==3]
    approved=max(valid,key=lambda x:x["validation"]["roi_lower"]) if valid else None
    out={}
    for label,p in (("stability_diagnostic",stable),("roi_diagnostic",profit),("validated",approved)):
        if p is None:
            out[label]={"status":"NO_VALIDATED_RULE"};continue
        mask=tb&(ts[p["model"]]>=p["cut"])
        out[label]={"frozen_selection":p,"test":paired(tr,mask,tb)}
        print("SELECT_RESULT",label,json.dumps(out[label],ensure_ascii=False),flush=True)
    diagnostics=[{**p,"test":paired(tr,tb&(ts[p["model"]]>=p["cut"]),tb)} for p in grid]
    payload=dict(status="COMPLETE",research_only=True,real_wagers=False,
        exact_phase7_replay=True,capital_target=None,ticket_cost=100,race_cost=COST,
        validation_base=vbase,test_base=tbase,selected=out,frozen_grid_diagnostic=diagnostics,
        limitations=["2026 H1 previously examined; no pristine holdout",
            "final odds only; no executable preclose evidence",
            "phase7 gate is fixed; new model trained independently on all July-Sep portfolios without in-sample gate scores",
            "20 races per validation month is an experiment constraint, not proof of adequate statistical power",
            "daily clustered lower bound descriptive, not multiplicity adjusted",
            "all selected races accounting path; no assumed bankroll or target",
            "no guarantee of profit, no production changes"])
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
