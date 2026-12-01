"""Phase 9: equal-cost historical attribution of four-ticket allocations.
No capital target, bankroll simulation, stakes recommendation, or deployment.
Freeze phase 7 exactly; compare returns and realized drawdowns on all same races.
"""
from ticket_allocation import *
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
OUT=Path("capital-allocation-roi-results")
# Use only totals divisible by four for unambiguous equal-stake controls.
TOTALS=(800,1200)
def feature_rows(rs):
    result=[]
    for r in rs:
        z=r["features"];p=r["original"][:4];q=r["price"];ev=p*q
        a=np.column_stack([z,ev,np.log(q)-np.log(q).mean(),ev-ev.mean(),
            p-p.mean(),np.eye(4),np.full(4,p.sum()),np.full(4,np.std(ev))])
        result.append(a)
    return np.stack(result)
def fit_returns(rs):
    X=feature_rows(rs);y=np.stack([r["pay"] for r in rs])/100.
    # Learn within-race relative realized return; common race return cancels
    # exactly when total stake and ticket set are fixed.
    z=X-X.mean(axis=1,keepdims=True);t=y-y.mean(axis=1,keepdims=True)
    f=z.reshape(-1,z.shape[-1]);target=t.ravel()
    sd=np.maximum(f.std(axis=0),.1);f=f/sd
    models={}
    for alpha in (100.,1000.,10000.):
        models["ridge"+str(int(alpha))]=Ridge(alpha=alpha,fit_intercept=False).fit(f,target)
    for leaves in (4,8):
        models["tree"+str(leaves)]=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=leaves,
            min_samples_leaf=150,l2_regularization=30,learning_rate=.05,random_state=2026).fit(f,target)
    print("ROI_ALLOC_FIT",len(rs),len(f),flush=True)
    return models,sd
def scores(rs,models,sd):
    X=feature_rows(rs);z=(X-X.mean(axis=1,keepdims=True))/sd
    f=z.reshape(-1,z.shape[-1])
    out={}
    for k,m in models.items():
        p=m.predict(f).reshape(-1,4);out[k]=p-p.mean(axis=1,keepdims=True)
    return out
def choices(rs,budget,pred):
    # Fixed mixes and regularized learned relative-return policies; no
    # threshold tuned on test data, no new ticket selection.
    P=compositions(budget//100);base=budget//400
    out={"balanced":np.full((len(rs),4),base,int)}
    for i in range(4):
        v=np.ones(4,int);v[i]+=budget//100-4
        out["rank_"+str(i+1)]=np.tile(v,(len(rs),1))
    for k,z in pred.items():
        for penalty in (.25,1.,4.):
            value=z@P.T-penalty*np.sum((P-base)**2,axis=1)[None,:]
            out[k+"_reg"+str(penalty)]=P[np.argmax(value,axis=1)]
    return out
def risk(rs,budget,paid):
    net=paid.astype(np.int64)-budget
    cumulative=np.r_[0,np.cumsum(net)]
    peaks=np.maximum.accumulate(cumulative);draw=peaks-cumulative
    j=int(np.argmax(draw));i=int(np.argmax(cumulative[:j+1]))
    days=defaultdict(int)
    for r,v in zip(rs,net):days[r["day"]]+=int(v)
    dkeys=sorted(days);dpath=np.r_[0,np.cumsum([days[d] for d in dkeys])]
    dd=np.maximum.accumulate(dpath)-dpath
    # Accounting paths only: no assumed opening bankroll, all races included.
    run=longest=0
    for v in paid:
        run=run+1 if v==0 else 0;longest=max(longest,run)
    return dict(max_drawdown_yen=int(draw[j]),max_drawdown_race_units=float(draw[j]/budget),
        drawdown_start=rs[i-1]["day"] if i else "START",
        drawdown_end=rs[j-1]["day"] if j else "START",
        max_daily_settled_drawdown_yen=int(dd.max()),
        max_cumulative_deficit_yen=int(max(0,-cumulative.min())),
        worst_day_yen=int(min(0,min(days.values()))),
        worst_race_yen=int(min(0,net.min())),longest_zero_payout_streak=longest,
        peak_cumulative_profit_yen=int(cumulative.max()))
def main():
    OUT.mkdir(exist_ok=True)
    raw,ca,cov=load();rows,audit=join(raw);del raw
    fitrows=[r for r in rows if r[0]<"2025-07-01"]
    gate=[r for r in rows if "2025-07-01"<=r[0]<"2025-10-01"]
    val=[r for r in rows if "2025-10-01"<=r[0]<"2026-01-01"]
    test=[r for r in rows if "2026-01-01"<=r[0]<"2026-07-01"]
    models=fit(fitrows)
    ex,_,_=examples(gate,models,"gate_fit");gates=train_gate(ex);del ex
    ex,_,_=examples(val,models,"allocation_validation");vr=[r for r in scored(ex,gates)[KEY] if r[0]>=CUTOFF];del ex
    ex,_,_=examples(test,models,"allocation_test");tr=[r for r in scored(ex,gates)[KEY] if r[0]>=CUTOFF];del ex
    vm=flat(vr);tm=flat(tr)
    replay=(vm["races"],vm["stake"],vm["payout"],tm["races"],tm["stake"],tm["payout"])
    print("ROI_ALLOC_REPLAY",replay,flush=True)
    if replay!=EXPECTED:raise RuntimeError("phase 7 reproduction mismatch")
    cal=prepared(gate,models);vv=prepared(val,models,{r[3]:r for r in vr});tt=prepared(test,models,{r[3]:r for r in tr})
    if len(vv)!=len(vr) or len(tt)!=len(tr):raise RuntimeError("selection mismatch")
    del rows,fitrows,gate,val,test,vr,tr
    mod,sd=fit_returns(cal);del cal
    vp=scores(vv,mod,sd);tp=scores(tt,mod,sd)
    result={}
    for budget in (400,*TOTALS):
        V=choices(vv,budget,vp);T=choices(tt,budget,tp)
        b0=realized(vv,budget,V["balanced"]);b1=realized(tt,budget,T["balanced"])
        def report(rs,a,baseline):
            p=realized(rs,budget,a)
            m=metrics(rs,budget,a,p,baseline);m.update(risk(rs,budget,p))
            return m
        v={k:report(vv,a,b0) for k,a in V.items()}
        # ROI is the primary selection objective; drawdown is reported,
        # not substituted for ROI. Freeze before looking at test.
        candidate=max(v,key=lambda k:(v[k]["roi"],-v[k]["max_drawdown_yen"],k=="balanced"))
        t={k:report(tt,a,b1) for k,a in T.items()}
        result[str(budget)]={"validation_choice":candidate,"validation":v,"test_all_frozen_diagnostics":t}
        print("ROI_ALLOC_RESULT",budget,json.dumps({"selected":candidate,"validation_selected":v[candidate],"validation_balanced":v["balanced"],
            "test_selected":t[candidate],"test_balanced":t["balanced"]},ensure_ascii=False),flush=True)
    payload={"status":"COMPLETE","research_only":True,"real_wagers":False,"capital_target":None,"frozen_phase7":KEY,"replay_exact":True,
      "validation_races":len(vv),"test_races":len(tt),"results":result,"limitations":["2026 H1 previously inspected","final quotes only, no live feasibility","all-race accounting paths not bankroll simulation","race-order drawdown uses scheduled time, daily settled measure separately","validation searches multiple policies, descriptive uncertainty unadjusted","fit uses all original four-ticket sets July-Sep, including races not selected by later gate","fixed total budgets are experiment assumptions, no recommendation"]}
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
