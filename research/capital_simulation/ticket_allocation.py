"""Replacement phase 8: historical within-race allocation audit.

Freeze phase 7's exact 3rentan four tickets and score >= 1.0. Compare integer
allocations at equal fixed total cost, not daily budgets or race selection.
No real bets, no production changes, final-odds retrospective only.
"""
from parimutuel import load,join,fit,examples,train_gate,scored,predict
from race_gate import flat
from phase1 import STARTS,TARGET
from collections import Counter,defaultdict
from datetime import date,timedelta
from pathlib import Path
from scipy.optimize import minimize
import numpy as np
import hashlib,itertools,json,math

OUT=Path("capital-ticket-allocation-results")
KEY=("3連単","combined",4,"residual_gate")
CUTOFF=1.0
BUDGETS=(400,500,600,800,1000,1200)
# Fixed-cost allocation experiments, not suggested actual stakes.
POLICIES=("balanced","equal_payout","original_gross","calibrated_gross",
          "original_log2","original_log5","original_log10",
          "calibrated_log2","calibrated_log5","calibrated_log10")
EXPECTED=(1187,474800,496640,3402,1360800,1328760)
def prepared(rows,models,picks=None):
    """Use only phase 7's original four tickets, in original score order."""
    out=[]
    for day,dt,rid,cx,fs in rows:
        if picks is not None and rid not in picks:continue
        f=fs[0]
        keys,price,q,y,hit,O,A=f
        p=predict(f,"3連単","combined",models)
        ids=np.argsort(-(p*price),kind="stable")[:4]
        tickets=tuple(keys[i] for i in ids)
        if picks is not None:
            r=picks[rid]
            if tickets!=r[8] or int(y[ids].sum())!=r[6]:
                raise RuntimeError("phase 7 tickets or payout changed")
        pp=np.r_[p[ids],max(1-p[ids].sum(),1e-12)]
        pp=np.maximum(pp,1e-12);pp/=pp.sum()
        # Preserve individual rider relationships and market discrepancy.
        a=A[ids].astype(float)
        # Model features: quote, implied probability, estimated probability,
        # price-relative edge, original rank and full rider/line descriptors.
        z=np.column_stack([np.log(price[ids]),np.log(q[ids]),np.log(p[ids]),
            np.log(p[ids]/q[ids]),np.arange(4),a])
        outcome=int(np.argmax(y[ids])) if y[ids].sum()>0 else 4
        out.append(dict(day=day,time=dt,rid=rid,tickets=tickets,price=price[ids],
                       original=pp,features=z,pay=y[ids].astype(int),outcome=outcome))
    return sorted(out,key=lambda r:(r["day"],r["time"],r["rid"]))
def calibrate(rows):
    # Only July-Sep 2025. Fit on all original four-ticket sets in this block;
    # selection-gate outcomes are not used to filter this calibration set.
    a=np.stack([r["features"] for r in rows]);mu=a.reshape(-1,a.shape[-1]).mean(axis=0)
    sd=np.maximum(a.reshape(-1,a.shape[-1]).std(axis=0),.1)
    z=np.clip((a-mu)/sd,-6,6)
    z=np.concatenate([np.ones((*z.shape[:2],1)),z],axis=2)
    X=np.concatenate([z,np.zeros((len(z),1,z.shape[-1]))],axis=1)
    lp=np.log(np.stack([r["original"] for r in rows]))
    y=np.array([r["outcome"] for r in rows]);ix=np.arange(len(y))
    def objective(w):
        s=lp+X@w;s-=s.max(axis=1,keepdims=True)
        e=np.exp(s);p=e/e.sum(axis=1,keepdims=True)
        # Regularization towards original probabilities.
        loss=-np.log(np.maximum(p[ix,y],1e-15)).mean()+.01*(w@w)
        grad=(np.einsum("nt,ntd->d",p,X)-X[ix,y].sum(axis=0))/len(y)+.02*w
        return float(loss),grad
    opt=minimize(objective,np.zeros(X.shape[-1]),jac=True,method="L-BFGS-B",
                 options={"maxiter":100,"ftol":1e-9})
    if not np.isfinite(opt.fun):raise RuntimeError("allocation calibration failure")
    print("TICKET_ALLOC_CALIBRATE",len(rows),int((y<4).sum()),bool(opt.success),str(opt.message),flush=True)
    return mu,sd,opt.x
def calibrated(rows,model,label):
    mu,sd,w=model
    for r in rows:
        z=np.clip((r["features"]-mu)/sd,-6,6)
        X=np.vstack([np.column_stack([np.ones(4),z]),np.zeros((1,len(w)))])
        s=np.log(r["original"])+X@w;s-=s.max();p=np.exp(s)
        r["calibrated"]=p/p.sum()
    metrics={}
    for m in ("original","calibrated"):
        p=np.stack([r[m] for r in rows]);y=np.array([r["outcome"] for r in rows])
        metrics[m]=dict(logloss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean()),
                        predicted_any_hit=float((1-p[:,4]).mean()),actual_any_hit=float((y<4).mean()))
    print("TICKET_ALLOC_PROB",label,json.dumps(metrics),flush=True)
    return metrics
def compositions(units):
    # Exhaust every strictly positive integer composition of a fixed total.
    return np.array([(a,b,c,units-a-b-c) for a in range(1,units-2)
                     for b in range(1,units-a-1) for c in range(1,units-a-b)],int)
def allocations(rows,budget,policy):
    u=budget//100;P=compositions(u)
    if len(P)==0:raise RuntimeError("invalid budget")
    if len(P)==1:return np.repeat(P,len(rows),axis=0)
    if policy=="balanced":
        # Where exact equal division is impossible, distribute remainder
        # using deterministic race-ID rotation independent of prices/results.
        A=np.full((len(rows),4),u//4,int)
        for i,r in enumerate(rows):
            j=int.from_bytes(hashlib.sha256(r["rid"].encode()).digest()[:4],"big")%4
            for k in range(u%4):A[i,(j+k)%4]+=1
        return A
    quote=np.stack([r["price"] for r in rows])
    if policy=="equal_payout":
        # Minimize dispersion of conditional winning payout across the four,
        # not a guarantee of break-even. Control only.
        chosen=[]
        for price in quote:
            gross=P*price[None,:]
            score=-np.std(gross,axis=1)/np.maximum(gross.mean(axis=1),1e-12)
            chosen.append(P[int(np.argmax(score))])
        return np.stack(chosen)
    source,objective=policy.split("_",1)
    pp=np.stack([r[source][:4] for r in rows])
    if objective=="gross":
        return P[np.argmax((pp*quote)@P.T,axis=1)]
    # Conditional expected log wealth for a reference balance multiple.
    # Same total risk budget across all choices. Miss term is constant.
    ratio=int(objective[3:])
    chosen=[]
    for price,p in zip(quote,pp):
        wealth=(ratio-1)*u+P*price[None,:]
        score=np.log(wealth)@p
        chosen.append(P[int(np.argmax(score))])
    return np.stack(chosen)
def realized(rows,budget,A):
    if A.shape!=(len(rows),4) or (A<1).any() or not (A.sum(axis=1)==budget//100).all():
        raise RuntimeError("noncompliant allocation")
    return np.sum(A*np.stack([r["pay"] for r in rows]),axis=1).astype(int)
def day_lower(rows,residual,total_cost):
    d=defaultdict(float)
    for r,x in zip(rows,residual):d[r["day"]]+=float(x)
    if len(d)<2:return None
    v=np.array(list(d.values()))
    return float(v.sum()/total_cost-1.96*np.sqrt(len(v)*np.var(v,ddof=1))/total_cost)
def metrics(rows,budget,A,paid,baseline):
    stake=len(rows)*budget;roi=float(paid.sum()/stake)
    # Daily cluster robust descriptive uncertainty, not adjusted for selection.
    diff=(paid-baseline).astype(float)
    month=defaultdict(lambda:[0,0,0])
    for r,p,b in zip(rows,paid,baseline):
        v=month[r["day"][:7]];v[0]+=budget;v[1]+=int(p);v[2]+=int(b)
    mix=Counter(tuple(map(int,a*100)) for a in A)
    return dict(races=len(rows),stake=stake,payout=int(paid.sum()),net=int(paid.sum()-stake),
        roi=roi,roi_lower=1+day_lower(rows,paid-stake/len(rows),stake),
        delta_vs_balanced=float(diff.sum()/stake),delta_lower=day_lower(rows,diff,stake),
        hit_rate=float((paid>0).mean()),profitable_race_rate=float((paid>budget).mean()),
        mean_ticket_yen=(A.mean(axis=0)*100).tolist(),
        most_common_allocations=[{"yen":list(k),"races":v} for k,v in mix.most_common(5)],
        months={m:{"roi":p/s,"balanced_roi":b/s,"stake":s} for m,(s,p,b) in sorted(month.items())})
def bankroll(rows,budget,paid,initial,first,last):
    d=defaultdict(list)
    for r,p in zip(rows,paid):
        if first.isoformat()<=r["day"]<=last.isoformat():d[r["day"]].append(int(p))
    cash=peak=initial;stake=pay=hits=races=0
    reached=False
    for day in sorted(d):
        # Historical settlement convention unchanged from phase 7. No
        # adaptive budget, daily allocation rule, or stake escalation.
        n=min(len(d[day]),cash//budget)
        if n==0:continue
        p=sum(d[day][:n]);cash=cash-n*budget+p
        stake+=n*budget;pay+=p;hits+=sum(x>0 for x in d[day][:n]);races+=n
        peak=max(peak,cash)
        if cash>=TARGET:reached=True;break
    return dict(ending=cash,peak=peak,stake=stake,payout=pay,races=races,hits=hits,
                unaffordable=cash<budget,reached=reached)
def main():
    OUT.mkdir(exist_ok=True)
    raw,card_audit,cov=load();rows,audit=join(raw);del raw
    fitrows=[r for r in rows if r[0]<"2025-07-01"]
    gate=[r for r in rows if "2025-07-01"<=r[0]<"2025-10-01"]
    val=[r for r in rows if "2025-10-01"<=r[0]<"2026-01-01"]
    test=[r for r in rows if "2026-01-01"<=r[0]<"2026-07-01"]
    if min(map(len,(fitrows,gate,val,test)))<500:raise RuntimeError("insufficient matched coverage")
    models=fit(fitrows)
    ex,_,_=examples(gate,models,"gate_fit");gates=train_gate(ex);del ex
    ex,_,_=examples(val,models,"allocation_validation");vr=[r for r in scored(ex,gates)[KEY] if r[0]>=CUTOFF];del ex
    ex,_,_=examples(test,models,"allocation_test");tr=[r for r in scored(ex,gates)[KEY] if r[0]>=CUTOFF];del ex
    vm=flat(vr);tm=flat(tr)
    replay=(vm["races"],vm["stake"],vm["payout"],tm["races"],tm["stake"],tm["payout"])
    print("TICKET_ALLOC_REPLAY",replay,flush=True)
    if replay!=EXPECTED:raise RuntimeError("phase 7 reproduction mismatch; stop")
    cal=prepared(gate,models);vv=prepared(val,models,{r[3]:r for r in vr});tt=prepared(test,models,{r[3]:r for r in tr})
    if len(vv)!=len(vr) or len(tt)!=len(tr):raise RuntimeError("selection mismatch")
    del rows,fitrows,gate,val,test
    cm=calibrate(cal);del cal
    prob={"validation":calibrated(vv,cm,"validation"),"test":calibrated(tt,cm,"test")}
    result={}
    for budget in BUDGETS:
        base_v=allocations(vv,budget,"balanced");base_t=allocations(tt,budget,"balanced")
        p0=realized(vv,budget,base_v);q0=realized(tt,budget,base_t)
        v={}
        for policy in POLICIES:
            A=allocations(vv,budget,policy);p=realized(vv,budget,A)
            v[policy]=metrics(vv,budget,A,p,p0)
        # Select only on 2025. Baseline can win. Report best unequal candidate
        # separately, even when it fails, without claiming a profitable rule.
        def rank(k):
            m=v[k];return (m["delta_lower"],m["roi"],k=="balanced")
        best=max(POLICIES,key=rank)
        candidate=max([p for p in POLICIES if p!="balanced"],key=rank)
        chosen=best if v[best]["roi_lower"]>1 and v[best]["delta_lower"]>0 else "balanced"
        selected={"best_validation":best,"best_unequal_diagnostic":candidate,"retained_reference":chosen,
                  "validation_pass":chosen!="balanced"}
        t={}
        for policy in POLICIES:
            A=allocations(tt,budget,policy);p=realized(tt,budget,A)
            t[policy]=metrics(tt,budget,A,p,q0)
            if policy in {"balanced",candidate,best}:
                t[policy]["bankroll_diagnostic"]={str(i):bankroll(tt,budget,p,i,date(2026,1,1),date(2026,6,30)) for i in STARTS}
        result[str(budget)]={"selection":selected,"validation":v,"test_diagnostic_all_frozen_policies":t}
        print("TICKET_ALLOC_RESULT",budget,json.dumps({"selection":selected,
            "validation_balanced":v["balanced"],"validation_candidate":v[candidate],
            "test_balanced":t["balanced"],"test_candidate":t[candidate]},ensure_ascii=False),flush=True)
    payload=dict(status="COMPLETE",research_only=True,real_wagers=False,phase7_replay_exact=True,
        frozen_strategy=KEY,cutoff=CUTOFF,minimum_ticket_yen=100,budgets=BUDGETS,
        validation_races=len(vv),test_races=len(tt),calibration_probability_metrics=prob,
        calibration_coefficients=cm[2].tolist(),audit=audit,results=result,
        limitations=["same 2026 H1 previously inspected; no pristine holdout",
        "final quotes unavailable before close; no price impact estimate",
        "fixed total budgets are hypothetical, not spending recommendations",
        "balanced integer rounding for totals not divisible by 400 yen",
        "no additional daily allocation learning; historical end-of-day settlement retained",
        "conditional probability calibration and small policy family are model choices",
        "cluster lower bounds are descriptive and unadjusted for policy/budget multiplicity",
        "positive return not guaranteed; all four tickets can lose"])
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
