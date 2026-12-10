"""Final historical frame study: audit orientation, chronological OOF models,
market comparisons, unrestricted variable selections, uncertainty and decision.
No raw odds export; no live wagering; previously examined test dates.
"""
import json, sys, os, math, zipfile
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import train_odds_v4 as v4
import train_v2 as v2
import train_v1 as v1

OUT=Path("research/frame_ml/output_v5")
OUT.mkdir(parents=True,exist_ok=True)
def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def group_year(rows):
    return {y:[r for r in rows if r["day"][:4]==y] for y in sorted({r["day"][:4] for r in rows})}
def official_car(rows):
    ids={r["rid"] for r in rows};out={}
    for path in v1.source_paths():
        z=zipfile.ZipFile(path) if path.suffix==".zip" else path
        try:p=v1.load_csv(z,"payouts.csv")
        finally:
            if isinstance(z,zipfile.ZipFile):z.close()
        p=p[p["race_id"].isin(ids)&(p["status"]=="paid")&p["ticket_type"].isin(["2車単","2車複"])]
        for r in p.to_dict("records"):
            key=v1.parse(r["combination"]);val=v1.num(r["payout_yen"])
            if key is None or not np.isfinite(val) or val<=0:continue
            kind="2shatan" if r["ticket_type"]=="2車単" else "2shafuku"
            if kind=="2shafuku":key=tuple(sorted(key))
            kk=(r["race_id"],kind,key)
            if kk in out and out[kk]!=int(val):out[kk]=None
            else:out[kk]=int(val)
    return out
def truth(r,kind,car):
    if kind=="2wakutan":return v1.ORDERED[r["labels"][1]],r["payout"][0]
    if kind=="2wakufuku":return v1.UNORDERED[r["labels"][2]],r["payout"][1]
    p=v1.PAIRS[r["labels"][0]]
    if kind=="2shafuku":p=tuple(sorted(p))
    return p,car.get((r["rid"],kind,p))
def audit_orient(rows,books,car):
    # Determine transformation only using 2023 data, verify on other years.
    modes={k:("identity","transpose") if k in ("2wakutan","2shatan") else ("identity",) for k in v4.MARKETS}
    ix={k:{p:i for i,p in enumerate(v)} for k,v in v4.MARKETS.items()}
    metrics={}
    for y,rs in group_year(rows).items():
        metrics[y]={}
        for k in modes:
            n=0;hit=Counter()
            for r in rs:
                p,cash=truth(r,k,car)
                if cash is None:continue
                n+=1
                for mode in modes[k]:
                    q=p[::-1] if mode=="transpose" else p
                    if abs(books[r["rid"]][k][ix[k][q]]*100-cash)<=1:hit[mode]+=1
            metrics[y][k]={"n":n,"match":{m:int(hit[m]) for m in modes[k]},"rate":{m:hit[m]/n if n else None for m in modes[k]}}
    chosen={}
    for k in modes:
        a=metrics["2023"][k]
        mode=max(modes[k],key=lambda m:a["match"][m])
        # An immutable transform must also validate on the subsequent years.
        ok=all(metrics[y][k]["n"]>=100 and (metrics[y][k]["rate"][mode] or 0)>=.97 for y in metrics)
        chosen[k]={"transform":mode,"usable":bool(ok)}
    return {"yearly":metrics,"chosen_using_2023":chosen,"quality_gate":"at least 100 official payouts per year, >=97% agreement every year; no per-race outcome filtering"}
def corrected(books,audit):
    result={}
    for rid,b in books.items():
        x={}
        for k,keys in v4.MARKETS.items():
            mode=audit["chosen_using_2023"][k]["transform"]
            ix={p:i for i,p in enumerate(keys)}
            x[k]=tuple(b[k][ix[p[::-1] if mode=="transpose" else p]] for p in keys)
        result[rid]=x
    return result
def fit_base(train,target,k):
    n=(72,33,18)[k]
    X=np.concatenate([r["f"]["full_line"][k] for r in train])
    y=(np.arange(n)[None,:]==v1.labels(train,k)[:,None]).ravel().astype(np.int8)
    model=v1.make_model("histgb")
    with threadpool_limits(limits=4):
        model.fit(X,y)
        del X,y
        chunks=[]
        for i in range(0,len(target),256):
            x=np.concatenate([r["f"]["full_line"][k] for r in target[i:i+256]])
            chunks.append(v1.normalize(model.predict_proba(x)[:,1].reshape(-1,n)))
    print("BASE_FIT",k,"train",len(train),"target",len(target),flush=True)
    return np.concatenate(chunks)
def base_predictions(rows,joined,available):
    out={}
    for start,end in [("2023-01-01","2023-12-31"),("2024-01-01","2024-12-31"),("2025-01-01","2026-06-30")]:
        train=[r for r in rows if r["day"]<start]
        target=sorted([r for r in rows if start<=r["day"]<=end and r["rid"] in joined],key=lambda r:(r["day"],r["rid"]))
        if len(train)<300 or len(target)<200:raise RuntimeError("insufficient temporal cohort "+start)
        car=fit_base(train,target,0);po=v1.agg(car,v1.O_IDX,33)
        for k in available:
            direct=fit_base(train,target,k)
            base=po if k==1 else v1.agg(po,v1.U_IDX,18)
            p=.75*base+.25*direct
            out.setdefault(k,[]).append((target,p))
    return {k:([r for t,p in ts for r in t],np.concatenate([p for t,p in ts])) for k,ts in out.items()}
def norm(p):return v4.normalize(np.maximum(p,1e-12))
def features(p,rows,books,k,car_ok):
    m="2wakutan" if k==1 else "2wakufuku"
    cm="2shatan" if k==1 else "2shafuku"
    odds=np.array([books[r["rid"]][m] for r in rows])
    market=norm(1/odds)
    cp=market.copy()
    if car_ok:
        c=np.array([books[r["rid"]][cm] for r in rows])
        cp=v1.agg(norm(1/c),v1.O_IDX if k==1 else v4.CAR_UN_IDX,p.shape[1])
    log=lambda x:np.log(np.maximum(x,1e-12))
    b=lambda x:np.broadcast_to(x[:,None],p.shape)
    x=np.stack([log(p),log(market),log(cp),log(odds),log(p/market),log(cp/market),
      b(np.sum(1/odds,axis=1)),b(-np.sum(p*log(p),axis=1)),b(-np.sum(market*log(market),axis=1)),
      np.argsort(np.argsort(-p,axis=1),axis=1)/p.shape[1],np.argsort(np.argsort(-market,axis=1),axis=1)/p.shape[1]],axis=2)
    return odds,market,cp,x
def probability_models(x,y,fit):
    models={"logit":make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=350,random_state=42)),
            "histgb":HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,min_samples_leaf=150,l2_regularization=12,early_stopping=False,random_state=42)}
    out={}
    for name,m in models.items():
        with threadpool_limits(limits=4):
            m.fit(x[fit].reshape(-1,x.shape[-1]),y[fit].ravel())
            out[name]=norm(m.predict_proba(x.reshape(-1,x.shape[-1]))[:,1].reshape(x.shape[:2]))
    return out
def daily_stats(sel,lab,cash,days):
    n=sel.sum(1);hit=sel[np.arange(len(lab)),lab]
    stake=n*100;ret=hit*cash
    d=np.unique(days)
    ds=np.array([stake[days==a].sum() for a in d],float)
    dr=np.array([ret[days==a].sum() for a in d],float)
    return ds,dr
def assess(sel,lab,cash,days,bootstrap=False):
    a=v4.accounting(sel.any(1),sel,lab,cash)
    ds,dr=daily_stats(sel,lab,cash,days)
    dn=dr-ds;total=float(ds.sum());d=len(ds)
    # Day-clustered uncertainty; zero days remain in denominator for net/day.
    se=float(np.std(dn,ddof=1)*np.sqrt(d)) if d>1 else 0
    a.update({"eligible":len(lab),"coverage_pct":100*a["races"]/len(lab),"days":d,
              "net_lower95_yen":float(dn.sum()-1.96*se),"profitable_days":int((dn>0).sum())})
    if bootstrap and total>0:
        rng=np.random.default_rng(42);i=rng.integers(0,d,size=(2000,d))
        stakes=ds[i].sum(1);returns=dr[i].sum(1)
        roi=100*returns[stakes>0]/stakes[stakes>0]
        a["day_bootstrap_roi95"]=[float(v) for v in np.quantile(roi,[.025,.975])] if len(roi) else None
    return a
def policies(preds,odds):
    # All legal combinations independently eligible, including empty set.
    # Different risk/odds profiles are compared, no hard point count or race quota.
    for name,p in preds.items():
        ev=p*odds
        for t in (.75,.85,.95,1.,1.05,1.1,1.2,1.35,1.5,1.75,2.,2.5,3.,4.,5.):
            yield (name,"ev",t,0.),ev>=t
        for penalty in (.025,.05,.10,.20):
            # Expected-return score penalized by dispersion, not a cap on odds.
            risk=odds*np.sqrt(p*(1-p))
            q=ev-penalty*risk
            for t in (.75,.9,1.,1.1,1.25):
                yield (name,"risk",t,penalty),q>=t
        # Confidence-weighted return: prevents long-shot EV alone dominating.
        for power in (.25,.5,1.):
            q=(ev-1)*p**power
            for t in (-.02,0.,.01,.025,.05):
                yield (name,"confidence",t,power),q>=t
def subset_stats(sel,rows,lab,cash,days,k):
    pairs=v1.ORDERED if k==1 else v1.UNORDERED
    single=np.array([a<=3 and b<=3 for a,b in pairs])
    contained=(sel&single).sum(1);n=sel.sum(1)
    variants={"unchanged":sel,"all_singleton_skip":sel&(~((n>0)&(contained==n)))[:,None],
       "any_singleton_skip":sel&(contained==0)[:,None]}
    out={}
    for name,s in variants.items():
        a=assess(s,lab,cash,days,True)
        a["monthly"]={}
        for mo in sorted({r["day"][:7] for r in rows}):
            mask=np.array([r["day"][:7]==mo for r in rows])
            a["monthly"][mo]=assess(s[mask],lab[mask],cash[mask],days[mask])
        out[name]=a
    return out
def run():
    v4.selftest()
    if not os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM"):
        write("coverage.json",{"status":"BLOCKED","reason":"missing archive key"})
        raise RuntimeError("private key not configured")
    rows=list(v1.records());target=[r for r in rows if r["day"]>="2023-01-01"]
    books,coverage=v4.archive_join(target)
    joined=[r for r in target if r["rid"] in books]
    car=official_car(joined)
    audit=audit_orient(joined,books,car)
    write("coverage.json",{"coverage":coverage,"orientation_audit":audit})
    print("V5_ODDS_AUDIT",json.dumps(audit,ensure_ascii=False),flush=True)
    print("V5_COVERAGE",json.dumps(coverage,ensure_ascii=False),flush=True)
    ok=audit["chosen_using_2023"]
    available=[k for k,m in ((1,"2wakutan"),(2,"2wakufuku")) if ok[m]["usable"]]
    report={"status":"RUNNING","coverage":coverage,"orientation_audit":audit,"markets":{},
        "protocol":{"base":"expanding chronological base predictions 2023,2024,2025-26",
        "odds_fit":"2023-24","policy_validation":"2025 H1","evaluation":"2025 H2 and 2026 H1 separately, already examined in earlier research",
        "selection":"maximize day-clustered lower confidence bound on validation net; no point or coverage quota; abstention control; all candidates eligible before skip",
        "scope":"historical final odds only, no live performance or independent fresh test claim, no original archive changes"}}
    for k,m in ((1,"2wakutan"),(2,"2wakufuku")):
        if k not in available:report["markets"][m]={"decision":"REJECT_ODDS_DATA","reason":"orientation audit failed"}
    write("summary.json",report)
    if not available:
        report["status"]="COMPLETE";write("summary.json",report);return
    books=corrected(books,audit)
    bases=base_predictions(rows,books,available)
    for k in available:
        m="2wakutan" if k==1 else "2wakufuku";cm="2shatan" if k==1 else "2shafuku"
        rs,p=bases[k];days=np.array([r["day"] for r in rs]);lab=v1.labels(rs,k)
        cash=np.array([r["payout"][k-1] for r in rs])
        fit=days<"2025-01-01";val=(days>="2025-01-01")&(days<"2025-07-01")
        test1=(days>="2025-07-01")&(days<"2026-01-01");test2=days>="2026-01-01"
        if min(fit.sum(),val.sum(),test1.sum(),test2.sum())<200:raise RuntimeError("insufficient time splits")
        odds,mp,cp,x=features(p,rs,books,k,ok[cm]["usable"])
        y=np.arange(p.shape[1])[None,:]==lab[:,None]
        preds={"base":p,"market":mp,**({"car_market":cp} if ok[cm]["usable"] else {}),**probability_models(x,y,fit)}
        for w in (.25,.5,.75):preds["market_blend_"+str(w)]=(1-w)*p+w*mp
        losses={name:{n:v4.score(q[mask],lab[mask]) for n,mask in (("val",val),("test1",test1),("test2",test2))} for name,q in preds.items()}
        records=[];best=None;bestsel=None
        # Select using validation alone. Test is never used to select a policy.
        for spec,sel in policies(preds,odds):
            a=assess(sel[val],lab[val],cash[val],days[val])
            if not a["races"]:continue
            records.append({"spec":list(spec),"validation":a})
            key=(a["net_lower95_yen"],a["net_yen"],a["races"])
            if best is None or key>best[0]:best=(key,spec,a);bestsel=sel.copy()
        if best is None:
            report["markets"][m]={"decision":"NO_ACTIVE_POLICY","probability_logloss":losses};continue
        _,spec,va=best
        # Frontier is descriptive validation only; not a test-result search.
        frontier=[]
        for lo,hi in [(0,5),(5,10),(10,20),(20,35),(35,50),(50,75),(75,101)]:
            cand=[a for a in records if lo<=a["validation"]["coverage_pct"]<hi]
            if cand:
                z=max(cand,key=lambda a:a["validation"]["net_lower95_yen"])
                frontier.append({"coverage_band":[lo,hi],**z})
        evaluations={}
        for n,mask in (("2025H2",test1),("2026H1",test2),("combined",test1|test2)):
            evaluations[n]=subset_stats(bestsel[mask],[r for r,b in zip(rs,mask) if b],lab[mask],cash[mask],days[mask],k)
        # Conservative gate, no adoption from a retrospective search alone.
        stable=va["net_lower95_yen"]>0 and all(evaluations[n]["unchanged"]["net_yen"]>0 for n in ("2025H2","2026H1"))
        interval=evaluations["combined"]["unchanged"].get("day_bootstrap_roi95")
        stable=bool(stable and interval and interval[0]>100)
        decision="HISTORICAL_CANDIDATE_ONLY" if stable else "REJECT_NO_ROBUST_EDGE"
        item={"decision":decision,"selected_policy":list(spec),"validation":va,"probability_logloss":losses,
              "validation_frontier":frontier,"evaluation":evaluations,"n_policy_candidates":len(records),
              "deployment":"not approved: final odds and reused historical test, no fresh pre-close validation"}
        report["markets"][m]=item
        print("V5_FINAL_MARKET",m,json.dumps({"decision":decision,"selected_policy":list(spec),"validation":va,
            "probability_logloss":losses,"validation_frontier":frontier,
            "evaluation":{n:{z:{a:b for a,b in v.items() if a!="monthly"} for z,v in t.items()} for n,t in evaluations.items()},
            "n_policy_candidates":len(records)},ensure_ascii=False),flush=True)
        write("summary.json",report)
    report["status"]="COMPLETE";write("summary.json",report)
    print("V5_COMPLETE",json.dumps({m:x["decision"] for m,x in report["markets"].items()}),flush=True)
if __name__=="__main__":
    if "--selftest" in sys.argv:v4.selftest();print("SELFTEST_OK")
    else:run()
