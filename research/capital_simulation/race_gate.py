"""Phase 6: independently learn race selection on frozen candidate portfolios.
No real wagers; use published settled payouts as labels only.
Chronological 2025 quarters: ticket fit, portfolio fit, gate fit, policy selection.
Evaluate 2026 without any threshold or model adjustment.
"""
from reach_policy import load,train_tickets,train_portfolios,portfolios,riders,MARKETS,STARTS,TARGET,H
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor,export_text
from collections import Counter,defaultdict
from datetime import date,timedelta
from pathlib import Path
import math,json
import numpy as np

OUT=Path("capital-race-gate-results")
GENS=("gross","hit","tail")
GATE=("gross","profit","tree")
FRACTIONS=(1.,.75,.50,.25,.10,.05,.02,.01)
def context(card):
    cars,v,lines=card;R,g,ns=riders(card)
    # Preserve field-wide pre-race structure, even riders absent from the portfolio.
    X=[len(cars),len(lines),sum(len(l)==1 for l in lines),max(map(len,lines))]
    names=["field_size","line_count","singletons","largest_line"]
    for j,n in enumerate(ns):
        for label,fun in (("mean",np.mean),("std",np.std),("min",np.min),("max",np.max)):
            X.append(float(fun(R[:,j])));names.append(f"field_{n}_{label}")
    idx={c:i for i,c in enumerate(cars)}
    leads=sorted([float(v[idx[l[0]],0]) for l in lines],reverse=True)
    means=sorted([float(np.mean([v[idx[c],0] for c in l])) for l in lines],reverse=True)
    X.extend([leads[0]-leads[-1],means[0]-means[-1],leads[0]-leads[1] if len(leads)>1 else 0,means[0]-means[1] if len(means)>1 else 0])
    names.extend(["leader_score_range","line_mean_score_range","top_two_leaders_gap","top_two_line_means_gap"])
    return np.array(X,np.float32),names
def build_examples(rows,tickets,ports,scales,label):
    out={g:[] for g in GENS};names=None
    for n,r in enumerate(rows,1):
        day,dt,rid,card,_=r
        ctx,cn=context(card)
        by=defaultdict(list)
        for m,k,x,y,fam,keys in portfolios(r,tickets):
            if m in ports:by[m].append((k,x,y,fam,keys))
        picks={}
        for m,ls in by.items():
            X=np.stack([a[1] for a in ls])
            p=ports[m].predict(X)
            for j,(k,x,y,fam,keys) in enumerate(ls):
                cost=k*100
                er=float(p[j,0])*scales[m]/cost
                hit=float(p[j,1]);tail=float(p[j,3])
                # Generator candidates frozen before gate fitting. One portfolio
                # per race per objective. No observed result in ranking.
                scores={"gross":(er,hit),"hit":(hit,er),"tail":(tail,er)}
                extra=np.array([*([int(m==a) for a in MARKETS]),k,0 if fam=="free" else int(fam[-1]),er,hit,tail,*p[j,2:]],np.float32)
                # Last 15 portfolio features are six ticket-model averages,
                # six maxima, point count, anchor count, generation objective.
                f=np.r_[ctx,extra,x[-15:]].astype(np.float32)
                names=cn+["market_"+a for a in MARKETS]+["points","anchor_count","generator_expected_gross","generator_hit","generator_tail","generator_ge1000","generator_ge5000","generator_ge10000","generator_ge100000"]+[f"ticket_summary_{i}" for i in range(15)]
                for gen in GENS:
                    if gen not in picks or scores[gen]>picks[gen][0]:
                        picks[gen]=(scores[gen],(day,dt,rid,m,k,f,int(y),fam,keys))
        for gen,(_,x) in picks.items():out[gen].append(x)
        if n%2000==0:print("GATE_EXAMPLES_PROGRESS",label,n,flush=True)
    print("GATE_EXAMPLES",label,{g:len(v) for g,v in out.items()},flush=True)
    return out,names
def fit_gate(examples,names):
    models={};rules={}
    for gen,rs in examples.items():
        if len(rs)<500:raise RuntimeError("not enough independent gate examples")
        X=np.stack([r[5] for r in rs]);y=np.array([r[6]/(100*r[4]) for r in rs])
        if len(np.unique(y>1))!=2:raise RuntimeError("gate profit labels single class")
        gross=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10,random_state=2026).fit(X,y)
        profit=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10,random_state=2026).fit(X,y>1)
        tree=DecisionTreeRegressor(max_depth=4,min_samples_leaf=100,random_state=2026).fit(X,y)
        models[gen]={"gross":gross,"profit":profit,"tree":tree}
        rules[gen]=export_text(tree,feature_names=names,decimals=3)
        print("GATE_TREE",gen,rules[gen],flush=True)
    return models,rules
def score_examples(examples,models):
    out={}
    for gen,rs in examples.items():
        if not rs:continue
        X=np.stack([r[5] for r in rs])
        for g,model in models[gen].items():
            p=model.predict_proba(X)[:,1] if g=="profit" else model.predict(X)
            out[(gen,g)]=[(float(z),*r[:5],r[6],r[7],r[8]) for z,r in zip(p,rs)]
    return out
def select(rs,cut):
    return [r for r in rs if r[0]>=cut]
def flat(rs):
    stake=sum(r[5]*100 for r in rs);pay=sum(r[6] for r in rs)
    days=defaultdict(lambda:[0,0]);months=defaultdict(lambda:[0,0,0]);mix=Counter()
    for s,d,t,rid,m,k,p,f,keys in rs:
        cost=k*100;days[d][0]+=cost;days[d][1]+=p
        mo=months[d[:7]];mo[0]+=cost;mo[1]+=p;mo[2]+=1;mix[m]+=1
    roi=pay/stake if stake else None
    # Conservative sampling diagnostic based on daily clustered residuals,
    # not a guaranteed confidence interval; fewer than 2 days cannot rank.
    lower=None
    if len(days)>=2 and stake:
        err=np.array([p-roi*c for c,p in days.values()])
        lower=float(roi-1.96*np.sqrt(len(err)*np.var(err,ddof=1))/stake)
    return dict(races=len(rs),days=len(days),stake=stake,payout=pay,roi=roi,roi_lower=lower,
        hit_rate=sum(r[6]>0 for r in rs)/len(rs) if rs else None,
        positive_rate=sum(r[6]>r[5]*100 for r in rs)/len(rs) if rs else None,
        months={m:{"races":a[2],"roi":a[1]/a[0],"stake":a[0],"payout":a[1]} for m,a in sorted(months.items())},market_mix=dict(mix))
def simulate(rs,initial,first,last):
    by=defaultdict(list)
    for r in rs:by[r[1]].append(r)
    cash=peak=initial;stake=pay=nr=hits=0;mix=Counter()
    d=first
    while d<=last:
        rest=cash;win=0
        # Only chronological opportunity and pre-race score cutoff. No daily
        # cap, no result-dependent reordering, no recycling unsettled winnings.
        for r in sorted(by.get(d.isoformat(),[]),key=lambda a:(a[2],a[3])):
            c=r[5]*100
            if c>rest:continue
            rest-=c;win+=r[6];stake+=c;pay+=r[6];nr+=1;hits+=r[6]>0;mix[r[4]]+=1
        cash=rest+win;peak=max(peak,cash)
        if cash>=TARGET or cash<200:break
        d+=timedelta(days=1)
    return dict(ending=cash,peak=peak,reach=cash>=TARGET,ruin=cash<200,stake=stake,payout=pay,races=nr,hits=int(hits),market_mix=dict(mix))
def paths(rs,first,last,initial):
    ds=[];d=first
    while d+timedelta(days=H-1)<=last:ds.append(d);d+=timedelta(days=H)
    return {"nonoverlap_90d":[simulate(rs,initial,d,d+timedelta(days=H-1)) for d in ds],"continuous":simulate(rs,initial,first,last)}
def main():
    OUT.mkdir(exist_ok=True)
    rows,audit,coverage=load()
    splits=[ [r for r in rows if a<=r[0]<b] for a,b in (("2025-01-01","2025-04-01"),("2025-04-01","2025-07-01"),("2025-07-01","2025-10-01"),("2025-10-01","2026-01-01"),("2026-01-01","2026-07-01"),("2026-07-01","2026-11-01"))]
    print("GATE_SPLITS",[len(r) for r in splits],flush=True)
    if min(map(len,splits[:4]))<500:raise RuntimeError("too few time-separated examples")
    tickets,_,scales=train_tickets(splits[0])
    ports=train_portfolios(splits[1],tickets,scales)
    train,names=build_examples(splits[2],tickets,ports,scales,"gate_fit")
    gates,rules=fit_gate(train,names)
    val,_=build_examples(splits[3],tickets,ports,scales,"validation")
    scores=score_examples(val,gates)
    grid=[]
    for (gen,g),rs in scores.items():
        for frac in FRACTIONS:
            cut=float(np.quantile([r[0] for r in rs],1-frac)) if frac<1 else -1e30
            chosen=select(rs,cut);f=flat(chosen)
            if f["roi_lower"] is None:continue
            capital={str(i):simulate(chosen,i,date(2025,10,1),date(2025,12,31)) for i in STARTS}
            grid.append({"generator":gen,"gate":g,"fraction":frac,"cut":cut,"flat":f,"capital":capital})
    if not grid:raise RuntimeError("empty policy comparison")
    # Freeze selections using 2025 only. Explicitly distinguish stability
    # and capital target. Never pretend a zero-target path is successful.
    stable=max(grid,key=lambda p:(p["flat"]["roi_lower"],p["flat"]["races"]))
    policies={"stability":stable}
    for i in STARTS:
        def rank(p):
            s=p["capital"][str(i)]
            return (s["reach"],s["ending"],p["flat"]["roi_lower"])
        policies["capital_"+str(i)]=max(grid,key=rank)
    print("GATE_SELECTED",json.dumps(policies,ensure_ascii=False),flush=True)
    result={}
    for idx,label,first,last in ((4,"2026_H1",date(2026,1,1),date(2026,6,30)),(5,"2026_Jul_Oct",date(2026,7,1),date(2026,10,31))):
        if not splits[idx]:continue
        ex,_=build_examples(splits[idx],tickets,ports,scales,label)
        ss=score_examples(ex,gates);out={}
        for name,p in policies.items():
            rs=ss[(p["generator"],p["gate"])]
            chosen=select(rs,p["cut"])
            f=flat(chosen);baseline=flat(rs)
            cap={str(i):paths(chosen,first,last,i) for i in STARTS}
            report={"selected":f,"same_generator_all_races":baseline,"capital":cap,"cut":p["cut"],"generator":p["generator"],"gate":p["gate"],"actual_selected_fraction":len(chosen)/len(rs)}
            out[name]=report
            print("GATE_RESULT",label,name,json.dumps(report,ensure_ascii=False),flush=True)
        # Report every frozen score stratum for diagnosis, not test-time selection.
        strata=[]
        for p in grid:
            rs=ss[(p["generator"],p["gate"])]
            strata.append({"generator":p["generator"],"gate":p["gate"],"fraction":p["fraction"],"cut":p["cut"],"metrics":flat(select(rs,p["cut"]))})
        result[label]={"policies":out,"diagnostic_frozen_grid":strata}
    summary=dict(status="COMPLETE",real_money=False,actual_payouts=True,card_audit=audit,coverage=coverage,split_sizes=list(map(len,splits)),gate_trees=rules,validation_grid=grid,selected_policies=policies,results=result,limitations=["pre-race archived snapshots not independently time-certified","2026 data previously inspected, not pristine holdout","90-day evaluation and 2-5 candidate tickets remain provisional","three frozen generator families, not exhaustive","no intraday payout reuse, no daily purchase cap","daily residual lower bound is descriptive, selection across candidates not multiplicity-adjusted","incomplete 2026 H2 coverage"])
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
