"""Phase22: historical action-level supervised combination research.
Frozen 54 rules from phase20. Learn separate/joint portfolio outcomes;
one action per race, duplicate tickets counted once. No real wagers.
Chronological meta split within 2023 then fixed 2024 diagnostic.
Both years and rule-discovery periods already inspected; no pristine holdout.
"""
from frozen_recurrence import load_unseen,masks_for,policies,feature_table,pack,predictions,stats
from fresh_outcome_model import Net,load,TRIP
from discovery_library import MAP
from reach_policy import MARKETS
from pathlib import Path
from collections import defaultdict,Counter
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import numpy as np
import torch,json,gzip,hashlib,itertools,joblib
SRC=Path("phase20-archive");OUT=Path("capital-combination-learning-results")
N_RULE=54
MARKET_IDX={m:i for i,m in enumerate(MARKETS)}
def action_table(rows,model,mu,sd,rules):
    data=pack(rows,mu,sd);p=predictions(model,data);names,X=feature_table(rows,data,p)
    ps=policies(rows,p);ns=names+["portfolio_top","portfolio_sum","portfolio_last","portfolio_gap","market_probability_std","candidate_count"]
    masks=masks_for(rules,X,ps,ns)
    active=defaultdict(list)
    for j,ids in enumerate(masks):
        for i in ids:active[int(i)].append(j)
    # For each feasible finish, indicator that each distinct ticket pays.
    event={}
    for n,marketmap in MAP.items():
        for m,(ix,kk,a,reps) in marketmap.items():
            aa=a.reshape(-1,reps)
            for j,key in enumerate(kk):
                v=np.zeros(len(TRIP),bool);v[ix]=np.any(aa==j,axis=1);event[n,m,key]=v
    feats=[];actions=[];groups=[];base={};individual=defaultdict(list)
    for i,js in sorted(active.items()):
        r=rows[i];n=len(r[3][0]);pay=r[4];pr=p[i]
        ts={j:frozenset((rules[j]["market"],tuple(t)) for t in ps[rules[j]["market"],rules[j]["points"]]["tickets"][i]) for j in js}
        full=frozenset().union(*ts.values())
        singles=set(ts.values())
        candidates=singles|{full}
        candidates.update(a|b for a,b in itertools.combinations(singles,2))
        start=len(actions);lookup={}
        af=np.zeros(N_RULE,np.float32);af[js]=1
        e={t:event[n,*t] for t in full}
        q={t:float(pr@e[t]) for t in full}
        for a in sorted(candidates,key=lambda z:(len(z),tuple(sorted(z)))):
            supported=[j for j in js if ts[j]<=a]
            sf=np.zeros(N_RULE,np.float32);sf[supported]=1
            qs=np.array([q[t] for t in a])
            union=np.logical_or.reduce([e[t] for t in a])
            hitp=float(pr@union)
            count=np.zeros(len(MARKETS));mass=count.copy()
            for t in a:
                m=MARKET_IDX[t[0]];count[m]+=1;mass[m]+=q[t]
            coverage=sum(len(ts[j]) for j in supported)
            distinct=len({ts[j] for j in supported})
            # Only pre-race features. Payout and hit labels stored separately.
            f=np.r_[X[i],af,sf,count,mass,len(js),len(supported),distinct,len(a),
                coverage/max(1,len(a)),len(a)/len(full),qs.min(),qs.max(),qs.mean(),qs.sum(),
                hitp,float(np.std(qs)),int(a in singles),int(a==full)]
            assert np.isfinite(f).all()
            cash=sum(pay[m].get(t,0) for m,t in a);cost=100*len(a)
            rec=dict(day=r[0],time=r[1],race_id=r[2],stake=cost,payout=cash,
                tickets=[dict(market=m,ticket=t) for m,t in sorted(a)],
                supported_rules=[j+1 for j in supported],active_rules=[j+1 for j in js],
                candidate_type="single" if a in singles else ("all" if a==full else "pair"),
                model_hit_probability=hitp)
            lookup[a]=len(actions);actions.append(rec);feats.append(f)
        stop=len(actions);groups.append(np.arange(start,stop))
        base[i]={"union":lookup[full],"single_probability":max((lookup[a] for a in singles),key=lambda j:(actions[j]["model_hit_probability"],-actions[j]["stake"],-j))}
        for j,a in ts.items():individual[j].append(lookup[a])
    print("COMBO_DATA",json.dumps(dict(races=len(rows),active=len(groups),actions=len(actions),multi=sum(len(g)>1 for g in groups),
        mean_actions=len(actions)/max(1,len(groups)))),flush=True)
    return dict(X=np.stack(feats).astype(np.float32),actions=actions,groups=groups,base=base,individual=individual)
def fit_models(t):
    x=t["X"];a=t["actions"];y=np.array([r["payout"]/r["stake"] for r in a])
    hit=y>0;w=np.zeros(len(y))
    for g in t["groups"]:w[g]=1/len(g)
    scaler=StandardScaler().fit(x,sample_weight=w);z=scaler.transform(x)
    models={}
    for alpha in (10.,100.):
        models["ridge_"+str(int(alpha))]=("ridge",Ridge(alpha=alpha).fit(z,y,sample_weight=w))
    for depth,leaf in ((2,50),(4,80)):
        kw=dict(max_iter=160,learning_rate=.04,max_depth=depth,min_samples_leaf=leaf,l2_regularization=10.,early_stopping=False,random_state=22)
        models["direct_"+str(depth)]=("direct",HistGradientBoostingRegressor(**kw).fit(x,y,sample_weight=w))
        cl=HistGradientBoostingClassifier(**kw).fit(x,hit,sample_weight=w)
        reg=HistGradientBoostingRegressor(**kw).fit(x[hit],y[hit],sample_weight=w[hit])
        models["hurdle_"+str(depth)]=("hurdle",cl,reg)
    return scaler,models
def predict_scores(t,scaler,models):
    x=t["X"];out={}
    for name,obj in models.items():
        if obj[0]=="ridge":v=obj[1].predict(scaler.transform(x))
        elif obj[0]=="direct":v=obj[1].predict(x)
        else:v=obj[1].predict_proba(x)[:,1]*np.maximum(0,obj[2].predict(x))
        out[name]=np.maximum(0,v)
    out["mean_ensemble"]=np.mean(list(out.values()),axis=0)
    return out
def choices(t,score,mode):
    out=[]
    for g in t["groups"]:
        if mode=="single":
            g=np.array([j for j in g if t["actions"][int(j)]["candidate_type"]=="single"])
        # Highest predicted payout per stake; deterministic tie break.
        j=int(g[np.argmax(score[g])]);out.append((j,float(score[j])))
    return out
def evaluate(t,ids):
    a=[t["actions"][int(i)] for i in sorted(set(ids))]
    res=stats(a);res["candidate_types"]=dict(Counter(r["candidate_type"] for r in a))
    res["active_conditions"]=len(set(j for r in a for j in r["supported_rules"]))
    return res
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);OUT.mkdir(exist_ok=True)
    raw=(SRC/"frozen_rules.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="4703286381711d13299ed1c976b38d3957a212a3ac584c989aa260531eb4f481"
    rules=json.loads(raw)["variants"]["all_recurring"];assert len(rules)==N_RULE
    state=torch.load(SRC/"frozen_model.pt",map_location="cpu",weights_only=True)
    model=Net(state["mode"]);model.load_state_dict(state["state_dict"]);mu=np.array(state["mu"]);sd=np.array(state["sd"])
    rows,audit,cov=load_unseen();assert len(rows)==46322
    fit=[r for r in rows if r[0]<"2023-07-01"]
    dev=[r for r in rows if "2023-07-01"<=r[0]<"2024-01-01"]
    print("COMBO_SPLITS",len(fit),len(dev),sum(r[0]>="2024-01-01" for r in rows),flush=True)
    t=action_table(fit,model,mu,sd,rules);scaler,models=fit_models(t)
    del t
    d=action_table(dev,model,mu,sd,rules);scores=predict_scores(d,scaler,models)
    # Candidate cutoffs chosen on development period only. Separate support
    # tiers prevent one tiny retrospective winner from being the only result.
    configs=[]
    for name,s in scores.items():
        for mode in ("single","all_candidates"):
            ch=choices(d,s,mode);values=np.array([v for _,v in ch])
            cuts=np.unique(np.r_[0.,1.,1.5,2.,np.quantile(values,[.25,.5,.65,.8,.9,.95,.975])])
            for cut in cuts:
                ids=[j for j,v in ch if v>=cut];r=evaluate(d,ids)
                if r["races"]:configs.append(dict(model=name,mode=mode,cut=float(cut),validation=r))
    frozen={}
    for minimum in (10,30,100,300):
        a=[r for r in configs if r["validation"]["races"]>=minimum]
        if a:
            # maximize retrospective dev ROI at each minimum support.
            frozen["min_"+str(minimum)]=max(a,key=lambda r:(r["validation"]["roi"],r["validation"]["races"]))
    # Also compare independently selected single and combination variants,
    # for a direct ablation at 100-race support.
    for mode in ("single","all_candidates"):
        a=[r for r in configs if r["mode"]==mode and r["validation"]["races"]>=100]
        if a:frozen[mode+"_min100"]=max(a,key=lambda r:(r["validation"]["roi"],r["validation"]["races"]))
    print("COMBO_FROZEN",json.dumps(frozen,ensure_ascii=False),flush=True)
    (OUT/"frozen_configs.json").write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding="utf8")
    joblib.dump(dict(scaler=scaler,models=models,configs=frozen),OUT/"meta_models.joblib")
    del d,scores
    test=[r for r in rows if r[0]>="2024-01-01"]
    # Evaluate once, no re-fitting or re-ranking using 2024 labels.
    results={}
    with gzip.open(OUT/"diagnostic_ledgers.jsonl.gz","wt",encoding="utf8") as f:
        # 2024 is a chronological meta-test, but rule library originated later
        # and both years were already inspected at rule level.
        for label,rr in [("2024",test)]:
            a=action_table(rr,model,mu,sd,rules);ss=predict_scores(a,scaler,models)
            variants={}
            for key,cfg in frozen.items():
                ch=choices(a,ss[cfg["model"]],cfg["mode"])
                ids=[j for j,v in ch if v>=cfg["cut"]];variants[key]=ids
            variants["union_baseline"]=[x["union"] for x in a["base"].values()]
            variants["single_probability_baseline"]=[x["single_probability"] for x in a["base"].values()]
            variants["rule45_posthoc_reference"]=a["individual"][44]
            variants["rule13_posthoc_reference"]=a["individual"][12]
            res={}
            for key,ids in variants.items():
                res[key]=evaluate(a,ids)
                for j in ids:f.write(json.dumps(dict(period=label,variant=key,**a["actions"][j]),ensure_ascii=False)+"\n")
            print("COMBO_TEST",label,json.dumps(res,ensure_ascii=False),flush=True)
            results[label]=res
            del a,ss
    (OUT/"summary.json").write_text(json.dumps(dict(status="COMPLETE",research_only=True,real_wagers=False,
      fit_races=len(fit),validation_races=len(dev),test_races=len(test),configs_tested=len(configs),
      frozen=frozen,results=results,audit=audit,limitations=[
      "Meta-model trained on 2023 H1, config chosen H2, evaluated 2024 with no update. Rules and neural model originated 2025-26, so not genuine forward historical simulation.",
      "2023-24 already inspected in earlier phases; 2024 is not untouched.",
      "Candidates are single rules, all pairs, full union, no exhaustive higher-order subsets.",
      "No odds input; action return labels and conditional payout use settled payouts for research only.",
      "One action per race; 100 yen per distinct ticket, variable ticket counts; no real purchase or production change.",
      "Rule45 and rule13 references selected after previous 2023-24 audit; posthoc comparators only.",
      "Selection on development ROI across many configs is biased; no future return guarantee."]),
      ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
