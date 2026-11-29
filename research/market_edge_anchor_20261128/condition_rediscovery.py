"""Rediscover race selection from continuous pre-race attributes, not old A/B/C/D.
Historical audit, no site changes. Fixed unit stakes, no bankroll optimization.
"""
from system_depth import *
from sklearn.tree import DecisionTreeRegressor,export_text
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor
from collections import Counter
DEST=Path("condition_rediscovery_output");DEST.mkdir(exist_ok=True)
def collect_extended():
    cards=load();out={};seen=set()
    for year in (2025,2026):
        with gzip.open(Path("data/odds_only")/f"odds_{year}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                obj=json.loads(line);rid=obj["race_id"]
                if rid not in cards or rid in seen:continue
                g=cards[rid];date=g.race_date.iloc[0]
                if date<"2025-04-01":continue
                cars=tuple(sorted(map(int,g.car)));raw=obj["odds"]
                three=book(raw.get("3連単",{}),cars,3,True);trio=book(raw.get("3連複",{}),cars,3,False)
                if three is None or trio is None:continue
                seen.add(rid);fs=feats(g,cars)
                p2={a:sum(v for t,v in three.items() if a in t[:2]) for a in cars}
                p3={a:sum(v for t,v in trio.items() if a in t) for a in cars}
                p1={a:sum(v for t,v in three.items() if a==t[0]) for a in cars}
                ent=-sum(p*math.log(p) for p in trio.values())/math.log(len(trio))
                h=lambda a,k:fs[a][k] if np.isfinite(fs[a][k]) else -1
                A={a for a in cars if h(a,"history_top2")>0.036474499851465225 and a>3 and p2[a]>0.07931389287114143}
                C={a for a in cars if h(a,"history_top2")<=0.036474499851465225}
                B={ab for ab in combinations(cars,2) if max(ab)>3 and max(h(a,"line_position") for a in ab)>2.5 and ent>0.7395333647727966}
                D={ab for ab in combinations(cars,2) if max(ab)<=3 and min(h(a,"history_n") for a in ab)>45.5}
                Cclean={a for a in C if h(a,"history_top2")>=0 and h(a,"history_n")>0}
                podium=tuple(int(g.loc[g.pos==i,"car"].iloc[0]) for i in (1,2,3))
                # Actual archived prices retained for only the two books that have prices.
                prices={}
                for key,kind in (("3連単","trifecta"),("3連複","trio")):
                    prices[kind]={tuple(map(int,re.findall(r"\d+",str(t)))) if kind=="trifecta" else tuple(sorted(map(int,re.findall(r"\d+",str(t))))):float(v) for t,v in raw[key].items()}
                out[rid]=dict(date=date,cars=cars,A=A,B=B,C=C,Cclean=Cclean,D=D,p1=p1,p2=p2,p3=p3,ent=ent,podium=podium,three=three,trio=trio,fs=fs,prices=prices)
    return out

# Old memberships constructed in adapter only for benchmark; NEVER used as a learned feature.
def stage(d):
    if d<"2025-10-01":return "rank_train"
    if d<"2026-01-01":return "condition_train"
    if d<"2026-04-01":return "validation"
    return "test"
def race_features(r,ranked,p,q,kind,k,scores):
    f={"field_size":len(r["cars"]),"trio_entropy":r["ent"]}
    for name,vals in [("first_market",r["p1"].values()),("top2_market",r["p2"].values()),("top3_market",r["p3"].values()),("ticket_market",q.values()),("ticket_model",p.values())]:
        a=np.asarray(list(vals),float);f[name+"_max"]=float(a.max());f[name+"_std"]=float(a.std());f[name+"_entropy"]=float(-sum(a*np.log(np.maximum(a,1e-20))))
    for name in ("history_n","history_top2","history_top3","term","line_position","line_size","front","chase"):
        a=np.array([z[name] for z in r["fs"].values()],float);good=a[np.isfinite(a)]
        f[name+"_missing_fraction"]=float(1-len(good)/len(a))
        for label,func in (("min",np.min),("max",np.max),("mean",np.mean),("std",np.std)):
            f[name+"_"+label]=float(func(good)) if len(good) else np.nan
    # Relationship between earlier same-class history and market, on observed riders only.
    for name in ("history_top2","history_top3","line_position"):
        a=np.array([r["fs"][c][name] for c in r["cars"]],float);b=np.array([r["p2"][c] for c in r["cars"]]);m=np.isfinite(a)
        f[name+"_market_corr"]=float(np.corrcoef(a[m],b[m])[0,1]) if m.sum()>1 and a[m].std()>0 and b[m].std()>0 else np.nan
    chosen=ranked[:k];v=np.asarray([scores[t] for t in chosen]);f.update(points=k,chosen_score_mean=float(v.mean()),chosen_score_min=float(v.min()),chosen_score_max=float(v.max()),chosen_model_mass=sum(p[t] for t in chosen),chosen_market_mass=sum(q[t] for t in chosen),chosen_probability_gap=sum(p[t]-q[t] for t in chosen))
    return f
def predict_clean(groups,models):
    out={}
    for name,model in models.items():
        p={}
        for g in groups.values():
            v=probs(g,model)
            for rid,x in zip(g["ids"],v):p[rid]=x
        out[name]=p
    return out
def audit(races,pay):
    c=Counter();by=defaultdict(Counter)
    for rid,r in races.items():
        s=stage(r["date"]);a=by[s];a["races"]+=1
        missing=any(not np.isfinite(f["history_n"]) for f in r["fs"].values())
        a["history_missing_races"]+=missing;a["old_C"]+=bool(r["C"]);a["old_C_observed"]+=bool(r["Cclean"]);a["old_C_missing_only"]+=bool(r["C"]) and not bool(r["Cclean"])
        for kind in ("trio","trifecta"):
            z=verified(r,kind,pay[rid].get(kind,set()))
            if z is None:continue
            a[kind+"_verified"]+=1
            t,v=next(iter(z.items()));od=r["prices"][kind][t]
            # Final quoted odds should generally correspond to payout at 100 yen, with rounding.
            if abs(v-od*100)<=10:a[kind+"_winning_odds_match"]+=1
            else:a[kind+"_winning_odds_mismatch"]+=1
    return dict(by)
def fit_rank(groups,pdim):
    # Rank hyperparameters chosen before 2025 October; no condition-learning labels in rank fitting.
    vals=[]
    for alpha in (.001,.01,.1,1.):
        m=fit(groups,pdim,"2025-07-01",alpha,after="2025-04-01");vals.append((loss(groups,m,"2025-07-01","2025-10-01"),alpha))
    _,alpha=min(vals);m=fit(groups,pdim,"2025-10-01",alpha,after="2025-04-01");m["inner_logloss"]=vals;return m
def metrics(d):
    a=payout_metrics(d.to_dict("records"))
    if len(d):
        days=d.groupby("date").agg(payout=("payout","sum"),points=("points","sum"))
        rng=np.random.default_rng(42);ix=rng.integers(0,len(days),(1000,len(days)))
        a["day_bootstrap_roi95"]=(100*days.payout.to_numpy()[ix].sum(1)/(100*days.points.to_numpy()[ix].sum(1))).tolist()
        a["day_bootstrap_roi95"]=np.quantile(a["day_bootstrap_roi95"],[.025,.975]).tolist()
        a["months"]={m:payout_metrics(z.to_dict("records")) for m,z in d.groupby(d.date.str[:7])}
    return a
def choose_rows(d,score,cut):
    v=d.assign(score=score).sort_values(["rid","score","points"],ascending=[True,False,True]).drop_duplicates("rid")
    return v[v.score>=cut] if cut is not None else v.iloc[:0]
def select_cut(d,score):
    v=choose_rows(d,score,-np.inf).sort_values("score",ascending=False)
    cum=np.cumsum((v.payout-v.points*100).to_numpy());end=np.flatnonzero(np.r_[v.score.to_numpy()[1:]!=v.score.to_numpy()[:-1],True])
    if not len(end) or max(cum[end])<=0:return None,0
    i=end[np.argmax(cum[end])];return float(v.score.iloc[i]),int(cum[i])
def learn_condition(d,mode):
    allcols=sorted(d.iloc[0].features)
    if mode=="observed_only":
        d=d[~d.missing].copy()
        cols=[x for x in allcols if "missing" not in x]
    elif mode=="missingness_only":cols=[x for x in allcols if "missing" in x]+["field_size","points"]
    else:cols=allcols
    X=lambda z:np.asarray([[f[k] for k in cols] for f in z.features],float)
    tr=d[d.stage=="condition_train"];va=d[d.stage=="validation"];te=d[d.stage=="test"]
    if min(tr.rid.nunique(),va.rid.nunique(),te.rid.nunique())<50:return None
    # Outcome is realized return per fixed ticket, not old condition membership.
    y=tr.payout.to_numpy()/(100*tr.points.to_numpy())-1
    w=1/tr.groupby("rid").rid.transform("size").to_numpy()
    candidates=[]
    for leaves in (2,4,8,16,32):
        for fraction in (.01,.025,.05):
            leaf=max(20,int(tr.rid.nunique()*fraction))
            m=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),DecisionTreeRegressor(max_leaf_nodes=leaves,min_samples_leaf=leaf,random_state=42)).fit(X(tr),y,decisiontreeregressor__sample_weight=w)
            cut,profit=select_cut(va,m.predict(X(va)));candidates.append((profit,-leaves,-leaf,cut,m))
    profit,_,_,cut,m=max(candidates,key=lambda a:a[:3])
    tree=m[-1];rules=export_text(tree,feature_names=cols,decimals=6)
    result={"mode":mode,"features":cols,"validation_profit_selected":profit,"threshold":cut,"tree":rules,"training_races":int(tr.rid.nunique()),"periods":{}}
    for s,z in (("condition_train",tr),("validation",va),("test",te)):
        selected=choose_rows(z,m.predict(X(z)),cut);result["periods"][s]=metrics(selected)
        selected.drop(columns="features").to_csv(DEST/(str(d.kind.iloc[0])+"_"+mode+"_"+s+".csv"),index=False)
    return result
def main():
    races=collect_extended();pay=payments(set(races));print("REDISCOVERY_COVERAGE",json.dumps(Counter(stage(r["date"]) for r in races.values())),flush=True)
    report={"coverage":dict(Counter(stage(r["date"]) for r in races.values())),"audit":audit(races,pay),"conditions":{},"benchmarks":{},"limitations":["Archived final odds, not purchase-time snapshots; 2026 Q2 reused historically and not independent prospective test.","2025 April-September ranking training; October-December condition training; 2026 Q1 hyperparameter/threshold selection; Q2 evaluation. Existing conditions are benchmark only, not training features.","Exacta, quinella, wide prices unavailable in this odds book; ranking proxy from normalized marginal probabilities, actual payouts used only as labels/evaluation.","Condition learner is shallow decision tree; feature summaries, model families and hyperparameter grid are investigator choices, not learned from unlimited alternatives. Missing history is separate from observed performance. Observed-only sensitivity changes cohort, not causal identification.","Saved-source subset; provisional rider identities and historical coverage gaps. No real betting or site changes."]}
    print("REDISCOVERY_AUDIT",json.dumps(report["audit"]),flush=True)
    groups,basic=make_groups(races)
    model=fit_rank(groups,basic)
    report["rank_model"]=model
    report["logloss"]={s:{"market":loss(groups,None,a,b),"model":loss(groups,model,a,b)} for s,a,b in [("rank_train","2025-04-01","2025-10-01"),("condition_train","2025-10-01","2026-01-01"),("validation","2026-01-01","2026-04-01"),("test","2026-04-01","2026-07-01")]}
    print("REDISCOVERY_RANK",json.dumps(report["logloss"]),flush=True)
    predictions=predict_clean(groups,{"new":model})["new"];del groups
    by={k:[] for k in BET}
    for rid,r in races.items():
        if stage(r["date"])=="rank_train":continue
        ts=list(permutations(r["cars"],3));p=aggregate(r,ts,predictions[rid])
        missing=any(not np.isfinite(f["history_n"]) for f in r["fs"].values())
        for kind in BET:
            y=verified(r,kind,pay[rid].get(kind,set()))
            if y is None:continue
            ranked,scores,q=rank_candidates(r,p[kind],kind)
            for k in range(BOUNDS[kind][0],min(BOUNDS[kind][1],len(ranked))+1):
                by[kind].append(dict(rid=rid,date=r["date"],stage=stage(r["date"]),kind=kind,points=k,payout=sum(y.get(t,0) for t in ranked[:k]),missing=missing,C=bool(r["C"]),Cclean=bool(r["Cclean"]),four=mask4(r)==15,features=race_features(r,ranked,p[kind],q,kind,k,scores)))
    for kind in BET:
        d=pd.DataFrame(by[kind]);base=d[d.points==BOUNDS[kind][0]]
        report["benchmarks"][kind]={s:{name:metrics(z) for name,z in [("all",a),("four",a[a.four]),("C",a[a.C]),("C_observed",a[a.Cclean]),("C_missing_only",a[a.C&~a.Cclean]),("any_missing",a[a.missing]),("no_missing",a[~a.missing])]} for s,a in base.groupby("stage")}
        report["conditions"][kind]={}
        for mode in ("all_features","observed_only","missingness_only"):
            rr=learn_condition(d,mode)
            if rr is not None:report["conditions"][kind][mode]=rr
        # Select feature mode based only on validation profit, report fixed test without retuning.
        a=report["conditions"][kind]
        if a:report["conditions"][kind]["validation_chosen"]=max(a,key=lambda x:a[x]["validation_profit_selected"])
        print("REDISCOVERY_KIND",kind,json.dumps({"conditions":report["conditions"][kind],"benchmarks":report["benchmarks"][kind]},ensure_ascii=False,allow_nan=False),flush=True)
        save(DEST/"report.json",report)
    print("REDISCOVERY_DONE",flush=True)
if __name__=="__main__":main()
