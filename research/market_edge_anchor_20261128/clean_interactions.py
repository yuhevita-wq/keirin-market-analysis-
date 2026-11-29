"""Correct outcome-dependent history join; train only fully observed pre-race inputs.
Probability research with chronological holdout, fixed-unit historical evaluation.
"""
from system_depth import *
from sklearn.tree import DecisionTreeRegressor,export_text
from scipy.stats import norm
from collections import Counter
DEST=Path("clean_interactions_output");DEST.mkdir(exist_ok=True)
AUD=Counter()
def build_cards():
    src=Path("data/rider_condition_2025_202610_full")
    rr=pd.concat([pd.read_csv(src/f"rider_races_{y}.csv.gz",dtype=str) for y in (2025,2026)],ignore_index=True)
    rc=pd.concat([pd.read_csv(src/f"races_{y}.csv.gz",dtype=str) for y in (2025,2026)],ignore_index=True)
    rr=rr[rr.race_date.between("2025-01-01","2026-06-30")].copy()
    rr["car"]=pd.to_numeric(rr.car_no,errors="coerce")
    rr["pos"]=pd.to_numeric(rr.finish_position,errors="coerce")
    rr["key"]=rr.provisional_player_key.fillna("");rr["cls"]=rr["class"].fillna("")
    rr["day"]=pd.to_datetime(rr.race_date).astype("int64")//86400000000000
    valid=set(rc.loc[rc.verified_podium.str.lower().isin(["true","1","yes"]),"race_id"])
    # Assign histories to ALL entries, independent of current finish_position/result_status.
    # Only verified earlier starts contribute; explicitly identified DNF/DQ are non-podium starts.
    history=rr[(rr.key!="")&(rr.cls!="")&rr.race_id.isin(valid)&rr.result_status.eq("full_result")&(rr.pos.notna()|rr.finish_position.fillna("").str.contains("失格|落車|棄権"))].copy()
    history["n"]=1;history["win"]=history.pos.eq(1).astype(int);history["top2"]=history.pos.isin([1,2]).astype(int);history["top3"]=history.pos.isin([1,2,3]).astype(int)
    cols=["n","win","top2","top3"]
    h=history.groupby(["key","cls","day"])[cols].sum().reset_index().sort_values(["key","cls","day"])
    legacy_days=set(zip(history.loc[history.pos.notna(),"key"],history.loc[history.pos.notna(),"cls"],history.loc[history.pos.notna(),"day"]))
    cache={}
    for key,z in h.groupby(["key","cls"],sort=False):
        cache[key]=(z.day.to_numpy(),np.vstack([np.zeros(4),z[cols].to_numpy().cumsum(0)]))
    out=np.zeros((len(rr),4),float);out[:]=np.nan
    # searchsorted(side=left) guarantees exclusion of ALL current-day outcomes.
    rr=rr.reset_index(drop=True)
    for key,idx in rr.groupby(["key","cls"],sort=False).indices.items():
        if not all(key):continue
        if key not in cache:out[idx]=0;continue
        days,cum=cache[key];ii=np.searchsorted(days,rr.day.to_numpy()[idx],side="left");out[idx]=cum[ii]
    rr[["prior_starts","prior_win","prior_top2","prior_top3"]]=out
    rr["legacy_missing"]=[(a,b,d) not in legacy_days for a,b,d in zip(rr.key,rr.cls,rr.day)]
    rr["fixed_history"]=rr.prior_starts.gt(0)
    # Old join keys were generated only for rows with numeric finishes.
    # Compare legacy flag with outcome on same archive; diagnostic only.
    for name,z in [("legacy_missing",rr[rr.legacy_missing]),("legacy_present",rr[~rr.legacy_missing])]:
        AUD[name+"_rows"]=len(z);AUD[name+"_nonnumeric_finish"]=int(z.pos.isna().sum());AUD[name+"_has_prior_starts"]=int(z.fixed_history.sum())
    cards={}
    for rid,g in rr.groupby("race_id",sort=False):
        if g.car.isna().any() or g.car.duplicated().any() or not 5<=len(g)<=9 or g.race_date.nunique()!=1:continue
        cards[rid]=g
    return cards,valid
def collect_clean():
    cards,valid=build_cards();out={};seen=set()
    for year in (2025,2026):
        with gzip.open(Path("data/odds_only")/f"odds_{year}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                o=json.loads(line);rid=o["race_id"]
                if rid not in cards or rid in seen:continue
                g=cards[rid];date=g.race_date.iloc[0]
                if date<"2025-04-01":continue
                seen.add(rid);cars=tuple(sorted(map(int,g.car)));raw=o["odds"]
                three=book(raw.get("3連単",{}),cars,3,True);trio=book(raw.get("3連複",{}),cars,3,False)
                if three is None or trio is None:AUD["book_mismatch"]+=1;continue
                AUD["matched_books"]+=1
                # Check only pre-race fields and historical as-of counts here.
                fs=feats(g,cars)
                for row in g.to_dict("records"):
                    z=fs[int(row["car"])];n=z["history_n"]
                    z["history_win"]=(row["prior_win"]+1)/(n+7) if np.isfinite(n) else np.nan
                    z["style_known"]=str(row.get("style","")) not in ("","nan","None")
                if any(not np.isfinite(z["history_n"]) or z["history_n"]<=0 for z in fs.values()):AUD["excluded_no_prior_history"]+=1;continue
                if any(not all(np.isfinite(z[k]) for k in ("history_win","history_top2","history_top3","term","line_position","line_size")) or not z["style_known"] for z in fs.values()):AUD["excluded_missing_entry_feature"]+=1;continue
                if any(not (1<=z["line_position"]<=z["line_size"]<=len(cars)) for z in fs.values()):AUD["excluded_invalid_line_role"]+=1;continue
                # Outcome availability affects label eligibility, never rider features.
                if rid not in valid or not all((g.pos==i).sum()==1 for i in (1,2,3)):AUD["excluded_unverified_label"]+=1;continue
                podium=tuple(int(g.loc[g.pos==i,"car"].iloc[0]) for i in (1,2,3))
                p1={a:sum(v for t,v in three.items() if a==t[0]) for a in cars}
                p2={a:sum(v for t,v in three.items() if a in t[:2]) for a in cars}
                p3={a:sum(v for t,v in trio.items() if a in t) for a in cars}
                prices={k:{tuple(map(int,re.findall(r"\d+",str(t)))) if k=="trifecta" else tuple(sorted(map(int,re.findall(r"\d+",str(t))))):float(v) for t,v in raw[j].items()} for k,j in (("trifecta","3連単"),("trio","3連複"))}
                out[rid]=dict(date=date,cars=cars,podium=podium,three=three,trio=trio,prices=prices,p1=p1,p2=p2,p3=p3,fs=fs,ent=-sum(p*math.log(p) for p in trio.values())/math.log(len(trio)),track=str(g.track.iloc[0]),race_type=str(g.race_type.iloc[0]),grade=str(g.meeting_grade.iloc[0]))
    return out
def features(r):
    ts=list(permutations(r["cars"],3));ix={a:i for i,a in enumerate(r["cars"])};I=np.array([[ix[a] for a in t] for t in ts]);l=np.log([r["three"][t] for t in ts]);tq=np.log([r["trio"][tuple(sorted(t))] for t in ts])
    # Calibrated market comparator. Additional columns independent of current result.
    cols=[l,l*l,tq,tq-l]
    rr=[]
    for a in r["cars"]:
        f=r["fs"][a];rr.append([math.log1p(f["history_n"]),f["history_win"],f["history_top2"],f["history_top3"],f["term"]/100,f["line_position"],f["line_size"],f["front"],f["chase"],a/len(r["cars"]),r["p1"][a],r["p2"][a],r["p3"][a]])
    R=np.array(rr)
    for j in range(3):cols.extend(R[I[:,j]].T)
    individual=len(cols)
    # Learned role/ability interactions; no invented same-line identifiers.
    for j,k in combinations(range(3),2):
        a,b=R[I[:,j]],R[I[:,k]]
        for x in (1,2,3,5,6,7,8,10,11,12):cols.extend([a[:,x]*b[:,x],a[:,x]-b[:,x]])
        for x,y in ((1,5),(2,5),(3,6),(7,8),(5,6),(2,11),(3,12)):
            cols.extend([a[:,x]*b[:,y],a[:,y]*b[:,x]])
    F=np.stack(cols,axis=1).astype(np.float32)
    assert np.isfinite(F).all()
    return F,l.astype(np.float32),ts.index(r["podium"]),individual
def groups_for(races):
    tmp=defaultdict(list)
    for rid,r in races.items():
        F,l,y,p=features(r);tmp[len(l)].append((rid,r["date"],F,l,y))
    groups={n:dict(ids=[a[0] for a in z],dates=np.array([a[1] for a in z]),F=np.stack([a[2] for a in z]),logq=np.stack([a[3] for a in z]),y=np.array([a[4] for a in z])) for n,z in tmp.items()}
    return groups,p,F.shape[1]
def train_clean(groups,p):
    vals=[]
    for alpha in (.01,.1,1.):
        m=fit(groups,p,"2025-07-01",alpha,after="2025-04-01")
        vals.append((loss(groups,m,"2025-07-01","2025-10-01"),alpha))
    _,alpha=min(vals);m=fit(groups,p,"2025-10-01",alpha,after="2025-04-01");m["inner_logloss"]=vals;return m
def race_features(r):
    z={"field_size":len(r["cars"]),"market_entropy":r["ent"]}
    for name in ("history_n","history_win","history_top2","history_top3","term","line_position","line_size","front","chase"):
        a=np.array([f[name] for f in r["fs"].values()])
        for k,v in (("min",a.min()),("max",a.max()),("mean",a.mean()),("std",a.std())):z[name+"_"+k]=float(v)
    for name in ("p1","p2","p3"):
        a=np.array(list(r[name].values()))
        z[name+"_max"]=float(a.max());z[name+"_std"]=float(a.std())
    for name in ("history_win","history_top2","history_top3","line_position","line_size"):
        a=np.array([r["fs"][c][name] for c in r["cars"]]);b=np.array([r["p2"][c] for c in r["cars"]])
        z[name+"_market_cov"]=float(np.mean((a-a.mean())*(b-b.mean())))
    return z
def stage(d):
    return "rank_train" if d<"2025-10-01" else "discover" if d<"2026-01-01" else "validation" if d<"2026-04-01" else "test"
def gap_stats(d):
    if not len(d):return dict(races=0,gain=None,ci=None)
    daily=d.groupby("date").gain.agg(["sum","count"]);n=len(d);mu=float(d.gain.mean());D=len(daily)
    se=float(np.sqrt(D/(D-1)*np.sum((daily["sum"]-mu*daily["count"])**2))/n) if D>1 else None
    return dict(races=n,days=D,gain=mu,ci=[mu-1.96*se,mu+1.96*se] if se is not None else None,p=float(2*norm.sf(abs(mu/se))) if se and se>0 else 1.)
def main():
    races=collect_clean();coverage=Counter(stage(r["date"]) for r in races.values())
    print("CLEAN_AUDIT",json.dumps({"audit":dict(AUD),"coverage":dict(coverage)}),flush=True)
    assert min(coverage.values())>=200,"insufficient completely observed races"
    groups,individual,full=groups_for(races)
    models={"market":None,"calibrated":train_clean(groups,4),"individual":train_clean(groups,individual),"interaction":train_clean(groups,full)}
    report={"audit":dict(AUD),"coverage":dict(coverage),"models":models,"probability":{},"conditions":{},"tickets":{},"limitations":["No current outcome in historical feature calculation; all current-day results excluded. True zero-history or missing entry/line fields excluded across all stages.","Line position/size and role interaction only; actual same-line identity not present in consolidated data. Provisional rider identity. Archived entry field timing not independently verified.","Existing final odds not pre-close snapshots; test period reused in past research. No prospective claims.","Three price books unavailable; exacta/quinella/wide marginal proxy, not actual odds. Payout evaluation limited to independently verified archived results. Fixed minimum points retained for controlled comparison, no bankroll.","Statistical conditions are decision tree leaves on logloss gain, not optimized for historical payouts. Feature set, tree sizes, statistical threshold chosen by researcher."]}
    pred={};log={}
    for name,m in models.items():
        pred[name]={};log[name]={}
        for g in groups.values():
            p=probs(g,m)
            for i,rid in enumerate(g["ids"]):pred[name][rid]=p[i];log[name][rid]=float(-np.log(max(p[i,g["y"][i]],1e-30)))
        report["probability"][name]={s:float(np.mean([v for rid,v in log[name].items() if stage(races[rid]["date"])==s])) for s in coverage}
    print("CLEAN_PROBABILITY",json.dumps(report["probability"]),flush=True)
    del groups
    # Choose prediction family only on validation logloss, including calibrated market.
    chosen=min(("calibrated","individual","interaction"),key=lambda k:report["probability"][k]["validation"])
    report["chosen"]=chosen
    d=pd.DataFrame([dict(rid=rid,date=r["date"],stage=stage(r["date"]),gain=log["calibrated"][rid]-log[chosen][rid],**race_features(r)) for rid,r in races.items()])
    cols=[k for k in d if k not in ("rid","date","stage","gain")]
    tr=d[d.stage=="discover"];va=d[d.stage=="validation"];te=d[d.stage=="test"]
    trees=[]
    for depth in (1,2,3,4):
        for fraction in (.03,.06,.12):
            m=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=max(40,int(len(tr)*fraction)),random_state=42).fit(tr[cols],tr.gain)
            trees.append((float(np.mean((m.predict(va[cols])-va.gain)**2)),depth,fraction,m))
    _,depth,fraction,m=min(trees,key=lambda x:x[:3]);d["leaf"]=m.apply(d[cols]);leafs=sorted(d.leaf.unique())
    confirmed=[];rules={}
    for leaf in leafs:
        x={s:gap_stats(d[(d.stage==s)&(d.leaf==leaf)]) for s in ("discover","validation","test")}
        # Validation alone defines candidate set; test only checks persistence.
        v=x["validation"];a=x["discover"]
        ok=bool(v["races"]>=100 and a["gain"]>0 and v["gain"]>0 and v["p"]*len(leafs)<.05)
        if ok:confirmed.append(int(leaf))
        rules[int(leaf)]={"stats":x,"validation_selected":ok,"test_positive":bool(x["test"]["gain"] is not None and x["test"]["gain"]>0 and x["test"]["p"]*len(leafs)<.05)}
    report["conditions"]={"tree":export_text(m,feature_names=cols,decimals=6),"depth":depth,"leaf_fraction":fraction,"selected_leaves":confirmed,"leaves":rules}
    print("CLEAN_CONDITIONS",json.dumps(report["conditions"]),flush=True)
    pay=payments(set(races));eligible=set(d.loc[d.leaf.isin(confirmed),"rid"]);records=[]
    for rid,r in races.items():
        if stage(r["date"]) not in ("validation","test"):continue
        ts=list(permutations(r["cars"],3));a=aggregate(r,ts,pred[chosen][rid])
        for kind in BET:
            y=verified(r,kind,pay[rid].get(kind,set()))
            if y is None:continue
            k=BOUNDS[kind][0]
            for mode in ("market_popularity","corrected_rank"):
                if mode=="market_popularity":ranked=sorted(market_probabilities(r,kind),key=lambda t:(-market_probabilities(r,kind)[t],t))
                else:ranked,_,_=rank_candidates(r,a[kind],kind)
                if len(ranked)<k:continue
                records.append(dict(rid=rid,date=r["date"],stage=stage(r["date"]),kind=kind,mode=mode,selected=rid in eligible,points=k,payout=sum(y.get(t,0) for t in ranked[:k])))
    z=pd.DataFrame(records)
    for kind in BET:
        report["tickets"][kind]={}
        for mode in ("market_popularity","corrected_rank"):
            q=z[(z.kind==kind)&(z.mode==mode)]
            report["tickets"][kind][mode]={s:{key:payout_metrics(a.to_dict("records")) for key,a in (("all",v),("selected",v[v.selected]))} for s,v in q.groupby("stage")}
        print("CLEAN_TICKET",kind,json.dumps(report["tickets"][kind]),flush=True)
    d.to_csv(DEST/"race_probability_gain.csv.gz",index=False,compression="gzip");z.to_csv(DEST/"fixed_unit_results.csv.gz",index=False,compression="gzip")
    save(DEST/"report.json",report);print("CLEAN_DONE",flush=True)
if __name__=="__main__":main()
