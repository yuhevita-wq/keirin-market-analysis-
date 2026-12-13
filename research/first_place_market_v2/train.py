"""New market-relative winner capture research. One rider or abstain.
Outcome odds are labels only; full market book is archived final odds.
No previous winner model, betting strategy or ticket construction.
"""
import itertools,json,gzip,csv,math,zipfile,io
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit,logit
from raw_features import ROOT,DATA,OUT,load,features

BANDS=(0,10,20,30,50,100)
COVER=(.5,.3,.2,.1,.05,.03,.01)
TRAIN_END="2026-01-01";VAL_END="2026-04-01";TEST_END="2026-07-01"
EPS=1e-6
audit=Counter()

def market(df,days):
    cards={rs[0]["race_id"]:rs for day,rr in days.items() if "2025-04-01"<=day<TEST_END for rs in rr}
    records=[]
    seen=set()
    for y in (2025,2026):
        with gzip.open(DATA/f"odds_only/odds_{y}.jsonl.gz","rt",encoding="utf-8") as f:
            for ln in f:
                r=json.loads(ln);rid=str(r["race_id"])
                if rid not in cards:continue
                if rid in seen:raise RuntimeError("duplicate odds "+rid)
                seen.add(rid)
                rs=cards[rid];cars=tuple(sorted(int(x["car_no"]) for x in rs))
                try:
                    book={tuple(map(int,k.split("-"))):float(v) for k,v in r["odds"]["3連単"].items()}
                except (ValueError,KeyError,TypeError):audit["malformed_book"]+=1;continue
                if set(book)!=set(itertools.permutations(cars,3)) or any(not math.isfinite(x) or x<1 for x in book.values()):
                    audit["incomplete_book_or_car_mismatch"]+=1;continue
                podium=tuple([int(x["car_no"]) for x in rs if x["finish_position"]==str(p)] for p in (1,2,3))
                if any(len(x)!=1 for x in podium):audit["nonunique_podium"]+=1;continue
                actual=tuple(x[0] for x in podium)
                if actual not in book:audit["missing_winning_combo"]+=1;continue
                prices=np.array(list(book.values()),dtype=float)
                combos=np.array(list(book),dtype=int)
                inv=1/prices; z=inv.sum(); prob=inv/z
                masses=np.array([prob[combos[:,0]==c].sum() for c in cars])
                for i,c in enumerate(cars):
                    m=combos[:,0]==c
                    conditional=prob[m]/masses[i]
                    order=np.argsort(prices[m]); sorted_prices=prices[m][order];cum=conditional[order].cumsum()
                    row={"race_id":rid,"car":c,"actual_tri":book[actual],"qwin":float(masses[i]),
                         "market_rank":int(1+(masses>masses[i]).sum()),"m_max":float(masses.max()),
                         "m_gap":float(masses[i]-max(masses[j] for j in range(len(cars)) if j!=i)),
                         "m_entropy":float(-(masses*np.log(masses)).sum()),"m_overround":float(z),
                         "m_cond_median":float(sorted_prices[np.searchsorted(cum,.5)]),
                         "m_cond_min":float(sorted_prices[0]),
                         "m_cond_logmean":float(np.dot(conditional,np.log(prices[m]))),
                         "m_second_max":float(max(conditional[combos[m,1]==other].sum() for other in cars if other!=c))}
                    for t in BANDS[1:]:
                        row[f"qevent_{t}"]=float(prob[m & (prices>=t)].sum())
                        row[f"m_cond_{t}"]=row[f"qevent_{t}"]/row["qwin"]
                    records.append(row)
                audit["complete_matched_market_races"]+=1
    m=pd.DataFrame(records)
    d=df.merge(m,on=["race_id","car"],how="inner",validate="one_to_one").sort_values(["date","race_id","car"]).reset_index(drop=True)
    assert d.race_id.nunique()==audit["complete_matched_market_races"]
    assert np.allclose(d.groupby("race_id").qwin.sum(),1)
    assert (d.groupby("race_id").y.sum()==1).all()
    audit["card_races_before_market_join"]=len(cards)
    print("market audit",dict(audit),flush=True)
    return d

def fit_winner(tr,fu,cols):
    # Explicit race-conditional softmax likelihood with log market probabilities as offset.
    sizes=tr.groupby("race_id",sort=False).size().to_numpy()
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    y=tr.y.to_numpy(dtype=float)
    def softmax(raw):
        mx=np.maximum.reduceat(raw,starts)
        ex=np.exp(raw-np.repeat(mx,sizes))
        return ex/np.repeat(np.add.reduceat(ex,starts),sizes)
    def objective(raw,dataset):
        p=softmax(raw)
        return p-y,np.maximum(2*p*(1-p),1e-5)
    ds=lgb.Dataset(tr[cols],label=y,init_score=np.log(tr.qwin.to_numpy()))
    params={"objective":objective,"verbosity":-1,"learning_rate":.035,"num_leaves":15,
            "min_data_in_leaf":150,"lambda_l2":20,"num_threads":2,"seed":233,
            "feature_fraction":.85}
    model=lgb.train(params,ds,num_boost_round=220)
    delta=model.predict(fu[cols],raw_score=True)
    return delta,model

def norm_prob(d,delta):
    x=np.log(d.qwin)+delta
    e=np.exp(x-x.groupby(d.race_id).transform("max"))
    return e/e.groupby(d.race_id).transform("sum")

def fit_conditional(tr,fu,cols,t):
    # Train only true winners: P(result trifecta payout >= t | this rider wins).
    # Market conditional probability is the offset; no realized payout in features.
    tr=tr[tr.y==1].copy()
    q=tr[f"m_cond_{t}"].clip(EPS,1-EPS).to_numpy()
    y=(tr.actual_tri>=t).astype(int).to_numpy()
    def obj(raw,ds):
        p=expit(raw)
        return p-y,np.maximum(p*(1-p),1e-5)
    ds=lgb.Dataset(tr[cols],label=y,init_score=logit(q))
    model=lgb.train({"objective":obj,"verbosity":-1,"learning_rate":.035,"num_leaves":9,
        "min_data_in_leaf":100,"lambda_l2":20,"num_threads":2,"seed":234},ds,num_boost_round=160)
    qf=fu[f"m_cond_{t}"].to_numpy()
    pred=expit(logit(np.clip(qf,EPS,1-EPS))+model.predict(fu[cols],raw_score=True))
    return np.where(qf<=0,0,np.where(qf>=1,1,pred))

def actual_exacta(ids,days):
    results={rs[0]["race_id"]:tuple([int(r["car_no"]) for r in rs if r["finish_position"]==str(p)] for p in (1,2)) for rr in days.values() for rs in rr if rs[0]["race_id"] in ids}
    val=defaultdict(set)
    def consume(rows):
        for r in rows:
            rid=r.get("race_id")
            if rid not in results or r.get("bet_code")!="exacta":continue
            if r.get("status","") not in ("paid",""):continue
            try:combo=tuple(map(int,r["combination"].split("-")));v=int(r["payout_yen"])/100
            except (ValueError,KeyError):continue
            if len(combo)==2 and all(len(x)==1 for x in results[rid]) and combo==tuple(x[0] for x in results[rid]) and v>0:val[rid].add(v)
    for pat in ("2026_h1/**/payouts.csv","a_class_12/2026*/payouts.csv","a3_challenge/2026*/payouts.csv","rider_condition_gap_2026/**/payouts.csv"):
        for p in DATA.glob(pat):
            with p.open(encoding="utf-8-sig") as f:consume(csv.DictReader(f))
    for p in DATA.glob("grade_races/**/*.zip"):
        if "2026" not in str(p):continue
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.rsplit("/",1)[-1]=="payouts.csv":
                    with z.open(n) as b,io.TextIOWrapper(b,encoding="utf-8-sig") as f:consume(csv.DictReader(f))
    return {rid:next(iter(v)) for rid,v in val.items() if len(v)==1}

def top(d,score,eligible=None):
    x=d.copy()
    x["selection_score"]=score
    if eligible is not None:x=x[eligible]
    return x.sort_values(["race_id","selection_score","car"],ascending=[True,False,True]).drop_duplicates("race_id")

def payout_summary(x):
    d=x.dropna()
    return {"n":len(d),"mean":float(d.mean()) if len(d) else None,"median":float(d.median()) if len(d) else None,
        "under5":float((d<5).mean()) if len(d) else None,"under10":float((d<10).mean()) if len(d) else None,
        "atleast30":float((d>=30).mean()) if len(d) else None}

def measure(x,total,t,marketfav,marketevent):
    n=len(x); hit=x.y.astype(bool); event=hit&(x.actual_tri>=t)
    q=x.qwin;qe=x["qevent_"+str(t)] if t else q
    fav=marketfav.reindex(x.race_id); mev=marketevent.reindex(x.race_id)
    favhit=fav.y.to_numpy()==1; mehit=mev.y.to_numpy()==1; high=x.actual_tri.to_numpy()>=t
    return {"selected":n,"total":total,"coverage":n/total,"hits":int(hit.sum()),
      "capture":float(hit.mean()) if n else None,"event_hits":int(event.sum()),
      "joint_capture":float(event.mean()) if n else None,"market_expected_hits":float(q.sum()),
      "market_expected_event_hits":float(qe.sum()),"excess_winner_hits":float(hit.sum()-q.sum()),
      "excess_event_hits":float(event.sum()-qe.sum()),"market_favorite_hits_same_races":int(favhit.sum()),
      "market_event_choice_hits_same_races":int((mehit&high).sum()),
      "market_favorite_event_hits_same_races":int((favhit&high).sum()),
      "different_from_market_favorite":int((x.car.to_numpy()!=fav.car.to_numpy()).sum()),
      "nonfavorite_hits":int((hit&(x.market_rank>1)).sum()),
      "market_rank_counts":{str(k):int(v) for k,v in x.market_rank.value_counts().items()},
      "hit_exacta":payout_summary(x.loc[hit,"actual_exacta"]),
      "hit_trifecta":payout_summary(x.loc[hit,"actual_tri"]),
      "selected_trifecta":payout_summary(x.actual_tri)}

def run():
    days,raw_audit=load()
    df=features({d:r for d,r in days.items() if d<TEST_END})
    d=market(df,days)
    tr=d[d.date<TRAIN_END].copy()
    fu=d[d.date>=TRAIN_END].copy().reset_index(drop=True)
    assert tr.race_id.nunique()>2000 and fu.race_id.nunique()>1000
    cols=[c for c in d if c.startswith(("ctx_","individual_","history_","recent_","relative_","match_","line_","m_"))]+["qwin","market_rank"]
    # Two independently fitted market-offset models, no old model parameters.
    for mode in ("full","no_market_context"):
        use=cols if mode=="full" else [c for c in cols if not c.startswith("m_") and c not in ("qwin","market_rank")]
        delta,model=fit_winner(tr,fu,use)
        fu["pwin_"+mode]=norm_prob(fu,delta)
        model.save_model(str(OUT/f"winner_{mode}.txt"))
        print("winner fitted",mode,len(use),flush=True)
    for t in BANDS:
        if t==0:
            fu["qevent_0"]=fu.qwin
            for mode in ("full","no_market_context"):fu[f"joint_{mode}_0"]=fu["pwin_"+mode]
        else:
            cond=fit_conditional(tr,fu,cols,t)
            for mode in ("full","no_market_context"):fu[f"joint_{mode}_{t}"]=fu["pwin_"+mode]*cond
        print("conditional fitted",t,flush=True)
    exacta=actual_exacta(set(fu.race_id),days)
    fu["actual_exacta"]=fu.race_id.map(exacta)
    val=fu[fu.date<VAL_END];test=fu[fu.date>=VAL_END]
    nv=val.race_id.nunique();nt=test.race_id.nunique()
    assert nv>500 and nt>500
    report={"method":"market-offset conditional likelihood; no inherited models","market":"normalized reciprocal complete final trifecta odds summed by first rider; not win-pool odds",
        "time_warning":"final archival odds only; not guaranteed before deadline",
        "raw_audit":dict(raw_audit),"market_audit":dict(audit),"train_races":tr.race_id.nunique(),"validation_races":nv,"test_races":nt,
        "train_period":["2025-04-01","2025-12-31"],"validation_period":["2026-01-01","2026-03-31"],"test_period":["2026-04-01","2026-06-30"],
        "all_methods":{},"selected_by_validation":{}}
    # Validate probabilities on all races; no outcome-based eligibility.
    for tag in ("qwin","pwin_full","pwin_no_market_context"):
        report.setdefault("winner_log_loss",{})[tag]=float(-np.log(test.loc[test.y==1,tag].clip(EPS)).mean())
    logs=[]
    for t in BANDS:
        qcol=f"qevent_{t}"
        vfav=top(val,val.qwin).set_index("race_id");tfav=top(test,test.qwin).set_index("race_id")
        vme=top(val,val[qcol]).set_index("race_id");tme=top(test,test[qcol]).set_index("race_id")
        configs={"market_only":(qcol,"joint",None)}
        for mode in ("full","no_market_context"):
            for score in ("joint","excess","winner_excess"):
                for cap in (None,.50,.35):
                    configs[f"{mode}/{score}/qcap_{cap}"]=(mode,score,cap)
        def choices(d,cfg):
            mode,score,cap=cfg
            if mode==qcol:s=d[qcol]
            else:
                jp=d[f"joint_{mode}_{t}"]
                if score=="joint":s=jp
                elif score=="excess":s=jp-d[qcol]
                else:s=(d["pwin_"+mode]-d.qwin)*(jp/d["pwin_"+mode].clip(EPS))
            elig=None if cap is None else d.qwin<=cap
            return top(d,s,elig)
        # Predeclare both objectives: highest joint hit rate and greatest
        # observed joint excess above market expectation. Select on validation only.
        best={}
        all_rows={}
        for tag,cfg in configs.items():
            vc=choices(val,cfg);tc=choices(test,cfg)
            perf=[]
            for c in COVER:
                k=int(math.ceil(nv*c))
                if len(vc)<k:continue
                th=float(vc.selection_score.nlargest(k).min())
                vs=vc[vc.selection_score>=th];ts=tc[tc.selection_score>=th]
                vm=measure(vs,nv,t,vfav,vme);tm=measure(ts,nt,t,tfav,tme)
                item={"method":tag,"coverage_target":c,"threshold":th,"validation":vm,"test":tm}
                perf.append(item)
                if tag=="market_only" or len(vs)<30:continue
                for objective,value in (("joint_precision",vm["joint_capture"]),("market_excess",vm["excess_event_hits"]/len(vs))):
                    key=(c,objective)
                    if key not in best or value>best[key][0]:
                        best[key]=(value,item,ts)
            all_rows[tag]=perf
        report["all_methods"][str(t)]=all_rows
        chosen={}
        for (c,objective),(_,item,ts) in best.items():
            key=f"{c}/{objective}"
            chosen[key]=item
            for r in ts.itertuples():
                logs.append({"band":t,"target_coverage":c,"objective":objective,"method":item["method"],
                    "race_id":r.race_id,"date":r.date,"car":r.car,"name":r.name,"hit":r.y,
                    "actual_tri":r.actual_tri,"actual_exacta":r.actual_exacta,"qwin":r.qwin,
                    "market_rank":r.market_rank,"score":r.selection_score})
        report["selected_by_validation"][str(t)]=chosen
        print("tested band",t,"configs",len(configs),"validation choices",len(chosen),flush=True)
    (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    pd.DataFrame(logs).to_csv(OUT/"selected_holdout.csv.gz",index=False,compression="gzip")
    fu[["race_id","date","car","y","qwin","pwin_full","pwin_no_market_context","actual_tri","actual_exacta","market_rank"]].to_csv(OUT/"all_holdout_riders.csv.gz",index=False,compression="gzip")
    print("FINISHED",nv,nt,report["winner_log_loss"],flush=True)
if __name__=="__main__":run()
