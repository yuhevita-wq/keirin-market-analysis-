"""Discover selective, independently reproducible historical market discrepancies.
No inherited model, no global accuracy objective, no live betting or production writes.
Only the preceding study's raw CSV/ZIP reader is reused.
"""
import collections, gzip, io, json, math, os, re, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import train as raw

OUT=Path("edge-study-output");OUT.mkdir(exist_ok=True)
SEED=20261211
MARKETS={"trio":"3連複","trifecta":"3連単"}
MODES=("market","individual","interaction")
BOUND1="2025-01-01";BOUND2="2025-04-01";BOUND3="2025-07-01";BOUND4="2026-01-01";END="2026-07-01"
# Prospective research gates, not claims of profitability.
MIN_RACES=100;MIN_HIT_RACES=10;MATERIAL=1.10
CONFIGS=[(4,40.),(6,100.)]
COVER=collections.Counter();SOURCES=[];RNG=np.random.default_rng(SEED)
def key(s,market):
    a=tuple(map(int,re.findall(r"\d+",str(s))))
    if len(a)!=3 or len(set(a))!=3 or not all(1<=x<=9 for x in a):return None
    return tuple(sorted(a)) if market=="trio" else a
def payout_reader(f):
    return pd.read_csv(f,dtype=str,keep_default_na=False,encoding="utf-8-sig",usecols=lambda c:c in ("race_id","bet_code","combination","payout_yen","status"))
def payouts():
    found=collections.defaultdict(set)
    def consume(df,source):
        if not {"race_id","bet_code","combination","payout_yen"}<=set(df):return
        d=df[df.bet_code.isin(MARKETS)]
        if "status" in d:d=d[d.status=="paid"]
        for rid,m,sel,p in zip(d.race_id,d.bet_code,d.combination,d.payout_yen):
            k=key(sel,m)
            try:y=int(p.replace(",",""))
            except ValueError:continue
            if k and y>0:found[(rid,m)].add((k,y))
        SOURCES.append({"payout_source":source,"rows":len(d)})
    for root in raw.ROOTS+["recovered_result_labels_v1"]:
        for p in sorted((Path("data")/root).rglob("payouts.csv*")):
            if p.name not in ("payouts.csv","payouts.csv.gz"):continue
            try:consume(payout_reader(p),str(p))
            except Exception as e:SOURCES.append({"payout_source":str(p),"error":str(e)})
    for p in sorted(Path("data/grade_races").rglob("*.zip")):
        try:
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if Path(n).name in ("payouts.csv","payouts.csv.gz"):
                        with z.open(n) as b:
                            f=gzip.GzipFile(fileobj=b) if n.endswith(".gz") else b
                            consume(payout_reader(f),str(p)+":"+n)
        except Exception as e:SOURCES.append({"payout_source":str(p),"error":str(e)})
    COVER["payout_keys"]=len(found);COVER["multiple_or_conflicting_payout_keys"]=sum(len(v)!=1 for v in found.values())
    return {k:next(iter(v)) for k,v in found.items() if len(v)==1}
def load_books(year):
    p=Path("data/odds_only")/f"odds_{year}.jsonl.gz"
    if not p.exists():return {}
    out={}
    with gzip.open(p,"rt",encoding="utf-8") as f:
        for line in f:
            obj=json.loads(line);rid=str(obj["race_id"])
            if rid in out:raise ValueError("duplicate market id")
            out[rid]=line
    return out
def val(x,missing=-999.):
    return np.nan_to_num(np.asarray(x,dtype=float),nan=missing,posinf=missing,neginf=missing)
def average(x):
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan
def maximum(x):
    return float(np.nanmax(x)) if np.isfinite(x).any() else np.nan
def rate(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=np.isfinite(a)&np.isfinite(b)&(b>0))
def ranks(a):
    return pd.Series(a).rank(ascending=False,method="average",na_option="keep").to_numpy()
class History:
    def __init__(self):
        self.rider={};self.pair={}
    def get(self,k):
        n,s=self.rider.get(k,(0,0.));return n,s/(n+10)
    def relation(self,src,dst,rel):
        if src<0 or dst<0:return 0,0.
        n,s=self.pair.get((src,dst,rel),(0,0.))
        return n,s/(n+8)
    def update(self,items):
        # All races on a day use the same prior-day snapshot.
        for ids,residual,relations,centered in items:
            for i,k in enumerate(ids):
                if k<0 or not np.isfinite(residual[i]):continue
                n,s=self.rider.get(k,(0,0.));self.rider[k]=(n+1,s+float(residual[i]))
                for j,l in enumerate(ids):
                    if i==j or l<0:continue
                    rk=(l,k,int(relations[i,j]));n,s=self.pair.get(rk,(0,0.))
                    self.pair[rk]=(n+1,s+float(centered[i]))
def race_features(g,h):
    n=len(g);cars=g.car_no.astype(int).to_numpy();ids=g.identity_num.to_numpy()
    line=g.line_id.to_numpy(float);pos=g.line_position.to_numpy(float);sz=g.line_size.to_numpy(float)
    score=g.score.to_numpy(float);sr=ranks(score)
    starts=g[["first_count","second_count","third_count","outside_count"]].sum(axis=1,min_count=4).to_numpy(float)
    b=rate(g.b_count.to_numpy(float),starts);s=rate(g.s_count.to_numpy(float),starts)
    escape=rate(g.nige_count.to_numpy(float),starts);mk=rate(g.makuri_count.to_numpy(float),starts)
    chase=rate(g.sashi_count.to_numpy(float),starts);mark=rate(g.mark_count.to_numpy(float),starts)
    known=np.isfinite(line[:,None])&np.isfinite(line[None,:])
    rel=np.where(known,(line[:,None]==line[None,:]).astype(int),-1)
    np.fill_diagonal(rel,-2)
    hist=np.array([h.get(k) for k in ids])
    own=np.column_stack([score,sr,g.age,g.term,g.gear,b,s,escape,mk,chase,mark,g.win_rate,g.top2_rate,g.top3_rate,np.log1p(hist[:,0]),hist[:,1]])
    own_names="score score_rank age term gear B_per_start S_per_start escape_per_start makuri_per_start chase_per_start mark_per_start win_rate top2_rate top3_rate prior_n_log prior_score_rank_residual".split()
    past=np.zeros((n,n));pc=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if i!=j:pc[i,j],past[i,j]=h.relation(ids[j],ids[i],int(rel[i,j]))
    context=[]
    for i in range(n):
        team=rel[i]==1;rivals=rel[i]==0;other=np.arange(n)!=i
        # All statistics use announced composition only, not current result.
        context.append([float(np.isfinite(line[i])),pos[i],sz[i],team.sum(),rivals.sum(),
            maximum(score[team])-score[i],maximum(score[rivals])-score[i],
            average(b[team]),maximum(b[rivals]),average(b[rivals]),maximum(mk[rivals]),
            np.sum(np.isfinite(b[rivals])&(b[rivals]>b[i])) if np.isfinite(b[i]) else np.nan,
            average(past[i,other]),maximum(past[i,other]),float(np.min(past[i,other])),
            average(past[other,i]),maximum(past[other,i]),float(np.min(past[other,i])),
            np.log1p(pc[i,other].sum()),np.log1p(pc[other,i].sum())])
    context=np.asarray(context)
    ctx_names="line_known line_position line_size teammates rivals teammate_best_score_gap rival_best_score_gap teammate_B_mean rival_B_max rival_B_mean rival_makuri_max rival_B_above_self incoming_mean incoming_max incoming_min outgoing_mean outgoing_max outgoing_min incoming_history_log outgoing_history_log".split()
    actual=g.finish_position.to_numpy(float)
    residual=(sr-actual)/max(1,n-1);centered=residual-hist[:,1]
    return (cars,own,own_names,context,ctx_names,rel,pos,score,b,mk,past,pc),(ids,residual,rel,centered)
def ticket_features(info,comb,odds,market):
    cars,own,on,ctx,cn,rel,pos,score,b,mk,past,pc=info;n=len(cars)
    lut={v:i for i,v in enumerate(cars)}
    ii=np.array([[lut[c] for c in t] for t in comb],dtype=int)
    if market=="trio":
        # Unordered selections receive a deterministic, result-independent ordering.
        sort_score=np.nan_to_num(score,nan=-999)
        order=np.argsort(-sort_score[ii],axis=1,kind="stable");ii=np.take_along_axis(ii,order,axis=1)
    odds=np.asarray(odds,dtype=float);count=len(odds)
    price_rank=pd.Series(odds).rank(method="average").to_numpy()/count
    X=[np.column_stack([np.log(odds),price_rank,np.full(count,n),np.full(count,np.sum(1/odds))])]
    names=["log_final_odds","market_price_percentile","field_size","book_inverse_sum"]
    cuts={"market":len(names)}
    for k in range(3):
        X.append(own[ii[:,k]]);names.extend(f"selected{k+1}_{v}" for v in on)
    cuts["individual"]=len(names)
    for k in range(3):
        X.append(ctx[ii[:,k]]);names.extend(f"selected{k+1}_{v}" for v in cn)
    for a,bidx in ((0,1),(0,2),(1,2)):
        i,j=ii[:,a],ii[:,bidx];r=rel[i,j]
        X.append(np.column_stack([r,np.where(r==1,pos[j]-pos[i],np.nan),score[i]-score[j],
          b[i]-b[j],mk[i]-mk[j],past[i,j],past[j,i],np.log1p(pc[i,j]),np.log1p(pc[j,i])]))
        names.extend(f"pair{a+1}{bidx+1}_{x}" for x in ("line_relation","position_gap_if_same","score_gap","B_gap","makuri_gap","j_to_i_history","i_to_j_history","j_to_i_n_log","i_to_j_n_log"))
    cuts["interaction"]=len(names)
    return val(np.column_stack(X)).astype(np.float32),names,cuts
def batches(d,pay,stop=END,count_coverage=False):
    h=History();book_year=None;books={}
    for date,day in d.groupby("race_date",sort=True):
        ds=str(date.date())
        if ds>=stop:break
        if book_year!=date.year:book_year=date.year;books=load_books(book_year)
        updates=[];out=collections.defaultdict(list)
        for rid,g in day.groupby("race_id",sort=False):
            info,up=race_features(g,h);updates.append(up)
            if count_coverage:COVER["raw_races_seen"]+=1
            if rid not in books:continue
            if count_coverage:COVER["card_and_market"]+=1
            book=json.loads(books[rid])["odds"];cars=set(info[0])
            winners=[]
            for r in (1,2,3):
                a=g.loc[g.finish_position==r,"car_no"].tolist()
                if len(a)!=1:break
                winners.append(int(a[0]))
            if len(winners)!=3:continue
            for m,jname in MARKETS.items():
                if (rid,m) not in pay:continue
                expected=tuple(sorted(winners)) if m=="trio" else tuple(winners)
                win,payout=pay[(rid,m)]
                if win!=expected:
                    if count_coverage:COVER["payout_result_mismatch_"+m]+=1
                    continue
                odds=book.get(jname,{})
                comb=[key(k,m) for k in odds];prices=np.array(list(odds.values()),dtype=float)
                n=len(cars);expected_count=math.comb(n,3) if m=="trio" else n*(n-1)*(n-2)
                if (len(comb)!=expected_count or len(set(comb))!=expected_count or
                    any(k is None or not set(k)<=cars for k in comb) or
                    win not in comb or not np.isfinite(prices).all() or (prices<1).any()):
                    if count_coverage:COVER["invalid_market_"+m]+=1
                    continue
                X,names,cuts=ticket_features(info,comb,prices,m)
                y=np.zeros(len(comb),np.float32);y[comb.index(win)]=payout/100.
                out[m].append((X,y,rid,names,cuts))
                if count_coverage:
                    COVER["joined_"+m]+=1;COVER["joined_"+m+"_"+str(date.year)]+=1
                    COVER["joined_"+m+"_field_"+str(n)]+=1
                    COVER["joined_"+m+"_class_"+"/".join(sorted(set(g.class_group)))]+=1
                    COVER["joined_"+m+"_line_"+str(bool(g.line_id.notna().all()))]+=1
        h.update(updates)
        yield ds,out
def sample(X,y,rng):
    # Include every actual winning selection; sample losers uniformly within
    # four price-rank strata with inverse inclusion probability weights.
    idx=list(np.flatnonzero(y>0));weights=[1.]*len(idx)
    lose=np.flatnonzero(y==0);rank=X[:,1]
    for a in range(4):
        sub=lose[(rank[lose]>a/4)&(rank[lose]<=(a+1)/4)]
        k=min(6,len(sub))
        if k:idx.extend(rng.choice(sub,k,replace=False));weights.extend([len(sub)/k]*k)
    return X[idx],y[idx],np.asarray(weights,np.float32)
def leaf_rules(tree,names):
    t=tree.tree_;out={}
    def visit(i,conditions):
        if t.children_left[i]<0:out[i]=conditions;return
        name=names[t.feature[i]];v=float(t.threshold[i])
        visit(t.children_left[i],conditions+[[name,"<=",v]])
        visit(t.children_right[i],conditions+[[name,">",v]])
    visit(0,[]);return out
def discovery(d,pay):
    samples=collections.defaultdict(list);info={}
    for ds,day in batches(d,pay,stop=BOUND1):
        for m,rows in day.items():
            if not rows:continue
            info[m]=(rows[0][3],rows[0][4])
            z=[sample(x,y,RNG) for x,y,*_ in rows]
            samples[m].append(tuple(np.concatenate([q[k] for q in z]) for k in range(3)))
    models={}
    for m,parts in samples.items():
        X,y,w=(np.concatenate([q[k] for q in parts]) for k in range(3))
        names,cuts=info[m];models[m]={}
        print("discovery",m,"sampled_rows",len(y),"weighted_tickets",float(w.sum()),"wins",int((y>0).sum()),flush=True)
        for mode in MODES:
            for depth,cap in CONFIGS:
                id=f"{mode}_d{depth}_cap{int(cap)}";cols=cuts[mode]
                tree=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=300,random_state=SEED)
                tree.fit(X[:,:cols],np.minimum(y,cap),sample_weight=w)
                models[m][id]=(tree,cols,leaf_rules(tree,names))
                print("trained",m,id,"leaves",tree.get_n_leaves(),flush=True)
        del X,y,w
    if set(models)!=set(MARKETS):raise RuntimeError("insufficient market training data")
    return models
def day_arrays(rows):
    X=np.concatenate([x for x,*_ in rows]);y=np.concatenate([y for _,y,*_ in rows])
    race=np.repeat(np.arange(len(rows)),[len(y) for _,y,*_ in rows])
    return X,y,race
# Each daily vector contains tickets, paid return units, unique races, hit races, max payout, hits.
def evaluate_day(rows,models):
    X,y,race=day_arrays(rows);res={}
    base=np.array([len(y),y.sum(dtype=float),len(rows),len(np.unique(race[y>0])),y.max(),(y>0).sum()],float)
    for mid,(tree,cols,rules) in models.items():
        l=tree.apply(X[:,:cols]);n=tree.tree_.node_count
        stake=np.bincount(l,minlength=n);paid=np.bincount(l,weights=y,minlength=n)
        pairs=np.unique(race*n+l);nr=np.bincount(pairs%n,minlength=n)
        wins=y>0;hp=np.unique(race[wins]*n+l[wins]);hr=np.bincount(hp%n,minlength=n)
        mx=np.zeros(n);np.maximum.at(mx,l,y)
        hits=np.bincount(l,weights=wins,minlength=n)
        for leaf in rules:res[(mid,int(leaf))]=np.array([stake[leaf],paid[leaf],nr[leaf],hr[leaf],mx[leaf],hits[leaf]],float)
    return res,base
def aggregate(days):
    if not days:return np.zeros(6)
    a=np.asarray(days,float);v=a.sum(0);v[4]=a[:,4].max();return v
def summary(days,boot=False):
    v=aggregate(days);t,p,r,hr,mx,h=v
    ans={"tickets":int(t),"return_yen":round(p*100),"stake_yen":int(t*100),"profit_yen":round((p-t)*100),
         "races":int(r),"hit_races":int(hr),"hits":int(h),"roi":float(p/t) if t else None,
         "race_hit_rate":float(hr/r) if r else None,"roi_without_largest_payout":float((p-mx)/t) if t else None}
    if boot and t and len(days)>1:
        a=np.asarray(days,float);rng=np.random.default_rng(SEED);out=[]
        for _ in range(2000):
            z=a[rng.integers(0,len(a),len(a))];den=z[:,0].sum()
            if den:out.append(z[:,1].sum()/den)
        ans["daily_cluster_ci95"]=np.quantile(out,[.025,.975]).tolist() if out else None
    return ans
def selected_rules(validation,models):
    selected={};rows=[]
    for m,mods in models.items():
        for mode in MODES:
            cand=[]
            for mid,(_,_,rules) in mods.items():
                if not mid.startswith(mode+"_"):continue
                for leaf,conditions in rules.items():
                    days=validation[m].get((mid,leaf),{})
                    q1=summary([v for ds,v in days.items() if ds<BOUND2]);q2=summary([v for ds,v in days.items() if ds>=BOUND2])
                    allv=summary(list(days.values()))
                    if not q1["roi"] or not q2["roi"]:continue
                    support=min(q1["races"],q2["races"])>=MIN_RACES and min(q1["hit_races"],q2["hit_races"])>=MIN_HIT_RACES
                    eligible=bool(support and min(q1["roi"],q2["roi"])>1 and allv["roi"]>=MATERIAL)
                    row={"market":m,"mode":mode,"model":mid,"leaf":int(leaf),"conditions":conditions,"q1":q1,"q2":q2,"validation":allv,"support":support,"eligible":eligible}
                    rows.append(row)
                    if support:cand.append(row)
            # Fixed single leaf per feature family/market; no stacking or test-based selection.
            if cand:
                chosen=max(cand,key=lambda r:(r["eligible"],min(r["q1"]["roi"],r["q2"]["roi"]),r["validation"]["roi"],r["validation"]["races"],-r["leaf"]))
                selected[(m,mode)]=chosen
    (OUT/"all_discovered_leaves.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    return selected
def main():
    d=raw.load().reset_index(drop=True)
    codes=pd.factorize(d.identity,sort=True)[0];d["identity_num"]=np.where(d.identity.eq(""),-1,codes)
    d=d.sort_values(["race_date","race_id","car_no"])
    pay=payouts()
    print("source_inventory",{"raw_races":int(d.race_id.nunique()),"payout_keys":len(pay)},flush=True)
    models=discovery(d,pay)
    validation=collections.defaultdict(lambda:collections.defaultdict(dict))
    baseline=collections.defaultdict(dict);test=collections.defaultdict(dict);sel=None
    # Re-run sequential histories; selection is frozen BEFORE evaluating any test outcomes.
    for ds,day in batches(d,pay,count_coverage=True):
        if ds<BOUND1:continue
        if ds>=BOUND3 and sel is None:
            sel=selected_rules(validation,models)
            (OUT/"locked_rules.json").write_text(json.dumps(list(sel.values()),ensure_ascii=False,indent=2))
            print("locked",json.dumps([{"market":v["market"],"mode":v["mode"],"eligible":v["eligible"],"validation_roi":v["validation"]["roi"],"races":v["validation"]["races"]} for v in sel.values()],ensure_ascii=False),flush=True)
        for m,rows in day.items():
            if not rows:continue
            if ds<BOUND3:
                result,b=evaluate_day(rows,models[m])
                for k,v in result.items():validation[m][k][ds]=v.tolist()
                baseline[m][ds]=b.tolist()
            else:
                selected_for_m={v["model"]:models[m][v["model"]] for (mm,_),v in sel.items() if mm==m}
                result,b=evaluate_day(rows,selected_for_m);baseline[m][ds]=b.tolist()
                for (mm,mode),v in sel.items():
                    if mm==m:test[(m,mode)][ds]=result[(v["model"],v["leaf"])].tolist()
    if sel is None:raise RuntimeError("test period absent")
    report={"status":"historical research only","coverage":dict(COVER),"raw_audit":raw.audit,
       "limits":["final odds not verified at actionable cutoff","historical cards as-of not independently certified","encrypted full race and other markets not decrypted","no real betting","sample-weighted direct-return tree discovery; exact full-ticket validation/test","associations, not causal interaction identification"],
       "gates":{"min_races_each_validation_half":MIN_RACES,"min_hit_races_each_validation_half":MIN_HIT_RACES,"material_roi":MATERIAL,"validation_both_halves_roi_above_one":True,"test_both_halves_roi_above_one":True,"test_pooled_daily_ci_lower_above_one":True},
       "all_ticket_baseline":{},"policies":[]}
    for m,days in baseline.items():
        report["all_ticket_baseline"][m]=summary([v for ds,v in days.items() if ds>=BOUND3],True)
    daily=[]
    for (m,mode),v in sel.items():
        days=test[(m,mode)];a=summary([x for ds,x in days.items() if ds<BOUND4],True);b=summary([x for ds,x in days.items() if ds>=BOUND4],True);total=summary(list(days.values()),True)
        monthly={mon:summary([x for ds,x in days.items() if ds.startswith(mon)]) for mon in sorted(set(ds[:7] for ds in days))}
        passed=bool(v["eligible"] and a["roi"] is not None and b["roi"] is not None and min(a["roi"],b["roi"])>1 and min(a["races"],b["races"])>=MIN_RACES and min(a["hit_races"],b["hit_races"])>=MIN_HIT_RACES and total["roi"]>=MATERIAL and total.get("daily_cluster_ci95",[0])[0]>1 and total["roi_without_largest_payout"]>1)
        row={**v,"test_2025_h2":a,"test_2026_h1":b,"test":total,"monthly":monthly,"passes_historical_gate":passed}
        report["policies"].append(row)
        for ds,x in days.items():daily.append([m,mode,ds,*x])
    pd.DataFrame(daily,columns=["market","mode","date","tickets","return_units","races","hit_races","max_payout_units","hits"]).to_csv(OUT/"test_daily.csv",index=False)
    (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str))
    (OUT/"payout_source_inventory.json").write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2))
    print("EDGE_DISCOVERY_RESULT",json.dumps({"coverage":dict(COVER),"baseline":report["all_ticket_baseline"],"policies":[{k:v for k,v in row.items() if k not in ("monthly","q1","q2")} for row in report["policies"]]},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
