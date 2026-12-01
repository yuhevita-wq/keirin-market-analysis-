"""Phase 4: interpretable retrospective structural-return learning.
No live wagers. Price is a label only, never a predictor. Actual settled payouts
are not available for all matched races; final-price payout estimates are used.
"""
from phase1 import *
from rider_line import load_cards, FIELDS
from challenge import evaluate as old_evaluate, compact, simulate_active
from sklearn.tree import DecisionTreeRegressor, export_text
import itertools
OUT=Path("capital-structure-results")
FAMILIES=("free","one_anchor","two_anchor")
OBJECTIVES=("gross","log_gross")
POINTS=(2,3,4,5)
FRACTIONS=(.02,.10,.25,.50,1.)
CAPS=(1,2,4)
def rank(v):
    # average rank for ties, smaller means stronger
    return np.array([1+(v>x).sum()+.5*((v==x).sum()-1) for x in v],dtype=float)
def struct(card,ordered):
    cars,v,lines=card;n=len(cars)
    missing=~np.isfinite(v)
    for j in range(v.shape[1]):
        if missing[:,j].all():continue
    med=np.array([np.median(v[~missing[:,j],j]) if (~missing[:,j]).any() else 0 for j in range(v.shape[1])])
    v=np.where(missing,med,v)
    group=np.zeros(n,int);pos=np.zeros(n,int);size=np.zeros(n,int);lead=np.zeros(n);mean=np.zeros(n)
    ix={c:i for i,c in enumerate(cars)}
    for i,l in enumerate(lines):
        ids=[ix[c] for c in l]
        for j,c in enumerate(ids):
            group[c]=i;pos[c]=j+1;size[c]=len(ids);lead[c]=v[ids[0],0];mean[c]=v[ids,0].mean()
    # ranks, relative scores, raw published ability, and line roles
    R=np.column_stack([rank(v[:,0]),v[:,0]-v[:,0].max(),rank(v[:,11]),rank(v[:,9]),rank(v[:,4]),rank(v[:,3]),rank(v[:,5]),rank(v[:,6]),rank(v[:,7]),rank(v[:,8]),pos,size,rank(lead),rank(mean),v[:,1],v[:,2],missing.sum(axis=1)])
    names=["score_rank","score_gap_from_best","top3_rank","win_rate_rank","B_rank","S_rank","escape_rank","sweep_rank","sashi_rank","mark_rank","line_position","line_size","leader_score_rank","line_mean_score_rank","age","term","missing_fields"]
    combos=list(itertools.permutations(range(n),3) if ordered else itertools.combinations(range(n),3))
    a=np.array(combos);z=R[a]
    same=np.column_stack([group[a[:,i]]==group[a[:,j]] for i,j in ((0,1),(0,2),(1,2))]).astype(float)
    if ordered:
        X=np.column_stack([z.reshape(len(a),-1),same])
        names=[f"finish{p}_{nm}" for p in (1,2,3) for nm in names]+["same_line_12","same_line_13","same_line_23"]
    else:
        X=np.column_stack([np.sort(z,axis=1).reshape(len(a),-1),same.sum(axis=1),np.sum(pos[a]==1,axis=1)])
        names=[f"sorted{p}_{nm}" for p in (1,2,3) for nm in names]+["same_line_pairs","leader_count"]
    X=np.column_stack([X,np.full(len(a),n),np.full(len(a),len(lines))]).astype(np.float32)
    names+=["field_size","line_count"]
    keys=[("-" if ordered else "=").join(str(cars[i]) for i in c) for c in combos]
    return X,names,keys,combos
def iter_races(year,cards,stats):
    p=ROOT/f"data/odds_only/odds_{year}.jsonl.gz"
    with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==AUDIT["years"][str(year)]["sha256"]
    res,_=verified_results(year)
    with gzip.open(p,"rt") as f:
        for line in f:
            r=json.loads(line);rid=str(r["race_id"]);day=race_day(rid)
            if not day or rid not in cards or rid not in res:continue
            if year==2026 and day>"2026-06-30":continue
            if year==2025 and not day.startswith("2025"):continue
            finish=res[rid];card=cards[rid];data=[]
            try:
                for j,m in enumerate(M):
                    X,names,keys,combos=struct(card,j==0)
                    book=r["odds"][m]
                    if set(keys)!=set(book):raise ValueError("grid")
                    odds=np.array([book[k] for k in keys],dtype=float)
                    if not np.isfinite(odds).all() or odds.min()<1:raise ValueError("odds")
                    key="-".join(map(str,finish)) if j==0 else "=".join(map(str,sorted(finish)))
                    y=keys.index(key);pay=np.zeros(len(keys),np.float32);pay[y]=odds[y]
                    data.append((X,names,keys,combos,pay))
            except (ValueError,KeyError,TypeError):
                stats["invalid"]+=1;continue
            stats["usable"]+=1
            yield day,rid,data
def fit(cards):
    XX=[[],[]];YY=[[],[]];names=[None,None];count=0;s=Counter()
    for day,rid,data in iter_races(2025,cards,s):
        if day>="2025-09-01":continue
        count+=1
        for j,(X,n,keys,c,pay) in enumerate(data):
            XX[j].append(X);YY[j].append(pay);names[j]=n
    if count<500:raise RuntimeError("insufficient fit races")
    models={}
    for j,m in enumerate(M):
        X=np.concatenate(XX[j]);y=np.concatenate(YY[j]);XX[j].clear();YY[j].clear()
        models[m]={}
        hit=DecisionTreeRegressor(max_depth=5,min_samples_leaf=500,random_state=1).fit(X,(y>0).astype(float))
        for objective in OBJECTIVES:
            target=y if objective=="gross" else np.log1p(y)
            tree=DecisionTreeRegressor(max_depth=5,min_samples_leaf=1000,random_state=1).fit(X,target)
            models[m][objective]=(tree,hit)
            print("TREE",m,objective,export_text(tree,feature_names=names[j],decimals=3),flush=True)
        del X,y
    print("STRUCTURE_FIT_RACES",count,flush=True)
    return models,names,count
def groups_for(combos,ordered,family):
    if family=="free":return [list(range(len(combos)))]
    g=defaultdict(list)
    for i,c in enumerate(combos):
        if ordered:
            k=c[:1] if family=="one_anchor" else c[:2]
            g[k].append(i)
        else:
            for k in itertools.combinations(c,1 if family=="one_anchor" else 2):
                g[k].append(i)
    return list(g.values())
def best(groups,score,hit,k):
    bestkey=None;bestidx=None
    for g in groups:
        if len(g)<k:continue
        ix=np.asarray(g)
        order=ix[np.lexsort((ix,-hit[ix],-score[ix]))[:k]]
        key=(float(score[order].mean()),float(hit[order].mean()))
        if bestkey is None or key>bestkey:bestkey=key;bestidx=order
    return bestkey,bestidx
def predictions(cards,models,year):
    s=Counter();out=defaultdict(list)
    for day,rid,data in iter_races(year,cards,s):
        if year==2025 and day<"2025-09-01":continue
        for j,(X,names,keys,combos,pay) in enumerate(data):
            m=M[j];fam={f:groups_for(combos,j==0,f) for f in FAMILIES}
            for obj,(tree,hmodel) in models[m].items():
                score=tree.predict(X);hit=hmodel.predict(X);leaves=tree.apply(X)
                for f,g in fam.items():
                    for k in POINTS:
                        key,ix=best(g,score,hit,k)
                        if ix is None:continue
                        out[(m,obj,f,k)].append((day,key[0],rid,k*100,int(np.rint(100*pay[ix].sum())),m,tuple(map(int,leaves[ix])),tuple(keys[i] for i in ix)))
        s["evaluated"]+=1
    print("STRUCTURE_EVAL",year,json.dumps(dict(s)),flush=True)
    return out,dict(s)
def make_book(rows,cut,cap):
    d=defaultdict(list)
    for day,score,rid,cost,pay,m,leaf,keys in rows:
        if score>=cut:d[day].append((score,rid,cost,pay,m))
    for day in d:d[day]=sorted(d[day],key=lambda x:(-x[0],x[1]))[:cap]
    return d
def assess(b,year,initial,k):
    first=date(year,9,1) if year==2025 else date(year,1,1)
    last=date(year,12,31) if year==2025 else date(year,6,30)
    starts=[];d=first
    while d+timedelta(days=89)<=last:starts.append(d);d+=timedelta(days=7)
    sims=[simulate_active(b,d,d+timedelta(days=89),initial,k) for d in starts]
    avg=lambda a:float(np.mean(a))
    return {"windows":len(sims),"active_rate":avg([x["races"]>0 for x in sims]),"target_rate":avg([x["status"]=="reached" for x in sims]),"ruin_rate":avg([x["status"]=="below_minimum" for x in sims]),"positive_rate":avg([x["ending"]>initial for x in sims]),"median_ending":float(np.median([x["ending"] for x in sims])),"mean_ending":avg([x["ending"] for x in sims]),"max_ending":max(x["ending"] for x in sims),"progress":avg([min(1,math.log(max(x["peak"],initial)/initial)/math.log(TARGET/initial)) for x in sims]),"stake":sum(x["stake"] for x in sims),"payout":sum(x["payout"] for x in sims),"continuous":simulate_active(b,first,last,initial,k)}
def describe(rows,book):
    chosen={x[1] for v in book.values() for x in v}
    ls=Counter();examples=[]
    for day,s,rid,c,p,m,leaves,keys in rows:
        if rid in chosen:
            ls.update(leaves)
            if len(examples)<3:examples.append({"date":day,"race_id":rid,"tickets":keys})
    return {"candidate_races":len(chosen),"selected_ticket_leaf_counts":ls.most_common(5),"historical_examples_not_live_recommendations":examples}
def main():
    OUT.mkdir(exist_ok=True)
    cards,cs=load_cards()
    models,names,n=fit(cards)
    val,vs=predictions(cards,models,2025);test,ts=predictions(cards,models,2026)
    result={};grids={str(s):[] for s in STARTS}
    for key,rs in val.items():
        if not rs:continue
        m,obj,f,k=key
        scores=np.array([r[1] for r in rs])
        for frac in FRACTIONS:
            cut=float(np.quantile(scores,1-frac))
            for cap in CAPS:
                book=make_book(rs,cut,cap)
                for initial in STARTS:
                    met=assess(book,2025,initial,k)
                    if met["active_rate"]==1:
                        grids[str(initial)].append(dict(market=m,objective=obj,family=f,points=k,cut=cut,cap=cap,fraction=frac,validation=met))
    for initial in STARTS:
        grid=grids[str(initial)]
        if not grid:raise RuntimeError("no active validation")
        rank=lambda a:(a["validation"]["target_rate"],a["validation"]["progress"],a["validation"]["median_ending"],-a["validation"]["ruin_rate"])
        median=lambda a:(a["validation"]["median_ending"],a["validation"]["positive_rate"],a["validation"]["target_rate"])
        out={}
        for label,sel in (("challenge",max(grid,key=rank)),("median_reference",max(grid,key=median))):
            key=tuple(sel[x] for x in ("market","objective","family","points"))
            rs=test[key];book=make_book(rs,sel["cut"],sel["cap"])
            h=assess(book,2026,initial,sel["points"]);d=describe(rs,book)
            out[label]={"selected_2025":sel,"test_2026":h,"description":d}
            print("STRUCTURE_RESULT",initial,label,json.dumps(out[label],ensure_ascii=False),flush=True)
        result[str(initial)]=out
    trees={m:{obj:export_text(t,feature_names=names[j],decimals=3) for obj,(t,h) in models[m].items()} for j,m in enumerate(M)}
    summary=dict(status="COMPLETE",real_money=False,not_live_usable=True,final_price_payout_proxy=True,odds_not_features=True,markets=M,card_audit=cs,fit_races=n,val=vs,test=ts,results=result,trees=trees,validation_grids=grids,periods=["2025 Jan-Aug fit","2025 Sep-Dec policy selection","2026 H1 reused test"],overlapping_windows=True,validation_windows=5,coverage_limit="direct CSV, full score and lines only")
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
