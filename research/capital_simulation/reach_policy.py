"""Historical research only. Actual published payout labels; no live betting.
Fit ticket models, portfolio models and empirical transition distributions on
disjoint 2025 periods. Bellman objective is probability of hitting 100,000 yen.
All eligible markets compete per race; no forced bets, fixed daily cap or odds cutoff.
The approximate DP uses iid sampled race opportunities and 100-yen wealth bins.
Exact yen and conservative end-of-day settlement are used in evaluation.
"""
import csv,io,zipfile,json,math,re,itertools,unicodedata
from pathlib import Path
from collections import Counter,defaultdict
from datetime import date,timedelta
import numpy as np
from sklearn.tree import DecisionTreeRegressor,export_text
from rider_line import FIELDS, num, parse_line
ROOT=Path(__file__).resolve().parents[2]
OUT=Path("capital-reach-results")
MARKETS=("3連単","3連複","2車単","2車複","ワイド","2枠単","2枠複")
ORDERED={"3連単","2車単","2枠単"}
FRAME={"2枠単","2枠複"}
STARTS=(1000,5000);TARGET=100000;H=90;K=1000
POINTS=(2,3,4,5)
FIT_END="2025-07-01";PORT_END="2025-10-01";CAL_END="2026-01-01"
def sources():
    d=ROOT/"data"
    ds=list((d/"2025/s_class_f1_all_parts").glob("*"))+[d/"2025/s_class_yosen",d/"2026_h1/s_class_f1_all",d/"2026_h1/s_class_yosen",d/"2026_future_block1/s_class_f1_20260701_20260830"]
    for p in ("a_class_12","a3_challenge","rider_condition_2026_backfill","rider_condition_gap_2026"):
        ds.extend((d/p).glob("*"))
    for p in sorted(set(ds)):
        if all((p/(k+".csv")).is_file() for k in ("races","entries","payouts")):
            def read(k):
                with (p/(k+".csv")).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
            yield str(p.relative_to(ROOT)),{k:read(k) for k in ("races","entries","payouts")}
    zs=list((d/"grade_races/g1g2").glob("*2025*.zip"))+list((d/"grade_races/g3/2025").glob("*.zip"))+list((d/"grade_races/g3/2026_h1").glob("*.zip"))+list((d/"grade_races/g3/2026_h2").glob("*.zip"))
    for p in sorted(zs):
        with zipfile.ZipFile(p) as z:
            names=set(z.namelist())
            for r in sorted(names):
                if r.rsplit("/",1)[-1]!="races.csv":continue
                pre=r.rpartition("/")[0];pre=pre+"/" if pre else ""
                if not all(pre+k+".csv" in names for k in ("races","entries","payouts")):continue
                def read(k):
                    with z.open(pre+k+".csv") as f,io.TextIOWrapper(f,encoding="utf-8-sig") as h:return list(csv.DictReader(h))
                yield str(p.relative_to(ROOT))+"!"+pre,{k:read(k) for k in ("races","entries","payouts")}
def norm(s):return unicodedata.normalize("NFKC",str(s or "")).strip()
def frame(c):return c if c<=3 else (c-4)//2+4
def key(c,ordered):return tuple(c) if ordered else tuple(sorted(c))
def expected(f,n):
    a,b,c=f
    o={"3連単":{(a,b,c)},"3連複":{tuple(sorted(f))},"2車単":{(a,b)},"2車複":{tuple(sorted((a,b)))},"ワイド":set(itertools.combinations(sorted(f),2))}
    if n==9:o.update({"2枠単":{(frame(a),frame(b))},"2枠複":{tuple(sorted((frame(a),frame(b))))}})
    return o
def load():
    allr={};bad=set();audit=Counter();coverage=defaultdict(Counter)
    for src,data in sources():
        es=defaultdict(dict);ps=defaultdict(lambda:defaultdict(list))
        meta={r["race_id"]:r for r in data["races"] if "2025-01-01"<=r.get("race_date","")<="2026-10-31"}
        for r in data["entries"]:
            rid=r.get("race_id","")
            if rid not in meta:continue
            try:c=int(r["car_no"])
            except (ValueError,KeyError):continue
            v=np.array([num(r.get(k,"")) for k in FIELDS],np.float32)
            es[rid][c]=(v,norm(r.get("class")))
        for p in data["payouts"]:
            if p.get("race_id") in meta:ps[p["race_id"]][norm(p.get("ticket_type"))].append(p)
        for rid,r in meta.items():
            if rid in bad:continue
            e=es[rid];cars=sorted(e);n=len(cars);typ=norm(r.get("race_type"))
            if n not in (5,6,7,8,9) or cars!=list(range(1,n+1)):audit["incomplete_car_grid"]+=1;continue
            if any(e[c][1].startswith("L") for c in cars) or re.search("女子|ガールズ",typ):continue
            lines=parse_line(r.get("predicted_line_formation","") or "",cars)
            if not lines:audit["missing_line"]+=1;continue
            v=np.stack([e[c][0] for c in cars])
            if not np.isfinite(v[:,0]).all() or min(v[:,0])<=0:audit["missing_score"]+=1;continue
            day=r["race_date"];dt=norm(r.get("deadline") or r.get("start_time"))
            if not re.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?",dt):audit["missing_time"]+=1;continue
            hh,mm,*_=dt.split(":");dt=f"{int(hh):02d}:{int(mm):02d}"
            pay={}
            try:
                for m in MARKETS:
                    rr=ps[rid].get(m,[])
                    if not rr:raise ValueError("missing market")
                    if m in FRAME and n!=9:
                        if not all(x.get("status")=="not_offered" for x in rr):raise ValueError("unexpected frame format")
                        continue
                    d={}
                    for x in rr:
                        if x.get("status")!="paid":raise ValueError("abnormal payout")
                        raw=norm(x.get("combination"))
                        if not re.fullmatch(r"[1-9](?:[-=][1-9]){1,2}",raw):raise ValueError("bad combination")
                        k=key(tuple(map(int,re.split("[-=]",raw))),m in ORDERED)
                        p=int(str(x["payout_yen"]).replace(",",""))
                        if p<100 or p%10 or k in d:raise ValueError("invalid payout")
                        d[k]=p
                    pay[m]=d
                if len(pay["3連単"])!=1:raise ValueError("dead heat")
                finish=next(iter(pay["3連単"]))
                if len(finish)!=3 or len(set(finish))!=3 or not set(finish)<=set(cars):raise ValueError("finish")
                exp=expected(finish,n)
                if any(set(pay[m])!=ex for m,ex in exp.items()):raise ValueError("inconsistent payout markets")
            except (ValueError,KeyError,TypeError):
                audit["missing_or_abnormal_payout_excluded"]+=1;continue
            obj=(day,dt,rid,(cars,v,lines),pay)
            if rid in allr:
                old=allr[rid]
                if old[:2]!=obj[:2] or old[3][0]!=cars or old[3][2]!=lines or not np.allclose(old[3][1],v,equal_nan=True) or old[4]!=pay:
                    allr.pop(rid);bad.add(rid);audit["conflict_excluded"]+=1
                continue
            allr[rid]=obj
        audit["sources"]+=1
    rows=sorted(allr.values(),key=lambda x:x[:3])
    for d,_,_,_,p in rows:
        for m in p:coverage[d[:7]][m]+=1
    audit["usable_races"]=len(rows)
    print("REACH_DATA",json.dumps({"audit":dict(audit),"months":coverage},ensure_ascii=False),flush=True)
    return rows,dict(audit),{d:dict(c) for d,c in coverage.items()}
def rank(x):return np.array([1+(x>a).sum()+.5*((x==a).sum()-1) for a in x],np.float32)
def riders(card):
    cars,v,lines=card;n=len(cars)
    miss=~np.isfinite(v)
    med=np.array([np.median(v[~miss[:,i],i]) if (~miss[:,i]).any() else 0 for i in range(v.shape[1])])
    v=np.where(miss,med,v)
    ix={c:i for i,c in enumerate(cars)};g=np.zeros(n,int);pos=np.zeros(n);size=np.zeros(n);lead=np.zeros(n);avg=np.zeros(n)
    for j,l in enumerate(lines):
        ids=[ix[c] for c in l]
        for p,i in enumerate(ids):
            g[i]=j;pos[i]=p+1;size[i]=len(ids);lead[i]=v[ids[0],0];avg[i]=v[ids,0].mean()
    names=["score_rank","score_gap","age","term","S_rank","B_rank","escape_rank","sweep_rank","sashi_rank","mark_rank","win_rank","top2_rank","top3_rank","line_position","line_size","line_leader_rank","line_average_rank","missing_count"]
    R=np.column_stack([rank(v[:,0]),v[:,0]-v[:,0].max(),v[:,1],v[:,2],*[rank(v[:,j]) for j in range(3,12)],pos,size,rank(lead),rank(avg),miss.sum(axis=1)]).astype(np.float32)
    return R,g,names
def grids(card):
    cars,v,lines=card;n=len(cars);R,g,names=riders(card);out={}
    for arity,ordered in ((2,True),(2,False),(3,True),(3,False)):
        combos=list(itertools.permutations(range(n),arity) if ordered else itertools.combinations(range(n),arity))
        a=np.array(combos)
        if not ordered:
            # Preserve each rider's complete feature vector, sort by score rank;
            # stable car number is tie-breaker, not independently sorted columns.
            a=np.take_along_axis(a,np.argsort(R[a,0],axis=1,kind="stable"),axis=1)
        same=np.column_stack([(g[a[:,i]]==g[a[:,j]]).astype(float) for i,j in itertools.combinations(range(arity),2)])
        X=np.column_stack([R[a].reshape(len(a),-1),same,np.full(len(a),n),np.full(len(a),len(lines))]).astype(np.float32)
        keys=[tuple(cars[i] for i in t) for t in combos]
        ns=[f"r{i+1}_{f}" for i in range(arity) for f in names]+[f"same_line_{i+1}_{j+1}" for i,j in itertools.combinations(range(arity),2)]+["field_size","line_count"]
        out[(arity,ordered)]=(keys,X,ns)
    return out
def ticket_data(r):
    day,dt,rid,card,pay=r;g=grids(card)
    for m,p in pay.items():
        ordered=m in ORDERED;arity=3 if m.startswith("3") else 2
        keys,X,names=g[arity,ordered]
        if m in FRAME:
            group=defaultdict(list)
            for i,k in enumerate(keys):group[key(tuple(frame(c) for c in k),ordered)].append(i)
            keys=sorted(group);X=np.stack([X[group[k]].mean(axis=0) for k in keys]);names=["frame_mean_"+x for x in names]
        y=np.array([p.get(k,0) for k in keys],np.float32)
        if not set(p)<=set(keys):raise RuntimeError("payout not in candidate grid")
        yield m,keys,X,names,y
def target(y,scale):
    # Raw payout expectation and observed probability of positive/large payouts.
    return np.column_stack([y/scale,y>0,y>=1000,y>=5000,y>=10000,y>=100000]).astype(np.float32)
def train_tickets(rows):
    # Stream per market from the one input pass; release arrays after fitting.
    data=defaultdict(lambda:[[],[]]);names={}
    for r in rows:
        for m,keys,X,ns,y in ticket_data(r):
            data[m][0].append(X);data[m][1].append(y);names[m]=ns
    models={};scales={}
    for m,(xx,yy) in data.items():
        X=np.concatenate(xx);y=np.concatenate(yy);xx.clear();yy.clear()
        if (y>0).sum()<100:continue
        scale=max(100,float(np.median(y[y>0])))
        tree=DecisionTreeRegressor(max_depth=6,min_samples_leaf=300,random_state=17).fit(X,target(y,scale))
        models[m]=tree;scales[m]=scale
        print("TICKET_TRAIN",m,len(y),int((y>0).sum()),flush=True)
    return models,names,scales
def portfolios(r,models):
    for m,keys,X,ns,y in ticket_data(r):
        if m not in models:continue
        pred=models[m].predict(X)
        # Candidate generation uses learned return / hit / tail estimates, not odds.
        # Portfolio action learner later compares them using realized aggregate payouts.
        groups={("free",()):list(range(len(keys)))}
        for i,k in enumerate(keys):
            for anchor in (1,2):
                if anchor>=len(k):continue
                gs=(k[:anchor],) if m in ORDERED else itertools.combinations(k,anchor)
                for a in gs:groups.setdefault((f"anchor{anchor}",a),[]).append(i)
        pool={}
        for mode in range(pred.shape[1]):
            for k in POINTS:
                for fam in ("free","anchor1","anchor2"):
                    best=None;bestids=None
                    for (f,_),ix in groups.items():
                        if f!=fam or len(ix)<k:continue
                        ix=np.asarray(ix)
                        ids=ix[np.lexsort((ix,-pred[ix,1],-pred[ix,mode]))[:k]]
                        value=(float(pred[ids,mode].mean()),float(pred[ids,1].mean()))
                        if best is None or value>best:best=value;bestids=ids
                    if bestids is None:continue
                    z=tuple(sorted(map(int,bestids)))
                    if z in pool:continue
                    pool[z]=(fam,mode)
        for ids,(fam,mode) in pool.items():
            ix=np.array(ids);f=np.r_[X[ix].mean(axis=0),pred[ix].mean(axis=0),pred[ix].max(axis=0),len(ids),int(fam[-1]) if fam!="free" else 0,mode].astype(np.float32)
            yield m,len(ids),f,int(y[ix].sum()),fam,tuple(keys[i] for i in ids)
def train_portfolios(rows,models,scales):
    data=defaultdict(lambda:[[],[]])
    for r in rows:
        for m,k,x,y,fam,keys in portfolios(r,models):data[m][0].append(x);data[m][1].append(y)
    trees={}
    for m,(xx,yy) in data.items():
        X=np.stack(xx);y=np.array(yy);xx.clear();yy.clear()
        if len(y)<500:continue
        trees[m]=DecisionTreeRegressor(max_depth=4,min_samples_leaf=200,random_state=19).fit(X,target(y,scales[m]))
        print("PORTFOLIO_TRAIN",m,len(y),flush=True)
    return trees
def actions(r,models,trees):
    by=defaultdict(list)
    for m,k,x,y,fam,keys in portfolios(r,models):
        if m in trees:by[m].append((k,x,y,fam,keys))
    out=[]
    for m,ls in by.items():
        X=np.stack([a[1] for a in ls]);leaves=trees[m].apply(X);pred=trees[m].predict(X)
        # No future outcomes enter the choice. Reduce same leaf/cost alternatives
        # using the already trained ticket prediction and stable ticket order.
        best={}
        for j,(k,x,y,fam,keys) in enumerate(ls):
            g=(m,k,int(leaves[j]));score=float(pred[j,0])+float(x[-15])*1e-6 if len(x)>=15 else float(pred[j,0])
            if g not in best or score>best[g][0]:best[g]=(score,y,fam,keys)
        for g,(s,y,fam,keys) in best.items():out.append((g,y,fam,keys))
    return out
def calibrate(rows,models,trees):
    dist=defaultdict(list);opps=[];days=Counter()
    for r in rows:
        a=actions(r,models,trees)
        if not a:continue
        days[r[0]]+=1;opps.append([g for g,_,_,_ in a])
        for g,y,_,_ in a:dist[g].append(y)
    groups=sorted(g for g,v in dist.items() if len(v)>=30)
    if not groups:raise RuntimeError("no calibrated groups")
    ix={g:i for i,g in enumerate(groups)}
    hist=np.zeros((len(groups),K+1),float)
    for g,i in ix.items():
        # Quantize payouts down for planning only; exact yen used on test.
        hist[i]=np.bincount(np.minimum(K,np.array(dist[g])//100),minlength=K+1)/len(dist[g])
    avail=[sorted({ix[g] for g in a if g in ix}) for a in opps]
    avail=[a for a in avail if a]
    if not avail:raise RuntimeError("no eligible opportunities")
    rng=np.random.default_rng(31)
    # Deterministic representative subset for the iid opportunity approximation.
    sample=[np.array(avail[i],int) for i in rng.choice(len(avail),size=min(48,len(avail)),replace=False)]
    return groups,ix,hist,sample,max(1,round(len(opps)/92)),{str(g):len(dist[g]) for g in groups}
def solve(groups,hist,sample,rate):
    L=2048
    hp=np.fft.rfft(hist,n=L,axis=1).conj()
    costs=np.array([g[1] for g in groups]);wealth=np.arange(K+1)
    def qs(V):
        pad=np.ones(L);pad[:K+1]=V
        c=np.fft.irfft(hp*np.fft.rfft(pad),n=L,axis=1)
        q=np.take_along_axis(c,np.maximum(wealth[None,:]-costs[:,None],0),axis=1)
        q[wealth[None,:]<costs[:,None]]=-1
        return np.clip(q,-1,1)
    V=np.zeros(K+1);V[-1]=1
    values=[V.copy()];pol=[qs(V)]
    for day in range(1,H+1):
        for _ in range(rate):
            q=qs(V);nv=np.zeros_like(V)
            for a in sample:nv+=np.maximum(V,q[a].max(axis=0))
            nv/=len(sample)
            V=np.maximum.accumulate(np.clip(np.maximum(V,nv),0,1));V[-1]=1
        values.append(V.copy());pol.append(qs(V))
        if day%10==0:print("BELLMAN",day,float(V[10]),float(V[50]),flush=True)
    return np.array(values),np.array(pol,dtype=np.float32)
def prepare_eval(rows,models,trees,ix):
    by=defaultdict(list)
    for r in rows:
        aa=[(ix[g],y,fam,keys) for g,y,fam,keys in actions(r,models,trees) if g in ix]
        if aa:by[r[0]].append((r[1],r[2],aa))
    return by
def sim(by,groups,V,Q,first,days,initial):
    cash=initial;peak=initial;stake=paid=hits=nr=0;mix=Counter();families=Counter();details=Counter();end=first+timedelta(days=days-1);reached=False;reach=None;path=[]
    for d in range(days):
        day=first+timedelta(days=d);rest=cash;win=0;left=min(H,days-d)
        for _,rid,aa in by.get(day.isoformat(),[]):
            c=min(K,rest//100)
            if c<2:break
            vals=[float(Q[left-1,i,c]) if groups[i][1]*100<=rest else -1 for i,_,_,_ in aa]
            j=int(np.argmax(vals))
            if vals[j]<=V[left-1,c]+1e-10:continue
            i,p,fam,keys=aa[j];m,k,_=groups[i];cost=k*100
            rest-=cost;win+=p;stake+=cost;paid+=p;nr+=1;hits+=int(p>0);mix[m]+=1;families[f"{m}:{fam}:{k}"]+=1;details[i]+=1
        cash=rest+win;peak=max(peak,cash);path.append(cash)
        if cash>=TARGET:reached=True;reach=d+1;break
        if cash<200:break
    return dict(reached=reached,days_to_target=reach,ending=cash,peak=peak,stake=stake,payout=paid,races=nr,hits=hits,ruined=cash<200,market_mix=dict(mix),families=dict(families),group_counts=dict(details))
def summarize(sims):
    return dict(windows=len(sims),reached=sum(x["reached"] for x in sims),ruined=sum(x["ruined"] for x in sims),active=sum(x["races"]>0 for x in sims),median_ending=float(np.median([x["ending"] for x in sims])),max_peak=max(x["peak"] for x in sims),stake=sum(x["stake"] for x in sims),payout=sum(x["payout"] for x in sims))
def main():
    OUT.mkdir(exist_ok=True);rows,audit,cov=load()
    fit=[r for r in rows if r[0]<FIT_END];port=[r for r in rows if FIT_END<=r[0]<PORT_END];cal=[r for r in rows if PORT_END<=r[0]<CAL_END]
    if min(len(fit),len(port),len(cal))<500:raise RuntimeError("insufficient disjoint training data")
    print("REACH_SPLITS",len(fit),len(port),len(cal),flush=True)
    models,names,scales=train_tickets(fit);trees=train_portfolios(port,models,scales)
    groups,ix,hist,sample,rate,counts=calibrate(cal,models,trees)
    print("REACH_CALIBRATION",json.dumps({"groups":len(groups),"markets":sorted({g[0] for g in groups}),"opportunities_per_day":rate},ensure_ascii=False),flush=True)
    V,Q=solve(groups,hist,sample,rate)
    outputs={}
    for label,first,last in (("2026_H1",date(2026,1,1),date(2026,6,30)),("2026_Jul_Oct",date(2026,7,1),date(2026,10,31))):
        test=[r for r in rows if first.isoformat()<=r[0]<=last.isoformat()]
        if len(test)<500:
            outputs[label]={"status":"INSUFFICIENT_DATA","races":len(test)};print("REACH_TEST_UNAVAILABLE",label,len(test),flush=True);continue
        by=prepare_eval(test,models,trees,ix);out={}
        for initial in STARTS:
            starts=[];d=first
            while d+timedelta(days=H-1)<=last:starts.append(d);d+=timedelta(days=7)
            sims=[sim(by,groups,V,Q,d,H,initial) for d in starts]
            separate=[sim(by,groups,V,Q,d,H,initial) for d in starts[::13]]
            # Use explicit non-overlapping 90-day windows, including Jan and Apr 1.
            separate=[];d=first
            while d+timedelta(days=H-1)<=last:separate.append(sim(by,groups,V,Q,d,H,initial));d+=timedelta(days=H)
            out[str(initial)]={"overlapping_sensitivity":summarize(sims),"nonoverlap":summarize(separate),"continuous":sim(by,groups,V,Q,first,(last-first).days+1,initial),"paths":sims}
            print("REACH_RESULT",label,initial,json.dumps({k:v for k,v in out[str(initial)].items() if k!="paths"},ensure_ascii=False),flush=True)
        outputs[label]={"status":"COMPLETE","races":len(test),"evaluated_days":len(by),"results":out}
    summary={"status":"COMPLETE","real_money":False,"source":"actual paid receipts, not odds","audit":audit,"coverage":cov,"splits":{"ticket":len(fit),"portfolio":len(port),"calibration":len(cal)},"calibrated_markets":sorted({g[0] for g in groups}),"group_counts":counts,"models":{m:export_text(t,feature_names=names[m],decimals=3) for m,t in models.items()},"results":outputs,"limitations":["historical pre-race field snapshots not independently timestamp-certified","no intraday cash recycling; exact payout at day close","90-day window, 100 yen unit, 2-5 ticket candidates; not exhaustive portfolio search","finite horizon approximate Bellman iid race-opportunity model; calibration leaf minimum 30","H1 previously examined; H2 may have missing days/markets and used elsewhere","no real wager or profit guarantee"]}
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
