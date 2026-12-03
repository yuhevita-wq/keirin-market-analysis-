"""Independent finals research v2. Only final podiums are supervised labels.
Uses v1 only for source ingestion, not features, models, thresholds or predictions."""
import train as src
import numpy as np
import json, math, itertools, re, time, os, gzip, urllib.request, tempfile
from pathlib import Path
from collections import Counter, defaultdict
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
import joblib

OUT=Path("finals_output_v2"); OUT.mkdir(exist_ok=True)
AUDIT={"sources":src.AUDIT,"exclusions":Counter(),"history":Counter(),"feature_blocks":{}}
BETS=src.BETS
FEATURES="age term gear score s_count b_count nige_count makuri_count sashi_count mark_count first_count second_count third_count outside_count win_rate top2_rate top3_rate".split()
GROUPS=["F1_A12","F1_S","F2_A12","F2_A3","G3","G2","G1","G1G2"]
PATTERNS=["111","112","121","122","123"]
FOLDS=[("2025-07-01","2026-01-01"),("2026-01-01","2026-04-01"),("2026-04-01","2026-07-01")]
HOLD="2026-07-01"
SEED=12603

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def norm(v):return src.norm(v)
def num(v):return src.num(v)
def ident(e):
    n=re.sub(r"\s+","",norm(e.get("player_name")))
    p=re.sub(r"\s+","",norm(e.get("prefecture")))
    t=norm(e.get("term"))
    return (n,p,t) if n and p and t else None
def meeting(rid):
    return rid[:10] if re.fullmatch(r"\d{16}",rid) else None
def line_map(r,es):
    s=norm(r.get("predicted_line_formation"))
    if not re.fullmatch(r"[1-9](?:-[1-9])*(?:/[1-9](?:-[1-9])*)*",s):return {}
    groups=[[int(c) for c in p.split("-")] for p in s.split("/")]
    flat=list(itertools.chain.from_iterable(groups))
    if len(flat)!=len(set(flat)) or set(flat)!=set(es):return {}
    return {c:(i,j+1,len(g)) for i,g in enumerate(groups) for j,c in enumerate(g)}
def entries_map(rows):
    out={}
    for e in rows:
        c=norm(e.get("car_no"))
        if not re.fullmatch("[1-9]",c) or int(c) in out:return {}
        out[int(c)]=e
    return out
def get_group(r,source):
    return src.group(r,source)
def collect(races,entries,results,payouts,source,where):
    # Keep other rounds only as dated historical context, never as training targets.
    allr={}; finals={}
    labels=Counter()
    for r in races:
        rid=str(r["race_id"]); labels[norm(r.get("race_type"))]+=1
        if rid in allr:raise ValueError("duplicate race "+rid)
        g=get_group(r,source)
        allr[rid]={"r":r,"group":g,"entries":[],"results":[],"payouts":[]}
        if g:finals[rid]=allr[rid]
    src.AUDIT["labels"][where]=dict(labels)
    for kind,rows in (("entries",entries),("results",results),("payouts",payouts)):
        for row in rows:
            rid=str(row.get("race_id"))
            if rid in allr and (kind!="payouts" or rid in finals):allr[rid][kind].append(row)
    meetings=defaultdict(list)
    for rid,z in allr.items():
        m=meeting(rid)
        if m:meetings[m].append((rid,z))
    for rid,z in finals.items():
        if rid in src.DATA:raise ValueError("cross-source duplicate final "+rid)
        date=norm(z["r"].get("race_date"))
        history=defaultdict(list)
        for pid,prev in meetings.get(meeting(rid),[]):
            pd=norm(prev["r"].get("race_date"))
            if not pd or not date or pd>=date:continue
            from datetime import date as dt
            try: delta=(dt.fromisoformat(date)-dt.fromisoformat(pd)).days
            except ValueError:continue
            if not 1<=delta<=8:continue
            pe=entries_map(prev["entries"])
            pr={int(norm(a["car_no"])):a for a in prev["results"] if re.fullmatch("[1-9]",norm(a.get("car_no")))}
            lm=line_map(prev["r"],pe)
            scores=[num(e.get("score")) for e in pe.values()]
            avg=safe_mean(scores)
            for c,e in pe.items():
                idn=ident(e)
                if not idn or c not in pr:continue
                rr=pr[c]; pos=num(rr.get("finish_position"))
                if not np.isfinite(pos):continue
                mates={ident(pe[q]) for q in pe if q!=c and c in lm and q in lm and lm[q][0]==lm[c][0]}
                history[idn].append({"date":pd,"rid":pid,"position":pos,"n":len(pe),"score":num(e.get("score")),"opponent":avg,"last200":num(rr.get("last200")),"method":norm(rr.get("winning_method")),"sb":norm(rr.get("sb")),"mates":mates,"linepos":lm.get(c,(0,np.nan,0))[1]})
        z["history"]=history
        src.DATA[rid]=z
    return len(finals)
def safe_mean(a):
    a=np.asarray(a,dtype=float); a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan
def safe_max(a):
    a=np.asarray(a,dtype=float);a=a[np.isfinite(a)]
    return float(a.max()) if len(a) else np.nan
def safe_std(a):
    a=np.asarray(a,dtype=float);a=a[np.isfinite(a)]
    return float(a.std()) if len(a) else np.nan
def pattern(c,lm):
    ids=[];p=""
    for q in c:
        g=lm[q][0]
        if g not in ids:ids.append(g)
        p+=str(ids.index(g)+1)
    return PATTERNS.index(p)
def prep():
    result=[]
    for rid,z in src.DATA.items():
        r=z["r"];es=entries_map(z["entries"]);date=norm(r.get("race_date"))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}",date) or len(es)<3:
            AUDIT["exclusions"]["bad_date_or_entries"]+=1;continue
        if any(norm(e.get("class")) in ("L1","L2") for e in es.values()):
            AUDIT["exclusions"]["girls"]+=1;continue
        pos=defaultdict(list)
        for rr in z["results"]:
            p=norm(rr.get("finish_position"));c=norm(rr.get("car_no"))
            if p in ("1","2","3") and re.fullmatch("[1-9]",c):pos[int(p)].append(int(c))
        if any(len(pos[i])!=1 for i in (1,2,3)):
            AUDIT["exclusions"]["podium_missing_or_tied"]+=1;continue
        podium=tuple(pos[i][0] for i in (1,2,3))
        if len(set(podium))!=3 or not set(podium)<=set(es):
            AUDIT["exclusions"]["invalid_podium"]+=1;continue
        lm=line_map(r,es)
        if not lm:AUDIT["exclusions"]["line_missing_or_invalid"]+=1;continue
        h={c:sorted(z["history"].get(ident(e),[]),key=lambda x:(x["date"],x["rid"])) if ident(e) else [] for c,e in es.items()}
        n=sum(bool(a) for a in h.values());AUDIT["history"][str(n)+"/"+str(len(es))]+=1
        paid=defaultdict(dict)
        for p in z["payouts"]:
            b=src.LABELS.get(norm(p.get("ticket_type")));v=num(p.get("payout_yen"))
            if not b or norm(p.get("status"))!="paid" or not np.isfinite(v) or v<=0:continue
            c=tuple(map(int,re.findall("[1-9]",norm(p.get("combination")))))
            k,o,_=BETS[b]
            if len(c)==k and len(set(c))==k and set(c)<=set(es):paid[b][src.key(c,o)]=v
        valid={}
        for b,(k,o,_) in BETS.items():
            expected={src.key(c,o) for c in itertools.combinations(podium,k)} if b=="wide" else {src.key(podium[:k],o)}
            if set(paid[b])==expected:valid[b]=paid[b]
        result.append({"rid":rid,"date":date,"group":z["group"],"es":es,"lm":lm,"history":h,"podium":podium,"paid":valid})
    return sorted(result,key=lambda r:(r["date"],r["rid"]))

def make_features(r):
    es=r["es"];lm=r["lm"];cars=sorted(es);n=len(cars)
    a={c:np.array([num(es[c].get(f)) for f in FEATURES],dtype=float) for c in cars}
    means=np.array([safe_mean([a[c][j] for c in cars]) for j in range(len(FEATURES))])
    sd=np.array([safe_std([a[c][j] for c in cars]) for j in range(len(FEATURES))])
    groups=defaultdict(list)
    for c in cars:groups[lm[c][0]].append(c)
    ls=sorted([len(g) for g in groups.values()],reverse=True)
    line_stat={}
    for i,cs in groups.items():
        front=min(cs,key=lambda c:lm[c][1])
        line_stat[i]=np.array([len(cs),*a[front][[3,5,6,7,8,16]],*[safe_mean([a[c][j] for c in cs]) for j in (3,5,6,7,8,14,15,16)],safe_max([a[c][3] for c in cs]),safe_std([a[c][3] for c in cs])])
    gmean=np.array([safe_mean([v[j] for v in line_stat.values()]) for j in range(len(next(iter(line_stat.values()))))])
    hvec={}; ids={c:ident(es[c]) for c in cars}
    for c in cars:
        h=r["history"][c];last=h[-1] if h else {}
        hvec[c]=np.array([len(h),safe_mean([x["position"]/x["n"] for x in h if x["n"]]),safe_mean([float(x["position"]==1) for x in h]),safe_mean([float(x["position"]<=3) for x in h]),safe_mean([x["last200"] for x in h]),safe_mean([x["opponent"] for x in h]),safe_mean([float("B" in x["sb"]) for x in h]),safe_mean([float("S" in x["sb"]) for x in h]),safe_mean([x["linepos"] for x in h]),last.get("position",np.nan),last.get("last200",np.nan),a[c][3]-last.get("score",np.nan),*[safe_mean([float(x["method"]==m) for x in h]) for m in ("逃","捲","差","マ")]])
    context=[n,*[int(r["group"]==g) for g in GROUPS],*means,*sd]
    lc=[len(groups),*((ls+[0]*9)[:9]),*gmean,*[safe_std([v[j] for v in line_stat.values()]) for j in range(len(gmean))]]
    hc=[safe_mean([v[j] for v in hvec.values()]) for j in range(len(next(iter(hvec.values()))))]
    X=[];patterns=[]
    combos=list(itertools.permutations(cars,3))
    for c in combos:
        individual=list(context);line=list(lc);interaction=[];hist=list(hc)
        for q in c:
            e=es[q];style=norm(e.get("style"));cls=norm(e.get("class"));lg,p,size=lm[q]
            individual.extend([q,*a[q],*(a[q]-means),*[int(style==s) for s in ("逃","両","追")],*[int(cls==s) for s in ("SS","S1","S2","A1","A2","A3")]])
            line.extend([p,size,*line_stat[lg],*(line_stat[lg]-gmean)])
            hist.extend(hvec[q])
        for u,v in itertools.combinations(c,2):
            g1,g2=lm[u][0],lm[v][0]
            interaction.extend([int(g1==g2),lm[u][1]-lm[v][1],*(a[u]-a[v]),*(line_stat[g1]-line_stat[g2]),int(norm(es[u].get("prefecture"))==norm(es[v].get("prefecture")))])
            hu={x["rid"]:x for x in r["history"][u]};hv={x["rid"]:x for x in r["history"][v]};shared=set(hu)&set(hv)
            hist.extend([len(shared),sum(ids[v] in x["mates"] for x in hu.values()) if ids[v] else np.nan,safe_mean([hu[i]["position"]-hv[i]["position"] for i in shared])])
        if not AUDIT["feature_blocks"]:
            AUDIT["feature_blocks"]={"individual":[0,len(individual)],"line":[len(individual),len(individual)+len(line)],"interaction":[len(individual)+len(line),len(individual)+len(line)+len(interaction)],"history":[len(individual)+len(line)+len(interaction),len(individual)+len(line)+len(interaction)+len(hist)]}
        X.append(individual+line+interaction+hist);patterns.append(pattern(c,lm))
    return {"r":r,"X":np.asarray(X,dtype=np.float32),"c":combos,"y":combos.index(r["podium"]),"pat":np.asarray(patterns),"ctx":np.asarray(context+lc+hc,dtype=np.float32)}
def cols_for(name):
    blocks=AUDIT["feature_blocks"]
    names={"individual":["individual"],"line":["individual","line"],"interaction":["individual","line","interaction"],"full":list(blocks),"no_line":["individual","history"],"no_interaction":["individual","line","history"]}[name]
    return np.concatenate([np.arange(*blocks[b]) for b in names])
def arrays(items,cols):
    xx=np.concatenate([a["X"][:,cols] for a in items]);sizes=np.array([len(a["c"]) for a in items])
    starts=np.r_[0,np.cumsum(sizes)[:-1]];yi=starts+np.array([a["y"] for a in items]);y=np.zeros(len(xx),dtype=np.int8);y[yi]=1
    return xx,y,starts,yi
def softmax(v):
    return np.exp(v-logsumexp(v))
def fit(items,block,kind,config):
    cols=cols_for(block);X,y,starts,yi=arrays(items,cols)
    if kind=="conditional":
        # exact listwise likelihood: one ordered podium per race.
        im=SimpleImputer(strategy="median",keep_empty_features=True);X=im.fit_transform(X)
        sc=StandardScaler();X=sc.fit_transform(X).astype(np.float64)
        reg=config["reg"]
        def loss(w):
            raw=X@w
            mx=np.maximum.reduceat(raw,starts);counts=np.diff(np.r_[starts,len(raw)])
            ex=np.exp(raw-np.repeat(mx,counts));den=np.add.reduceat(ex,starts)
            p=ex/np.repeat(den,counts);p[yi]-=1
            return float((np.sum(mx+np.log(den)-raw[yi]))/len(starts)+reg*np.dot(w,w)/2), (X.T@p)/len(starts)+reg*w
        opt=minimize(loss,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":180,"ftol":1e-8})
        return (kind,cols,im,sc,opt.x),{"iterations":int(opt.nit),"converged":bool(opt.success),"train_races":len(items),"candidate_rows":len(y)}
    model=HistGradientBoostingClassifier(max_iter=config["iters"],max_leaf_nodes=config["leaves"],min_samples_leaf=config["minleaf"],learning_rate=config["lr"],l2_regularization=config["l2"],early_stopping=False,random_state=SEED)
    # per-race equal weight across different field sizes; all candidates included
    counts=np.diff(np.r_[starts,len(y)]);weights=np.repeat(1/counts,counts)*len(y)/len(starts)
    model.fit(X,y,sample_weight=weights)
    return (kind,cols,model),{"iterations":int(model.n_iter_),"train_races":len(items),"candidate_rows":len(y)}
def logits(model,items):
    kind,cols,*m=model
    if kind=="conditional":
        im,sc,w=m
        return [sc.transform(im.transform(a["X"][:,cols]))@w for a in items]
    return [m[0].decision_function(a["X"][:,cols]) for a in items]
def metrics(items,p):
    n=len(items)
    if not n:return None
    ll=[];pl=[];rank=[];brier=[];first=[];top3=[]
    for a,q in zip(items,p):
        y=a["y"];pp=np.bincount(a["pat"],weights=q,minlength=5)
        ll.append(-math.log(max(q[y],1e-15)));pl.append(-math.log(max(pp[a["pat"][y]],1e-15)))
        rank.append(1+int(np.sum(q>q[y])));brier.append(float(np.sum(q*q)-2*q[y]+1))
        fp=defaultdict(float)
        for c,v in zip(a["c"],q):fp[c[0]]+=v
        first.append(int(max(fp,key=fp.get)==a["r"]["podium"][0]))
        top3.append(int(y in np.argsort(-q)[:3]))
    return {"races":n,"podium_nll":float(np.mean(ll)),"structure_nll":float(np.mean(pl)),"brier":float(np.mean(brier)),"mean_true_podium_rank":float(np.mean(rank)),"winner_accuracy":float(np.mean(first)),"top3_exacta_podium_candidates_accuracy":float(np.mean(top3))}
def structure_fit(items):
    X=np.stack([a["ctx"] for a in items]);y=[a["pat"][a["y"]] for a in items]
    m=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),LogisticRegression(C=.05,max_iter=1000))
    m.fit(X,y);return m
def structure_prob(m,items):
    p=m.predict_proba(np.stack([a["ctx"] for a in items]));cls=m[-1].classes_
    o=np.full((len(items),5),1e-9);o[:,cls]=p
    return o
def adjust(a,v,t,s,alpha):
    p=softmax(v/t)
    if alpha==0:return p
    old=np.bincount(a["pat"],weights=p,minlength=5)
    feasible=np.bincount(a["pat"],minlength=5)>0
    s=s*feasible;s=s/s.sum()
    mix=(1-alpha)*old+alpha*s
    out=p*mix[a["pat"]]/np.maximum(old[a["pat"]],1e-15)
    return out/out.sum()
def candidate_specs():
    out=[]
    for block in ("individual","line","interaction","full","no_line","no_interaction"):
        out.append((block,"conditional",{"reg":.03}))
        out.append((block,"tree",{"iters":180,"leaves":15,"minleaf":60,"lr":.06,"l2":5}))
    for reg in (.003,.01,.1):
        out.append(("full","conditional",{"reg":reg}))
    for leaves,iters,minleaf,lr,l2 in ((7,300,100,.035,10),(31,240,100,.04,8),(15,350,40,.035,3),(31,150,60,.07,3)):
        out.append(("full","tree",dict(iters=iters,leaves=leaves,minleaf=minleaf,lr=lr,l2=l2)))
    return out
def distributions(items,p):
    counts=defaultdict(lambda:{"n":0,"actual":np.zeros(5),"predicted":np.zeros(5)})
    for a,q in zip(items,p):
        g=a["r"]["group"];v=counts[g];v["n"]+=1;v["actual"][a["pat"][a["y"]]]+=1;v["predicted"]+=np.bincount(a["pat"],weights=q,minlength=5)
    return {g:{"races":v["n"],"observed":dict(zip(PATTERNS,map(float,v["actual"]/v["n"]))),"predicted":dict(zip(PATTERNS,map(float,v["predicted"]/v["n"])))} for g,v in counts.items()}
def marginals(a,q,b):
    k,o,_=BETS[b];m=defaultdict(float)
    for c,p in zip(a["c"],q):
        if b=="wide":
            for x in itertools.combinations(c,2):m[tuple(sorted(x))]+=float(p)
        else:m[src.key(c[:k],o)]+=float(p)
    return m
def role_report(items,probs):
    out={}
    for g in ["ALL",*sorted(set(a["r"]["group"] for a in items))]:
        actual=Counter();expected=Counter();n=0
        for a,q in zip(items,probs):
            if g!="ALL" and a["r"]["group"]!=g:continue
            n+=1;lm=a["r"]["lm"]
            def name(c):
                return PATTERNS[pattern(c,lm)]+":"+"-".join(str(lm[i][1]) for i in c)
            actual[name(a["r"]["podium"])]+=1
            for c,p in zip(a["c"],q):expected[name(c)]+=float(p)
        if n:out[g]={"races":n,"observed":dict(actual),"expected_count":dict(expected)}
    return out
def cash_report(items,probs):
    # Fixed top-N probability diagnostic; not odds-based purchase recommendations.
    # No selection on holdout returns; no inferred odds from payout.
    report={}
    for g in ["ALL",*sorted(set(a["r"]["group"] for a in items))]:
        report[g]={}
        for b in BETS:
            keep=[(a,q) for a,q in zip(items,probs) if (g=="ALL" or a["r"]["group"]==g) and b in a["r"]["paid"]]
            if not keep:continue
            rebate=0 if b=="wide" else .05;byk={}
            for k in (1,2,3,5,8,10):
                rows=[]
                for a,q in keep:
                    m=marginals(a,q,b);cs=sorted(m,key=lambda c:(-m[c],c))[:k]
                    pay=sum(a["r"]["paid"][b].get(c,0) for c in cs);stake=100*len(cs)
                    rows.append((a["r"]["date"],stake,pay))
                stake=sum(x[1] for x in rows);pay=sum(x[2] for x in rows);points=stake*rebate
                daily=defaultdict(lambda:[0.,0.]);months=defaultdict(lambda:[0.,0.])
                for d,s,pay_i in rows:
                    daily[d][0]+=s;daily[d][1]+=pay_i;months[d[:7]][0]+=s;months[d[:7]][1]+=pay_i
                blocks=np.array(list(daily.values()));rng=np.random.default_rng(SEED);boot=[]
                for i in range(1000):
                    sample=blocks[rng.integers(0,len(blocks),len(blocks))].sum(axis=0)
                    boot.append(100*sample[1]/sample[0]+100*rebate)
                bal=peak=dd=0
                for s,pay_i in daily.values():
                    bal+=pay_i-s;peak=max(bal,peak);dd=max(dd,peak-bal)
                byk[str(k)]={"races":len(rows),"stake":stake,"payout":pay,"points":points,"roi":100*pay/stake,"roi_with_points":100*(pay+points)/stake,"profit_with_points":pay+points-stake,"hit_rate":sum(x[2]>0 for x in rows)/len(rows),"max_daily_drawdown_cash":dd,"day_bootstrap_95pct":list(map(float,np.quantile(boot,[.025,.975]))),"monthly":{m:{"stake":s,"payout":p,"roi_with_points":100*p/s+100*rebate} for m,(s,p) in months.items()}}
            report[g][b]=byk
    return report
def market_benchmark(items,probs):
    # Final prices ONLY, retrospective baseline. Not inputs, not live simulation.
    byid={a["r"]["rid"]:(a,p) for a,p in zip(items,probs)}
    matched=[];audit=[]
    ref=next((x["url"].split("/")[5] for x in src.AUDIT["sources"] if x["source"]=="G1G2"),None)
    # raw URL path: /owner/repo/ref/data..., index 5 is ref
    if not ref:return {"status":"no_ref"}
    for year in sorted({int(a["r"]["date"][:4]) for a in items if a["r"]["date"]<"2026-07-01"}):
        u=f"https://raw.githubusercontent.com/yuhevita-wq/keirin-market-analysis-/{ref}/data/odds_only/odds_{year}.jsonl.gz"
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"odds.gz"
            try:
                with urllib.request.urlopen(u,timeout=180) as resp,open(f,"wb") as o:
                    while chunk:=resp.read(1<<20):o.write(chunk)
                digest=src.sha(f);n=0
                with gzip.open(f,"rt",encoding="utf-8") as stream:
                    for l in stream:
                        row=json.loads(l);rid=str(row.get("race_id"))
                        if rid not in byid:continue
                        a,p=byid[rid];od=row.get("odds",{}).get("3連単",{})
                        values=[]
                        for c in a["c"]:
                            v=num(od.get("-".join(map(str,c))))
                            values.append(v)
                        v=np.array(values)
                        if not np.all(np.isfinite(v)&(v>0)):continue
                        market=1/v;market/=market.sum();matched.append((a,p,market));n+=1
                audit.append({"year":year,"matched":n,"sha256":digest})
            except Exception as e:audit.append({"year":year,"error":repr(e)})
    if not matched:return {"status":"no_overlap","audit":audit}
    aa,pp,mm=zip(*matched)
    return {"status":"retrospective_final_odds_only","audit":audit,"model":metrics(aa,pp),"market":metrics(aa,mm)}
def main():
    src.add=collect;src.ingest()
    raw=prep();AUDIT["usable_finals"]=len(raw);AUDIT["groups"]=dict(Counter(r["group"] for r in raw))
    dump("audit.json",AUDIT)
    print("FEATURE BUILD",len(raw),flush=True)
    items=[make_features(r) for r in raw]
    dump("audit.json",AUDIT)
    folds=[]
    for start,end in FOLDS:
        tr=[a for a in items if a["r"]["date"]<start];va=[a for a in items if start<=a["r"]["date"]<end]
        if len(tr)<100 or len(va)<50:raise RuntimeError(f"insufficient fold {start}: {len(tr)}/{len(va)}")
        sm=structure_fit(tr);sp=structure_prob(sm,va);folds.append((tr,va,sp))
    hold=[a for a in items if a["r"]["date"]>=HOLD]
    if len(hold)<50:raise RuntimeError("insufficient final holdout")
    specs=candidate_specs();reports=[];best=None;best_preds=None
    for i,(block,kind,config) in enumerate(specs):
        start_time=time.monotonic();oof=[];details=[];oof_items=[];oof_struct=[]
        for j,(tr,va,sp) in enumerate(folds):
            m,info=fit(tr,block,kind,config);v=logits(m,va)
            oof.extend(v);oof_items.extend(va);oof_struct.extend(sp)
            details.append({"fold":FOLDS[j],"fit":info,"uncalibrated":metrics(va,[softmax(x) for x in v])})
            print("FIT",i,block,kind,j,info,flush=True)
        best_cal=None
        for t in (.65,.8,1.,1.25,1.6,2.0):
            for alpha in (0,.25,.5,.75,1.0):
                p=[adjust(a,v,t,s,alpha) for a,v,s in zip(oof_items,oof,oof_struct)]
                nll=float(np.mean([-math.log(max(q[a["y"]],1e-15)) for a,q in zip(oof_items,p)]))
                if best_cal is None or nll<best_cal["metrics"]["podium_nll"]:
                    best_cal={"temperature":t,"structure_mix":alpha,"metrics":{"podium_nll":nll}};cal_p=p
        best_cal["metrics"]=metrics(oof_items,cal_p)
        rec={"id":i,"block":block,"kind":kind,"config":config,"folds":details,"calibration":best_cal,"seconds":time.monotonic()-start_time}
        reports.append(rec);dump("search.json",reports)
        if best is None or best_cal["metrics"]["podium_nll"]<best["calibration"]["metrics"]["podium_nll"]:
            best=rec;best_preds=cal_p
        print("DONE CONFIG",i,rec["calibration"],flush=True)
    # Freeze selection before inspecting holdout.
    dump("frozen.json",best)
    pre=[a for a in items if a["r"]["date"]<HOLD]
    m,info=fit(pre,best["block"],best["kind"],best["config"])
    sm=structure_fit(pre);sp=structure_prob(sm,hold)
    t=best["calibration"]["temperature"];alpha=best["calibration"]["structure_mix"]
    hp=[adjust(a,v,t,s,alpha) for a,v,s in zip(hold,logits(m,hold),sp)]
    joblib.dump({"podium_model":m,"structure_model":sm,"temperature":t,"structure_mix":alpha,"features":AUDIT["feature_blocks"],"train_before":HOLD},OUT/"model.joblib")
    oo=[a for _,va,_ in folds for a in va]
    def grouped(a,p):
        return {g:metrics([x for x in a if x["r"]["group"]==g],[q for x,q in zip(a,p) if x["r"]["group"]==g]) for g in GROUPS}
    result={"selected":best,"train_final":info,"holdout":metrics(hold,hp),"holdout_by_group":grouped(hold,hp),"rolling_validation_by_group":grouped(oo,best_preds),"holdout_uniform":metrics(hold,[np.full(len(a["c"]),1/len(a["c"])) for a in hold]),"structure_holdout":distributions(hold,hp),"role_structure_holdout":role_report(hold,hp),"structure_rolling_validation":distributions(oo,best_preds),"fixed_top_n_holdout":cash_report(hold,hp),"fixed_top_n_rolling_validation_exploratory":cash_report(oo,best_preds),"limits":["No pre-deadline odds snapshots; final price benchmark is retrospective only.","Historical entry capture time is not certified pre-race.","G1/G2 and G3 may have no independent 2026H2 test; rolling validation is not final test.","No selected purchase rule, no live ROI guarantee."]}
    dump("report.json",result)
    result["final_odds_market_validation_only"]=market_benchmark(oo,best_preds)
    dump("report.json",result)
    print("COMPLETE",result["holdout"],flush=True)
if __name__=="__main__":main()
