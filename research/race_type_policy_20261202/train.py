"""Independent retrospective experiment: contextual prediction and ticket-policy learning."""
import gzip, hashlib, itertools, json, re, shutil, sqlite3, urllib.request, unicodedata
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
import joblib

OUT=Path("race_type_policy_output"); OUT.mkdir(exist_ok=True)
CACHE=OUT/"cache"; CACHE.mkdir(exist_ok=True)
BET={"2車単":(2,True),"2車複":(2,False),"ワイド":(2,False),"3連複":(3,False),"3連単":(3,True)}
KS=(1,2,3,4,6,8,12)
IND=("score","age","term","gear","s_count","b_count","nige_count","makuri_count","sashi_count","mark_count","first_count","second_count","third_count","outside_count","win_rate","top2_rate","top3_rate")
LINE=("line_position","line_size","leader_score","line_mean_score","line_count")
def norm(s): return unicodedata.normalize("NFKC",str(s or "")).strip()
def num(s):
    try: return float(norm(s).replace(",","").replace("%",""))
    except (ValueError,TypeError): return np.nan
def combo(s,ordered):
    a=tuple(int(x) for x in re.findall(r"\d+",norm(s)))
    return a if ordered else tuple(sorted(a))
def stage(s):
    # Only nomenclature, not a strategy rule. Exact labels retained independently.
    s=norm(s)
    for pat,label in [(r"特別選抜予選|特選予選","特別選抜予選"),(r"初日特選|初特選|初特","初日特選"),(r"準決勝|チ準","準決勝"),(r"決勝|チ決","決勝"),(r"二次予選|2次予選","二次予選"),(r"一次予選|1次予選","一次予選"),(r"予選|チ予","予選"),(r"一般|チ般","一般"),(r"選抜|チ選","選抜"),(r"特選","特選")]:
        if re.search(pat,s): return label
    return s
def fetch(grade,year):
    # Pin the downloaded asset via the API's SHA; verify actual bytes in audit.
    name=f"{grade.lower()}_{year}.sqlite.gz"
    base=f"https://api.github.com/repos/yuhevita-wq/{grade}"
    req=urllib.request.Request(base+"/commits/main",headers={"User-Agent":"race-type-research"})
    with urllib.request.urlopen(req,timeout=60) as f: ref=json.load(f)["sha"]
    url=f"https://raw.githubusercontent.com/yuhevita-wq/{grade}/{ref}/data/ready/{name}"
    dest=CACHE/name
    with urllib.request.urlopen(url,timeout=180) as f,dest.open("wb") as w: shutil.copyfileobj(f,w)
    sha=hashlib.sha256(dest.read_bytes()).hexdigest()
    path=dest.with_suffix("")
    with gzip.open(dest,"rb") as f,path.open("wb") as w: shutil.copyfileobj(f,w)
    return path,{"repo":grade,"year":year,"commit":ref,"sha256":sha}
def rows(db,table):
    return [dict(x) for x in db.execute("SELECT * FROM "+table)]
def group(rows):
    d=defaultdict(list)
    for x in rows:d[str(x["race_id"])].append(x)
    return d
def expected(podium,bet):
    n,ordered=BET[bet]
    if bet=="ワイド": return {tuple(sorted(x)) for x in itertools.combinations(podium,2)}
    return {tuple(podium[:n]) if ordered else tuple(sorted(podium[:n]))}
def load():
    audit=[]; races=[]; seen=set(); rejected=Counter(); schemas={}
    for grade in ("F1","F2","G3"):
      for year in (2025,2026):
        path,a=fetch(grade,year); audit.append(a)
        with sqlite3.connect(path) as db:
          db.row_factory=sqlite3.Row
          schemas[f"{grade}-{year}"]={t:[r[1] for r in db.execute("PRAGMA table_info("+t+")")] for t in ("races","entries","results","payouts")}
          entries=group(rows(db,"entries")); results=group(rows(db,"results")); payouts=group(rows(db,"payouts"))
          for r in rows(db,"races"):
            rid=str(r["race_id"]); date=norm(r.get("race_date")); typ=norm(r.get("race_type"))
            if not "2025-01-01"<=date<="2026-10-31":continue
            if rid in seen: raise ValueError("duplicate "+rid)
            seen.add(rid)
            if re.search(r"ガールズ|女子|L級",typ): rejected["girls"]+=1;continue
            cl= "A3" if re.search(r"チャレンジ|チ予|チ般|チ準|チ決|チ選",typ) or norm(r.get("f2_class"))=="A3" else "S" if "S級" in typ or grade=="G3" else "A12" if "A級" in typ else ""
            if not cl: rejected["unknown_class"]+=1;continue
            es=entries.get(rid,[]); rs=results.get(rid,[])
            cars=[int(num(e.get("car_no"))) for e in es if np.isfinite(num(e.get("car_no")))]
            if len(cars)!=len(es) or len(set(cars))!=len(cars) or not 5<=len(cars)<=9 or (np.isfinite(num(r.get("entry_count"))) and len(cars)!=int(num(r["entry_count"]))): rejected["entry"]+=1;continue
            if any(not np.isfinite(num(e.get("score"))) for e in es):rejected["score"]+=1;continue
            top=[(int(num(x["finish_position"])),int(num(x["car_no"]))) for x in rs if np.isfinite(num(x.get("finish_position"))) and 1<=num(x["finish_position"])<=3 and np.isfinite(num(x.get("car_no")))]
            if sorted(x[0] for x in top)!=[1,2,3]:rejected["podium"]+=1;continue
            podium=tuple(x[1] for x in sorted(top))
            if not set(podium)<=set(cars):rejected["podium_car"]+=1;continue
            paid={b:{} for b in BET}
            invalid=False
            for p in payouts.get(rid,[]):
                bet=norm(p.get("ticket_type"))
                if bet not in BET or norm(p.get("status")).lower()!="paid":continue
                c=combo(p.get("combination"),BET[bet][1]); value=num(p.get("payout_yen"))
                if not np.isfinite(value) or value<=0 or c in paid[bet]:invalid=True;break
                paid[bet][c]=value
            if invalid or any(set(paid[b])!=expected(podium,b) for b in BET):rejected["payout_incomplete_or_special"]+=1;continue
            # Reject refunds/scratches not matching normal sale universe.
            if any(norm(p.get("status")).lower() in ("refund","refunded") for p in payouts.get(rid,[])):rejected["refund"]+=1;continue
            if len(rs)!=len(es) or any(not np.isfinite(num(x.get("finish_position"))) for x in rs):rejected["nonstandard_result"]+=1;continue
            lines={}
            for li,part in enumerate(norm(r.get("predicted_line_formation")).split("/")):
                nums=[int(x) for x in re.findall(r"\d+",part)]
                for j,c in enumerate(nums):lines[c]=(li,j+1,len(nums),nums[0])
            valid_lines=len(lines)==len(cars) and set(lines)==set(cars)
            scores={int(num(e["car_no"])):num(e["score"]) for e in es}
            fs=[]
            for e in sorted(es,key=lambda x:num(x["car_no"])):
                c=int(num(e["car_no"]))
                f={k:num(e.get(k)) for k in IND}
                f.update(car=c,style=norm(e.get("style")),rider_class=norm(e.get("class")),class_group=cl,grade=grade,stage=stage(typ),exact_type=typ,track=norm(r.get("track")),field=len(cars),race_no=num(r.get("race_no")))
                if valid_lines:
                    li,pos,n,lead=lines[c]; f.update(line_position=pos,line_size=n,leader_score=scores[lead],line_mean_score=np.mean([scores[x] for x in cars if lines[x][0]==li]),line_count=len({v[0] for v in lines.values()}))
                else:f.update({k:np.nan for k in LINE})
                f["score_gap"]=f["score"]-max(scores.values())
                f["score_center"]=f["score"]-np.mean(list(scores.values()))
                fs.append(f)
            races.append(dict(id=rid,date=date,group=grade+"|"+cl+"|"+stage(typ),exact_type=typ,grade=grade,cl=cl,stage=stage(typ),cars=tuple(f["car"] for f in fs),podium=podium,paid=paid,features=fs))
        print("loaded",grade,year,len(races),flush=True)
    (OUT/"audit.json").write_text(json.dumps(dict(sources=audit,excluded=dict(rejected),schemas=schemas,accepted=len(races),coverage=dict(Counter(r["group"] for r in races)),dates=dict(Counter(r["date"][:7] for r in races))),ensure_ascii=False,indent=2))
    if len(races)<5000:raise RuntimeError("insufficient data")
    return sorted(races,key=lambda x:(x["date"],x["id"]))
def split(r):
    d=r["date"]
    return "train" if d<"2025-07-01" else "policy" if d<"2026-01-01" else "validation" if d<"2026-04-01" else "test"
def matrix(df,cols,train):
    raw=df[list(cols)].copy()
    raw=pd.get_dummies(raw,dtype=float)
    # Keep only categories seen in training; no data-derived transformation from test.
    nonempty=raw.loc[train].notna().any(axis=0)
    known=[c for c in raw if nonempty[c] and (raw.loc[train,c].nunique(dropna=True)>1)]
    return raw[known].to_numpy(dtype=float),known
def joint(cars,prob):
    # Position-specific conditional approximation; no claim of calibrated joint probabilities.
    ans={}
    for i,j,k in itertools.permutations(range(len(cars)),3):
        rem2=prob[:,1].sum()-prob[i,1]; rem3=prob[:,2].sum()-prob[i,2]-prob[j,2]
        ans[(cars[i],cars[j],cars[k])]=prob[i,0]/prob[:,0].sum()*prob[j,1]/max(rem2,1e-12)*prob[k,2]/max(rem3,1e-12)
    return ans
def tickets(j):
    maps={b:defaultdict(float) for b in BET}
    for c,p in j.items():
        for b in BET:
            for t in expected(c,b):maps[b][t]+=p
    return maps
def options(maps):
    for bet,mp in maps.items():
        rank=sorted(mp,key=lambda t:(-mp[t],t))
        # Anchor variants are candidate structures, not race-type rules.
        axis=defaultdict(float)
        for t,p in mp.items():
            for c in (t[:1] if BET[bet][1] else t):axis[c]+=p
        a=max(axis,key=lambda x:(axis[x],-x))
        sub=[t for t in rank if (t[0]==a if BET[bet][1] else a in t)]
        sub2=[]
        if not BET[bet][1] and bet=="3連複":
            pair=defaultdict(float)
            for t,p in mp.items():
                for q in itertools.combinations(t,2):pair[q]+=p
            ab=max(pair,key=lambda t:(pair[t],tuple(-v for v in t)))
            sub2=[t for t in rank if set(ab)<=set(t)]
        # Ordered tickets additionally consider a common first/second axis.
        reverse=[t for t in rank if a in t[:2]] if BET[bet][1] else []
        for structure,seq in (("rank",rank),("axis",sub),("two_axis",sub2),("axis_both_orders",reverse)):
            if not seq:continue
            for k in KS:
                if len(seq)>=k:yield (bet,structure,k),seq[:k]
def fit():
    races=load(); splits=np.array([split(r) for r in races])
    if min(Counter(splits).values())<300:raise RuntimeError("insufficient split")
    df=pd.DataFrame([f for r in races for f in r["features"]])
    rr=np.repeat(np.arange(len(races)),[len(r["cars"]) for r in races])
    train=splits[rr]=="train"
    y=np.array([r["podium"].index(c) if c in r["podium"] else 3 for r in races for c in r["cars"]])
    base=list(IND)+["score_gap","score_center","car","field","style","rider_class"]
    context=["grade","class_group","stage","exact_type","race_no","track"]
    modes={"individual":base,"line":base+list(LINE),"context_individual":base+context,"context_line":base+list(LINE)+context}
    predictions={}; models={}; accuracy={}
    for name,cols in modes.items():
        X,known=matrix(df,cols,train)
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=23,l2_regularization=5,random_state=42,early_stopping=False)
        model.fit(X[train],y[train]); pred=model.predict_proba(X)
        predictions[name]=np.clip(pred,1e-8,1)
        models[name]=(model,known,cols)
        accuracy[name]={s:log_loss(y[splits[rr]==s],pred[splits[rr]==s],labels=[0,1,2,3]) for s in ("policy","validation","test")}
        print("trained",name,accuracy[name],flush=True)
    joblib.dump(models,OUT/"position_models.joblib")
    (OUT/"position_accuracy.json").write_text(json.dumps(accuracy,indent=2))
    offsets=np.r_[0,np.cumsum([len(r["cars"]) for r in races])]
    eval_idx=np.flatnonzero(splits!="train")
    # A fixed action catalog, with unavailable structures excluded per race, not silently shortened.
    names=list(modes)
    action=[(m,b,z,k) for m in names for b in BET for z in ("rank","axis","two_axis","axis_both_orders") if (z!="two_axis" or b=="3連複") and (z!="axis_both_orders" or BET[b][1]) for k in KS]
    ai={a:i for i,a in enumerate(action)}
    n=len(eval_idx); A=len(action)
    payout=np.full((n,A),np.nan,dtype=np.float32)
    hit=np.zeros((n,A),dtype=bool)
    desc=[]
    for i,ix in enumerate(eval_idx):
        r=races[ix]; fs=r["features"]
        scores=np.array([f["score"] for f in fs]); sr=np.sort(scores)
        feature=dict(group=r["group"],grade=r["grade"],cl=r["cl"],stage=r["stage"],exact_type=r["exact_type"],field=len(scores),score_std=scores.std(),score_gap=sr[-1]-sr[-2],line_count=fs[0]["line_count"],race_no=fs[0]["race_no"])
        for m in names:
            p=predictions[m][offsets[ix]:offsets[ix+1]]
            maps=tickets(joint(r["cars"],p))
            feature[m+"_win_max"]=float(p[:,0].max())
            feature[m+"_trio_max"]=max(maps["3連複"].values())
            for (bet,z,k),ts in options(maps):
                j=ai[(m,bet,z,k)]
                gross=sum(r["paid"][bet].get(t,0) for t in ts)
                payout[i,j]=gross
                hit[i,j]=gross>0
        desc.append(feature)
        if i%2000==0:print("scored",i,n,flush=True)
    k=np.array([a[-1] for a in action],dtype=float)
    reward=payout/(100*k)-1
    es=splits[eval_idx]
    tr=es=="policy"; va=es=="validation"; te=es=="test"
    # Fit separate action-value regressions. Rewards use realized payouts only as labels.
    # Equal unit stake per race objective makes differing ticket counts comparable.
    D=pd.DataFrame(desc)
    features=["field","score_std","score_gap","line_count","race_no"]+[m+s for m in names if not m.startswith("context_") for s in ("_win_max","_trio_max")]
    full=features+[m+s for m in names if m.startswith("context_") for s in ("_win_max","_trio_max")]+["group","grade","cl","stage","exact_type"]
    predictions_policy={}; policy_models={}
    for label,cols in (("no_context",features),("context",full)):
        X,known=matrix(D,cols,tr)
        med=np.nanmedian(X[tr],axis=0); med=np.nan_to_num(med)
        X=np.where(np.isfinite(X),X,med)
        scaler=StandardScaler().fit(X[tr]); X=scaler.transform(X)
        pred=np.full_like(reward,-np.inf)
        fitted={}
        for j,a in enumerate(action):
            mask=tr&np.isfinite(reward[:,j])
            if mask.sum()<300:continue
            model=Ridge(alpha=100).fit(X[mask],reward[mask,j])
            pred[:,j]=model.predict(X); fitted[j]=model
        pred[~np.isfinite(reward)]=-np.inf
        predictions_policy[label]=pred
        policy_models[label]=(fitted,scaler,known,med,cols)
    # Non-context policy must not choose context-trained prediction methods.
    for j,a in enumerate(action):
        if a[0].startswith("context_"): predictions_policy["no_context"][:,j]=-np.inf
    joblib.dump((action,policy_models),OUT/"policy_models.joblib")
    def assess(pick,mask):
        ii=np.flatnonzero(mask&(pick>=0)); jj=pick[ii]
        stake=float(np.sum(100*k[jj])); ret=float(np.sum(payout[ii,jj]))
        flow=payout[ii,jj]-100*k[jj]
        cum=np.r_[0,np.cumsum(flow)]
        unit=float(np.sum(reward[ii,jj]))
        return dict(eligible=int(mask.sum()),selected=len(ii),hits=int(hit[ii,jj].sum()),stake_yen=stake,payout_yen=ret,profit_yen=ret-stake,roi_pct=100*ret/stake if stake else None,hit_rate=float(hit[ii,jj].mean()) if len(ii) else None,max_drawdown_yen=float(np.max(np.maximum.accumulate(cum)-cum)),unit_net=unit,largest_payout=float(max(payout[ii,jj],default=0)))
    report={}; decisions=[]
    for name,p in predictions_policy.items():
        best=np.argmax(p,axis=1); value=p[np.arange(n),best]
        # Thresholds selected on validation only, including abstain-all; fixed test.
        threshold_candidates=[0.,.05,.10,.20,.35,.50,1.,float("inf")]
        def choose(t):return np.where(np.isfinite(value)&(value>t),best,-1)
        threshold=max(threshold_candidates,key=lambda t:assess(choose(t),va)["unit_net"])
        pick=choose(threshold)
        report[name]=dict(threshold=threshold if np.isfinite(threshold) else "never",validation=assess(pick,va),test=assess(pick,te),by_group={})
        for g in sorted(D.group.unique()):
            gm=D.group.to_numpy()==g
            report[name]["by_group"][g]=dict(validation=assess(pick,va&gm),test=assess(pick,te&gm))
        for i in np.flatnonzero(te):
            j=pick[i]; r=races[eval_idx[i]]
            decisions.append(dict(policy=name,race_id=r["id"],date=r["date"],group=r["group"],model=action[j][0] if j>=0 else "",bet=action[j][1] if j>=0 else "",structure=action[j][2] if j>=0 else "",points=action[j][3] if j>=0 else 0,payout=float(payout[i,j]) if j>=0 else 0,score=float(value[i]) if np.isfinite(value[i]) else None))
    # Best globally fixed action baseline selected by policy-period only; evaluate all test actions separately.
    means=np.nanmean(reward[tr],axis=0); counts=np.isfinite(reward[tr]).sum(axis=0)
    means[counts<300]=-np.inf
    j=int(np.argmax(means)); fixed=np.where(np.isfinite(reward[:,j]),j,-1)
    report["fixed_baseline"]=dict(action=action[j],validation=assess(fixed,va),test=assess(fixed,te))
    pd.DataFrame(decisions).to_csv(OUT/"test_decisions.csv",index=False)
    detailed=[]
    for g in sorted(D.group.unique()):
        gm=D.group.to_numpy()==g
        for j,a in enumerate(action):
            fixed=np.where(np.isfinite(reward[:,j]),j,-1)
            for phase,mask in (("policy",tr),("validation",va),("test",te)):
                if not (mask&gm).any():continue
                detailed.append(dict(group=g,phase=phase,model=a[0],bet=a[1],structure=a[2],points=a[3],**assess(fixed,mask&gm)))
    pd.DataFrame(detailed).to_csv(OUT/"all_action_group_metrics.csv",index=False)
    report["split_counts"]={k:int(v) for k,v in Counter(splits).items()}
    report["limitations"]=["G1/G2 excluded from first run; no live odds; five-car-number bet types only; standard settled results with all five payout types; retroactively captured race cards not timestamp-certified; 2026 coverage varies; no profit guarantee; test period reused in prior separate research, not pristine future."]
    (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps({k:v.get("test") for k,v in report.items() if isinstance(v,dict) and "test" in v},ensure_ascii=False),flush=True)
if __name__=="__main__":fit()
