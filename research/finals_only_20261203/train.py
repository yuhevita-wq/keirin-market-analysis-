"""Finals-only fresh supervised learning; no legacy model or final odds input."""
import csv, gzip, io, itertools, json, math, re, sqlite3, tempfile, unicodedata, urllib.request, zipfile, subprocess, hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, brier_score_loss
import joblib

OUT=Path("finals_output"); OUT.mkdir(exist_ok=True)
FIELDS="age term gear score s_count b_count nige_count makuri_count sashi_count mark_count first_count second_count third_count outside_count win_rate top2_rate top3_rate line_position line_size".split()
BETS={"wide":(2,False,3),"2shatan":(2,True,1),"2shafuku":(2,False,1),"3renpuku":(3,False,1),"3rentan":(3,True,1)}
LABELS={"ワイド":"wide","2車単":"2shatan","2車複":"2shafuku","3連複":"3renpuku","3連単":"3rentan"}
AUDIT={"sources":[],"labels":{},"excluded":{},"partitions":{}}
DATA={}
def norm(v): return unicodedata.normalize("NFKC",str(v or "")).strip()
def num(v):
    try: return float(norm(v).replace(",","").replace("%",""))
    except (ValueError,TypeError): return np.nan
def group(r,source):
    t=norm(r.get("race_type"))
    if not re.search(r"決勝|チ決",t) or re.search(r"準決勝|準決|準勝",t): return None
    if re.search(r"ガールズ|女子|L級",t): return None
    if source in ("F1","F2"):
        cls="S" if "S級" in t else "A3" if re.search(r"チャレンジ|チ決",t) else "A12" if "A級" in t else None
        return source+"_"+cls if cls else None
    if source=="G3": return "G3"
    g=norm(r.get("meeting_grade")).upper()
    return g if g in ("G1","G2") else source
def add(races,entries,results,payouts,source,where):
    chosen={}
    counts=Counter()
    for r in races:
        t=norm(r.get("race_type")); counts[t]+=1
        g=group(r,source)
        if g:
            rid=str(r["race_id"])
            if rid in chosen: raise ValueError("duplicate race in "+where+":"+rid)
            chosen[rid]={"r":r,"group":g,"entries":[],"results":[],"payouts":[]}
    AUDIT["labels"][where]=dict(counts)
    for name,rows in (("entries",entries),("results",results),("payouts",payouts)):
        for x in rows:
            rid=str(x.get("race_id"))
            if rid in chosen: chosen[rid][name].append(x)
    for rid,x in chosen.items():
        if rid in DATA: raise ValueError("duplicate cross-source final "+rid)
        DATA[rid]=x
    return len(chosen)
def read_sql(path,source,where):
    with sqlite3.connect(path) as con:
        con.row_factory=sqlite3.Row
        def rows(table): return (dict(x) for x in con.execute("SELECT * FROM "+table))
        return add(rows("races"),rows("entries"),rows("results"),rows("payouts"),source,where)
def read_zip(path,source,where):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        def rows(table):
            matches=[x for x in names if x.rsplit("/",1)[-1]==table+".csv"]
            if len(matches)!=1: raise ValueError(f"{where}: expected one {table}.csv, got {matches}")
            with z.open(matches[0]) as f:
                yield from csv.DictReader(io.TextIOWrapper(f,encoding="utf-8-sig"))
        return add(rows("races"),rows("entries"),rows("results"),rows("payouts"),source,where)
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def ingest():
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        specs=[(g,y) for g,ys in [("F1",[2025,2026]),("F2",[2025,2026]),("G3",range(2022,2027)),("G1G2",range(2021,2026))] for y in ys]
        refs={}
        for source,y in specs:
            repo=source if source!="G1G2" else "keirin-market-analysis-"
            if repo not in refs:
                refs[repo]=subprocess.check_output(["git","ls-remote","https://github.com/yuhevita-wq/"+repo+".git","refs/heads/main"],text=True).split()[0]
            if source=="G1G2":
                name=f"g1-g2-{y}-non-girls"+("-corrected" if y==2021 else "")+".zip"
                rel="data/grade_races/g1g2/"+name
            else:
                name=f"{source.lower()}_{y}.sqlite.gz"; rel="data/ready/"+name
            url=f"https://raw.githubusercontent.com/yuhevita-wq/{repo}/{refs[repo]}/{rel}"
            path=d/name
            with urllib.request.urlopen(url,timeout=180) as resp,open(path,"wb") as f:
                while b:=resp.read(1<<20): f.write(b)
            digest=sha(path)
            if source=="G1G2": n=read_zip(path,source,rel)
            else:
                db=d/"source.sqlite"
                with gzip.open(path,"rb") as f,open(db,"wb") as o:
                    while b:=f.read(1<<20): o.write(b)
                n=read_sql(db,source,rel);db.unlink()
            AUDIT["sources"].append({"source":source,"year":y,"url":url,"sha256":digest,"finals":n})
            path.unlink()
            print("INGEST",source,y,n,flush=True)
def key(c,ordered): return tuple(c) if ordered else tuple(sorted(c))
def build():
    races=[]
    for rid,x in DATA.items():
        def skip(reason): AUDIT["excluded"][reason]=AUDIT["excluded"].get(reason,0)+1
        r=x["r"]; date=norm(r.get("race_date"))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}",date): skip("date");continue
        entries=x["entries"]; cars=[norm(e.get("car_no")) for e in entries]
        if len(cars)<3 or len(cars)>9 or len(set(cars))!=len(cars) or not all(re.fullmatch("[1-9]",c) for c in cars): skip("entries");continue
        es={int(c):e for c,e in zip(cars,entries)}
        if any(norm(e.get("class")) in ("L1","L2") for e in entries):skip("girls");continue
        rank=defaultdict(list)
        for row in x["results"]:
            p=norm(row.get("finish_position"));c=norm(row.get("car_no"))
            if p in ("1","2","3") and re.fullmatch("[1-9]",c):rank[int(p)].append(int(c))
        if any(len(rank[i])!=1 for i in (1,2,3)):skip("missing_or_tied_podium");continue
        podium=tuple(rank[i][0] for i in (1,2,3))
        if len(set(podium))!=3 or not set(podium)<=set(es):skip("invalid_podium");continue
        payouts=defaultdict(dict)
        for p in x["payouts"]:
            b=LABELS.get(norm(p.get("ticket_type")));v=num(p.get("payout_yen"))
            if not b or norm(p.get("status"))!="paid" or not np.isfinite(v) or v<=0:continue
            combo=tuple(map(int,re.findall("[1-9]",norm(p.get("combination")))))
            k,ordered,_=BETS[b]
            if len(combo)==k and len(set(combo))==k and set(combo)<=set(es):
                payouts[b][key(combo,ordered)]=v
        valid={}
        for b,(k,ordered,n) in BETS.items():
            expected={key(c,ordered) for c in itertools.combinations(podium,k)} if b=="wide" else {key(podium[:k],ordered)}
            if set(payouts[b])==expected: valid[b]=payouts[b]
        if not valid:skip("no_verified_payout");continue
        races.append({"rid":rid,"date":date,"group":x["group"],"r":r,"es":es,"payouts":valid})
    return sorted(races,key=lambda x:(x["date"],x["rid"]))
def features(r,b):
    k,ordered,_=BETS[b]; es=r["es"]; cars=sorted(es)
    base={c:np.array([num(es[c].get(f)) for f in FIELDS],dtype=float) for c in cars}
    line={}
    for j,part in enumerate(norm(r["r"].get("predicted_line_formation")).split("/")):
        for p,c in enumerate(re.findall("[1-9]",part)):line[int(c)]=(j,p+1,len(re.findall("[1-9]",part)))
    for c in cars:
        if c in line:base[c][-2:]=line[c][1:]
    a=np.stack([base[c] for c in cars]); finite=np.isfinite(a)
    mean=np.divide(np.nansum(a,axis=0),finite.sum(axis=0),out=np.full(a.shape[1],np.nan),where=finite.sum(axis=0)>0)
    spread=np.sqrt(np.divide(np.nansum((a-mean)**2,axis=0),finite.sum(axis=0),out=np.full(a.shape[1],np.nan),where=finite.sum(axis=0)>0))
    line_sizes=sorted(Counter(line[c][0] for c in cars if c in line).values(),reverse=True)
    track=norm(r["r"].get("track")); track_code=int(r["rid"][:2]) if r["rid"][:2].isdigit() else np.nan
    context=[len(cars),len(line_sizes) if line else np.nan,*((line_sizes+[0]*9)[:9]),track_code]
    combos=list(itertools.permutations(cars,k) if ordered else itertools.combinations(cars,k))
    X=[]; baseline=[]
    def score(c):return base[c][3] if np.isfinite(base[c][3]) else -1e9
    for c in combos:
        cs=c if ordered else tuple(sorted(c,key=lambda x:(-score(x),x)))
        v=list(context)+list(mean)+list(spread)
        for q in cs:
            e=es[q];sty=norm(e.get("style"));cls=norm(e.get("class"))
            v.extend([q,*base[q],*(base[q]-mean),*[float(sty==s) for s in ("逃","両","追")],*[float(cls==s) for s in ("SS","S1","S2","A1","A2","A3")]])
        for i,j in itertools.combinations(cs,2):
            v.extend([float(line[i][0]==line[j][0]) if i in line and j in line else np.nan,
                      float(norm(es[i].get("prefecture"))==norm(es[j].get("prefecture"))) if es[i].get("prefecture") and es[j].get("prefecture") else np.nan,*abs(base[i]-base[j])])
        X.append(v);baseline.append(sum((k-i if ordered else 1)*score(q) for i,q in enumerate(cs)))
    paid=r["payouts"][b]; returns=np.array([paid.get(key(c,ordered),0) for c in combos],dtype=float)
    return np.asarray(X,dtype=np.float32),returns,np.asarray(baseline)
def split(g,d):
    if g.startswith(("F1","F2")):return "train" if d<"2026-01-01" else "validation" if d<"2026-07-01" else "test"
    if g=="G3":return "train" if d<"2025-01-01" else "validation" if d<"2025-07-01" else "test"
    return "train" if d<"2024-01-01" else "validation" if d<"2025-01-01" else "test"
def evaluate(items,preds,bet):
    rebate=0.0 if bet=="wide" else 0.05
    results={}
    for k in (1,2,3,4,5,6,8,10):
        stake=pay=hits=0
        monthly=defaultdict(lambda:[0,0]); records=[]
        for (r,X,ret,base),p in zip(items,preds):
            ids=np.argsort(-p,kind="stable")[:k];s=100*len(ids);a=float(ret[ids].sum())
            stake+=s;pay+=a;hits+=int(a>0);m=monthly[r["date"][:7]];m[0]+=s;m[1]+=a
            records.append((s,a))
        cum=peak=dd=0
        for s,a in records: 
            cum+=a-s;peak=max(peak,cum);dd=max(dd,peak-cum)
        results[str(k)]={"races":len(items),"tickets":stake//100,"hits":hits,"stake":stake,"payout":pay,"roi":100*pay/stake,"rebate_rate":rebate,"points_yen":stake*rebate,"roi_with_points":100*pay/stake+100*rebate,"net_with_points":pay-stake*(1-rebate),"max_drawdown_without_points":dd,"monthly":{m:{"stake":s,"payout":a,"roi":100*a/s} for m,(s,a) in sorted(monthly.items())}}
    return results
def predict(m,items):return [m.predict_proba(x[1])[:,1] for x in items]
def metric(items,preds):
    y=np.concatenate([x[2]>0 for x in items]);p=np.clip(np.concatenate(preds),1e-7,1-1e-7)
    return {"logloss":float(log_loss(y,p,labels=[False,True])),"brier":float(brier_score_loss(y,p))}
def run(races):
    report={}
    for g in sorted(set(r["group"] for r in races)):
        rr=[r for r in races if r["group"]==g];report[g]={}
        for b in BETS:
            parts=defaultdict(list)
            for r in rr:
                if b in r["payouts"]:
                    X,ret,base=features(r,b);parts[split(g,r["date"])].append((r,X,ret,base))
            ns={p:len(parts[p]) for p in ("train","validation","test")}
            if min(ns.values())<20:
                report[g][b]={"status":"insufficient_races","counts":ns};continue
            tr,va,te=(parts[p] for p in ("train","validation","test"))
            X=np.concatenate([x[1] for x in tr]);y=np.concatenate([x[2]>0 for x in tr])
            models={"logistic":make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(max_iter=300,C=.1)),
                    "hist_gradient":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=5,learning_rate=.08,random_state=17,early_stopping=False)}
            valid={}; fitted={}
            for name,model in models.items():
                model.fit(X,y);pv=predict(model,va);valid[name]=metric(va,pv);fitted[name]=model
            selected=min(valid,key=lambda n:valid[n]["logloss"]);model=fitted[selected]
            pv=predict(model,va);pt=predict(model,te)
            val=evaluate(va,pv,b);test=evaluate(te,pt,b)
            # Exploratory ticket-count choice is frozen on validation only, never on test.
            chosen=max(val,key=lambda k:val[k]["roi"])
            report[g][b]={"status":"evaluated","counts":ns,"validation_models":valid,"selected_model":selected,"validation":val,"test":test,"test_metrics":metric(te,pt),"validation_selected_k":chosen,"test_at_frozen_k":test[chosen],"score_only_test":evaluate(te,[x[3] for x in te],b)}
            joblib.dump(model,OUT/f"{g}_{b}.joblib")
            (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
            print("EVAL",g,b,ns,selected,chosen,test[chosen]["roi"],flush=True)
    (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if not any(v.get("status")=="evaluated" for group in report.values() for v in group.values()):raise RuntimeError("no valid model evaluation")
if __name__=="__main__":
    ingest()
    races=build()
    AUDIT["usable_finals"]=len(races)
    AUDIT["groups"]=dict(Counter(r["group"] for r in races))
    AUDIT["scope"]="Non-girls F1/F2 2025-2026, G3 2022-2026H1, G1/G2 2021-2025; partial coverage; finals only; archived snapshots not certified pre-deadline."
    (OUT/"audit.json").write_text(json.dumps(AUDIT,ensure_ascii=False,indent=2))
    run(races)
