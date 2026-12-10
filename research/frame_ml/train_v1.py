"""Frame-only ML v1: archive racecards, official paid outcomes, temporal holdout."""
import json, re, zipfile, unicodedata, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT=Path("research/frame_ml/output")
OUT.mkdir(parents=True,exist_ok=True)
FRAME={1:1,2:2,3:3,4:4,5:4,6:5,7:5,8:6,9:6}
PAIRS=[(a,b) for a in range(1,10) for b in range(1,10) if a!=b]
ORDERED=sorted({(FRAME[a],FRAME[b]) for a,b in PAIRS})
UNORDERED=sorted({tuple(sorted(p)) for p in ORDERED})
assert len(PAIRS)==72 and len(ORDERED)==33 and len(UNORDERED)==18
O_IDX=np.array([ORDERED.index((FRAME[a],FRAME[b])) for a,b in PAIRS])
U_IDX=np.array([UNORDERED.index(tuple(sorted(p))) for p in ORDERED])
FEATURES=["age","term","gear","score","s_count","b_count","nige_count","makuri_count","sashi_count","mark_count","first_count","second_count","third_count","outside_count","win_rate","top2_rate","top3_rate","line_position","line_size"]
META=["score","b_count","win_rate","top2_rate","top3_rate","line_position","line_size"]
TYPES={"2車単":"car","2枠単":"ord","2枠複":"un"}
QC=Counter()
SOURCES=[]
def num(x):
    try:
        v=float(x)
        return v if np.isfinite(v) else np.nan
    except (ValueError,TypeError): return np.nan
def norm(x): return unicodedata.normalize("NFKC",str(x)).strip()
def parse(x):
    s=norm(x)
    if not re.fullmatch(r"[1-9]\s*[-=＝－−→–]\s*[1-9]",s): return None
    return tuple(map(int,re.findall(r"\d",s)))
def fold(d):
    if "2021-01-01"<=d<"2025-01-01":return "train"
    if "2025-01-01"<=d<"2025-07-01":return "valid"
    if "2025-07-01"<=d<="2026-06-30":return "test"
def load_csv(source,name):
    if isinstance(source,zipfile.ZipFile):
        names=[p for p in source.namelist() if Path(p).name==name]
        if len(names)!=1:raise ValueError("ambiguous or missing "+name)
        with source.open(names[0]) as f:return pd.read_csv(f,dtype=str,keep_default_na=False,encoding="utf-8-sig")
    return pd.read_csv(source/name,dtype=str,keep_default_na=False,encoding="utf-8-sig")
def source_paths():
    z=sorted(Path("data/grade_races").rglob("*.zip"))
    f=[]
    for root in [Path("data/2023/s_class_f1_all_parts"),Path("data/2024/s_class_f1_all_parts"),Path("data/2025/s_class_f1_all_parts"),Path("data/2026_h1/s_class_f1_all")]:
        if root.exists():f.extend(sorted({p.parent for p in root.rglob("entries.csv") if (p.parent/"payouts.csv").exists() and (p.parent/"races.csv").exists()}))
    return z+f
def row_context(r):
    grade=norm(r.get("meeting_grade","")).upper()
    typ=norm(r.get("race_type",""))
    return [float(grade==g) for g in ("G1","G2","G3","F1","F2")]+[float(t in typ) for t in ("予選","特選","準決勝","決勝","選抜","一般","優秀")]+[num(r.get("race_no")),num(str(r["race_id"])[0:2])]
def frame_summary(v):
    # Fixed dimensions, missing values are retained, not replaced with labels.
    arr=np.asarray(v)
    valid=np.isfinite(arr)
    count=valid.sum(axis=0)
    mean=np.divide(np.where(valid,arr,0).sum(axis=0),count,out=np.full(arr.shape[1],np.nan),where=count>0)
    mn=np.where(valid,arr,np.inf).min(axis=0)
    mx=np.where(valid,arr,-np.inf).max(axis=0)
    mn[count==0]=np.nan;mx[count==0]=np.nan
    return np.concatenate([mean,mn,mx])
def get_line(r):
    parts=str(r.get("predicted_line_formation","")).split("/")
    lm={}
    for i,part in enumerate(parts):
        cars=[int(v) for v in re.findall(r"[1-9]",part)]
        for p,c in enumerate(cars):
            if c in lm:return {}
            lm[c]=(i,p+1,len(cars))
    return lm if set(lm)==set(range(1,10)) else {}
def features(r,e):
    base=np.array([[num(e[c].get(k)) for k in FEATURES] for c in range(1,10)],dtype=np.float32)
    lm=get_line(r)
    if not lm: QC["missing_or_invalid_line"]+=1
    else:
        for c in range(1,10):base[c-1,-2:]=lm[c][1:]
    score=base[:,FEATURES.index("score")]
    if np.isfinite(score).sum()<7: return None
    v={}
    for c in range(1,10):
        row=e[c];s=norm(row.get("style",""))
        v[c]=np.r_[base[c-1],float(c),float(FRAME[c]),float(sum(score[c-1]<score)),score[c-1]-np.nanmean(score),[float(t in s) for t in ("逃","追","両")]]
    ctx=row_context(r)
    def same(a,b):return float(lm[a][0]==lm[b][0]) if lm else np.nan
    cx=np.array([np.r_[ctx,v[a],v[b],v[a][:len(FEATURES)]-v[b][:len(FEATURES)],same(a,b)] for a,b in PAIRS],dtype=np.float32)
    members={f:[c for c in v if FRAME[c]==f] for f in range(1,7)}
    agg={f:frame_summary([base[c-1,[FEATURES.index(k) for k in META]] for c in cs]) for f,cs in members.items()}
    def fp(a,b):
        links=[same(i,j) for i in members[a] for j in members[b] if i!=j]
        return np.r_[ctx,a,b,len(members[a]),len(members[b]),agg[a],agg[b],agg[a]-agg[b],np.mean(links),len(links)]
    ox=np.asarray([fp(a,b) for a,b in ORDERED],dtype=np.float32)
    ux=np.asarray([fp(a,b) for a,b in UNORDERED],dtype=np.float32)
    return cx,ox,ux
def records():
    seen=set()
    for p in source_paths():
        z=zipfile.ZipFile(p) if p.suffix==".zip" else p
        counts=Counter()
        try:
            rr=load_csv(z,"races.csv");ee=load_csv(z,"entries.csv");pp=load_csv(z,"payouts.csv")
        finally:
            if isinstance(z,zipfile.ZipFile):z.close()
        eg={str(k):g for k,g in ee.groupby("race_id",sort=False)}
        pp=pp[(pp["status"]=="paid") & pp["ticket_type"].isin(TYPES)]
        pg={str(k):g for k,g in pp.groupby("race_id",sort=False)}
        for r in rr.to_dict("records"):
            rid=str(r["race_id"]);day=str(r["race_date"]);split=fold(day)
            counts["source_races"]+=1
            if split is None or rid in seen: continue
            if num(r.get("entry_count"))!=9:continue
            counts["nine_car"]+=1
            if rid not in pg or rid not in eg:continue
            pay=defaultdict(dict);bad=False
            for t in pg[rid].to_dict("records"):
                kind=TYPES[t["ticket_type"]]; k=parse(t["combination"]);y=num(t["payout_yen"])
                if k is None or not np.isfinite(y) or y<=0:bad=True;break
                if kind=="un":k=tuple(sorted(k))
                if k in pay[kind] and pay[kind][k]!=y:bad=True;break
                pay[kind][k]=int(y)
            # Confirm actual sale via paid frame records. Exclude dead heats explicitly.
            if bad or not all(len(pay[t])==1 for t in ("car","ord","un")):
                counts["missing_frame_sale_or_ambiguous_result"]+=1;continue
            c,o,u=[next(iter(pay[t])) for t in ("car","ord","un")]
            if c not in PAIRS or o not in ORDERED or u not in UNORDERED or (FRAME[c[0]],FRAME[c[1]])!=o or tuple(sorted(o))!=u:
                counts["frame_label_mismatch"]+=1;continue
            e={int(num(x["car_no"])):x for x in eg[rid].to_dict("records") if np.isfinite(num(x["car_no"]))}
            if set(e)!=set(range(1,10)) or len(eg[rid])!=9:
                counts["invalid_entries"]+=1;continue
            f=features(r,e)
            if f is None:counts["missing_scores"]+=1;continue
            seen.add(rid);counts["usable"]+=1
            yield {"rid":rid,"day":day,"split":split,"grade":norm(r.get("meeting_grade","")),"f":f,"labels":(PAIRS.index(c),ORDERED.index(o),UNORDERED.index(u)),"payout":(pay["ord"][o],pay["un"][u])}
        SOURCES.append({"path":str(p),"counts":dict(counts)})
        print("SOURCE",p,dict(counts),flush=True)
def make_model(kind):
    if kind=="logit":return make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),LogisticRegression(max_iter=300,C=.25,random_state=42))
    return HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=31,min_samples_leaf=60,learning_rate=.08,l2_regularization=2,early_stopping=False,random_state=42)
def normalize(p):
    p=np.clip(p,1e-12,None)
    return p/p.sum(axis=1,keepdims=True)
def agg(p,idx,n):
    return np.stack([p[:,idx==i].sum(axis=1) for i in range(n)],axis=1)
def labels(r,k):return np.asarray([x["labels"][k] for x in r])
def measure(rows,p,k):
    lab=labels(rows,k);order=np.argsort(-p,axis=1,kind="stable")
    n=len(rows)
    result={"races":n,"log_loss":float(-np.log(np.clip(p[np.arange(n),lab],1e-12,1)).mean()),"brier":float(np.mean(np.sum((p-np.eye(p.shape[1])[lab])**2,axis=1)))}
    if k==0:return result
    payout=np.array([r["payout"][k-1] for r in rows])
    for q in (1,2,3):
        hit=(order[:,:q]==lab[:,None]).any(axis=1)
        result[str(q)]={"hit_rate_pct":float(hit.mean()*100),"stake_yen":n*q*100,"payout_yen":int(payout[hit].sum()),"historical_roi_pct":float(payout[hit].sum()/(n*q))}
    return result
def run():
    groups=defaultdict(list)
    for r in records():groups[r["split"]].append(r)
    report={"coverage":SOURCES,"quality":dict(QC),"counts":{k:len(v) for k,v in groups.items()},"protocol":{"train":"2021-2024","validation":"2025 H1","test":"2025 H2 to 2026 H1","source":"9-car paid frames, official payouts, archived published racecards; no odds or results in features","excluded":"ambiguous results, missing cards and non-sales; no fabricated data","top_k":"fixed diagnostics, 100 yen per hypothetical ticket; no real wagers"}}
    (OUT/"coverage.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("COUNTS",report["counts"],flush=True)
    if any(len(groups[k])<300 for k in ("train","valid","test")):raise RuntimeError("insufficient supervised data, see coverage")
    preds=defaultdict(dict)
    for k,n in enumerate((72,33,18)):
        x=np.concatenate([r["f"][k] for r in groups["train"]])
        y=(np.arange(n)[None,:]==labels(groups["train"],k)[:,None]).ravel().astype(np.int8)
        for kind in ("logit","histgb"):
            model=make_model(kind)
            with threadpool_limits(limits=4):
                model.fit(x,y)
                for split in ("valid","test"):
                    xx=np.concatenate([r["f"][k] for r in groups[split]])
                    p=normalize(model.predict_proba(xx)[:,1].reshape(-1,n))
                    if k==0:
                        po=agg(p,O_IDX,33)
                        preds[split]["car_"+kind]=(po,agg(po,U_IDX,18))
                    else:
                        preds[split]["direct_"+str(k)+"_"+kind]=p
            print("FIT",k,kind,"samples",len(y),"positive",int(y.sum()),flush=True)
        del x,y
    all_scores={}
    for k,n in ((1,33),(2,18)):
        models={}
        for split in ("valid","test"):
            d=preds[split];m={key:val[k-1] for key,val in d.items() if key.startswith("car_")}
            for kind in ("logit","histgb"):
                m["direct_"+kind]=d["direct_"+str(k)+"_"+kind]
                if k==2:m["ordered_marginal_"+kind]=agg(d["direct_1_"+kind],U_IDX,18)
                for w in (.25,.5,.75):m["blend_"+kind+"_"+str(w)]=w*m["direct_"+kind]+(1-w)*m["car_"+kind]
            m["uniform"]=np.full((len(groups[split]),n),1/n)
            # Uniform car probabilities -> natural frame multiplicity baseline.
            po=agg(np.full((len(groups[split]),72),1/72),O_IDX,33)
            m["car_multiplicity_prior"]=po if k==1 else agg(po,U_IDX,18)
            models[split]=m
        val={name:measure(groups["valid"],p,k) for name,p in models["valid"].items()}
        chosen=min(val,key=lambda name:val[name]["log_loss"])
        test={name:measure(groups["test"],p,k) for name,p in models["test"].items()}
        p=models["test"][chosen]
        segments={}
        for field in ("month","grade"):
            partition=defaultdict(list)
            for i,r in enumerate(groups["test"]):partition[r["day"][:7] if field=="month" else r["grade"]].append(i)
            segments[field]={name:measure([groups["test"][i] for i in ids],p[ids],k) for name,ids in sorted(partition.items())}
        all_scores["2枠単" if k==1 else "2枠複"]={"validation_logloss_selected":chosen,"validation":val,"locked_test":test,"selected_test_segments":segments}
    report["models"]=all_scores
    report["status"]="COMPLETE"
    (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("COMPLETE",json.dumps({k:{"selected":v["validation_logloss_selected"],"test":v["locked_test"][v["validation_logloss_selected"]]} for k,v in all_scores.items()},ensure_ascii=False),flush=True)
if __name__=="__main__":run()
