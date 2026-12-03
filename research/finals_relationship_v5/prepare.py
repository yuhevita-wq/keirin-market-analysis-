"""Chronological relationship features for V5 finals-only residual learning.
Historical outcomes are used only when history.date < target.date.
Declared lines, not observed in-race formations. No odds/payout predictors."""
import sys,math,json,sqlite3,itertools,hashlib,datetime
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"finals_points_20261204"))
import learn_points as base
v=base.v
OUT=Path("relationship_prepared");OUT.mkdir(exist_ok=True)
DB=Path("pair_history/pair_history.sqlite")
CLS=("SS","S1","S2","A1","A2","A3")
AUDIT=Counter()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def identity(e):
    n,p,t=(__import__("re").sub(r"\s+","",v.norm(e.get(k))) for k in ("player_name","prefecture","term"))
    t=__import__("re").sub("期$","",t)
    return "|".join((n,t,p)) if n and p and t.isdigit() else None
def dt(d):return datetime.date.fromisoformat(d)
def clean(x):return float(x) if x is not None and np.isfinite(x) else np.nan
def rate(x):
    a=np.asarray(x,dtype=float);a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan
def context(row):
    # Scores relative to the full field; no outcome, payout, identity, or future record.
    rid,a,b,ca,cb,rel,pa,pb,fa,fb,sa,sb,avg,n,final,day=row
    da=clean(sa)-avg;db=clean(sb)-avg
    miss=[int(not np.isfinite(da)),int(not np.isfinite(db))]
    da,db=np.nan_to_num([da,db],nan=0.)
    same=float(rel=="same_declared_line");unknown=float(rel=="unknown")
    return [da,db,da-db,abs(da-db),min(da,db),max(da,db),n,same,unknown,pa or 0,pb or 0,
            int(final is not None),same*(da-db),same*(da+db),same*(pa or 0),same*(pb or 0),
            *miss,*[int(ca==c) for c in CLS],*[int(cb==c) for c in CLS]]
def opponent_baselines(db):
    # Fit three independent contextual baselines on earlier half-years.
    # Targets: ahead, joint podium, joint top-two. Predictions are strictly forward.
    db.execute("CREATE TEMP TABLE field_stats AS SELECT race_id,AVG(score) avg,COUNT(*) n FROM riders GROUP BY race_id")
    db.execute("CREATE UNIQUE INDEX field_stats_id ON field_stats(race_id)")
    db.execute("CREATE TABLE IF NOT EXISTS v5_expected(race_id TEXT,a TEXT,b TEXT,ea REAL,e3 REAL,e2 REAL,PRIMARY KEY(race_id,a,b)) WITHOUT ROWID")
    db.execute("DELETE FROM v5_expected")
    starts=[f"{y}-{m:02d}-01" for y in range(2021,2028) for m in (1,7)]
    prior_x=[];prior_y=[];prior_w=[];records=[]
    query="""SELECT p.race_id,p.a,p.b,p.class_a,p.class_b,p.relation,p.pos_a,p.pos_b,p.finish_a,p.finish_b,
    ra.score,rb.score,fs.avg,fs.n,p.final_group,p.date
    FROM pairs p JOIN riders ra ON ra.race_id=p.race_id AND ra.car=p.car_a
    JOIN riders rb ON rb.race_id=p.race_id AND rb.car=p.car_b JOIN field_stats fs ON fs.race_id=p.race_id
    WHERE p.date>=? AND p.date<? AND p.finish_a IS NOT NULL AND p.finish_b IS NOT NULL AND p.finish_a!=p.finish_b
    AND fs.avg IS NOT NULL ORDER BY p.date,p.race_id"""
    for start,end in zip(starts,starts[1:]):
        rows=db.execute(query,(start,end)).fetchall()
        if not rows:continue
        X=np.asarray([context(r) for r in rows],dtype=np.float32)
        Y=np.asarray([[r[8]<r[9],r[8]<=3 and r[9]<=3,r[8]<=2 and r[9]<=2] for r in rows],dtype=np.int8)
        W=np.asarray([2/(r[13]*(r[13]-1)) for r in rows],dtype=np.float32)
        info={"period":[start,end],"rows":len(rows),"prior_rows":sum(len(x) for x in prior_y),"features":X.shape[1],"fitted":False}
        if prior_y:
            xx=np.concatenate(prior_x);yy=np.concatenate(prior_y);ww=np.concatenate(prior_w);ww=ww/ww.mean()
            pred=[];iters=[]
            for j in range(3):
                if len(np.unique(yy[:,j]))<2:break
                m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300,solver="lbfgs"))
                m.fit(xx,yy[:,j],logisticregression__sample_weight=ww)
                pred.append(m.predict_proba(X)[:,1]);iters.append(int(m[-1].n_iter_[0]))
            if len(pred)==3:
                db.executemany("INSERT INTO v5_expected VALUES(?,?,?,?,?,?)",((r[0],r[1],r[2],float(p[0]),float(p[1]),float(p[2])) for r,p in zip(rows,np.asarray(pred).T)))
                db.commit();info.update(fitted=True,iterations=iters,predictions=len(rows))
        records.append(info);print("OPPONENT BASELINE",info,flush=True)
        prior_x.append(X);prior_y.append(Y);prior_w.append(W)
    return records

def prior_pair(db,ida,idb,ca,cb,day):
    if not ida or not idb or not ca or not cb or ida==idb:return []
    rev=ida>idb
    if rev:ida,idb,ca,cb=idb,ida,cb,ca
    sql="""SELECT p.date,p.relation,p.pos_a,p.pos_b,p.finish_a,p.finish_b,p.final_group,e.ea,e.e3,e.e2
    FROM pairs p LEFT JOIN v5_expected e ON e.race_id=p.race_id AND e.a=p.a AND e.b=p.b
    WHERE p.a=? AND p.b=? AND p.class_a=? AND p.class_b=? AND p.date<?
    AND p.finish_a IS NOT NULL AND p.finish_b IS NOT NULL AND p.finish_a!=p.finish_b
    ORDER BY p.date"""
    out=[]
    for d,rel,pa,pb,fa,fb,fin,ea,e3,e2 in db.execute(sql,(ida,idb,ca,cb,day)):
        assert d<day
        if rev:pa,pb,fa,fb,ea=pb,pa,fb,fa,None if ea is None else 1-ea
        out.append((d,rel,pa,pb,fa,fb,fin,ea,e3,e2))
    return out
def stats(rows,day):
    if not rows:return [0.,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan]
    a=np.array([[r[4]<r[5],r[4]<=3 and r[5]<=3,r[4]<=2 and r[5]<=2,r[4],r[5],(dt(day)-dt(r[0])).days] for r in rows],float)
    return [math.log1p(len(rows)),*a[:,:5].mean(axis=0).tolist(),math.log1p(float(a[:,5].min()))]
def resid(rows):
    valid=[r for r in rows if all(x is not None for x in r[7:])]
    if not valid:return [0.,np.nan,np.nan,np.nan]
    a=np.asarray([[float(r[4]<r[5])-r[7],float(r[4]<=3 and r[5]<=3)-r[8],float(r[4]<=2 and r[5]<=2)-r[9]] for r in valid])
    return [math.log1p(len(valid)),*a.mean(axis=0).tolist()]
def triple_index(db):
    # All triples that belonged to one declared line, in declared position order.
    # Exact class context; no collapsing across promotions/demotions.
    index=defaultdict(list)
    sql="""SELECT l.race_id,l.line_id,l.line_pos,l.identity,l.finish,r.date,u.class
    FROM line_members l JOIN races r ON r.race_id=l.race_id
    JOIN riders u ON u.race_id=l.race_id AND u.car=l.car
    ORDER BY l.race_id,l.line_id,l.line_pos"""
    for _,g in itertools.groupby(db.execute(sql),key=lambda r:(r[0],r[1])):
        group=list(g)
        for t in itertools.combinations(group,3):
            if any(not r[3] or not r[6] or r[4] is None for r in t):continue
            ordered=tuple((r[3],r[6]) for r in t)
            key=tuple(sorted(ordered))
            index[key].append((t[0][5],ordered,tuple(r[2] for r in t),tuple(r[4] for r in t)))
    print("TRIPLE HISTORY",len(index),sum(map(len,index.values())),flush=True)
    return index
def trstats(rows):
    if not rows:return [0.,np.nan,np.nan,np.nan]
    a=np.asarray([[sum(f<=3 for f in r[3])==3,sum(f<=3 for f in r[3])>=2,np.mean(r[3])] for r in rows],float)
    return [math.log1p(len(rows)),*a.mean(axis=0).tolist()]
def nanmean_rows(rows,n):
    if not rows:return [np.nan]*n
    a=np.asarray(rows,dtype=float);m=np.isfinite(a);s=np.where(m,a,0).sum(axis=0);cnt=m.sum(axis=0)
    return np.divide(s,cnt,out=np.full(n,np.nan),where=cnt>0).tolist()
def feature_race(db,index,a,p):
    r=a["r"];day=r["date"];es=r["es"];lm=r["lm"];cars=sorted(es)
    ids={c:identity(es[c]) for c in cars};cls={c:v.norm(es[c].get("class")) for c in cars}
    # Verify current key and class against the actual archive row; unresolved pairs remain missing.
    current={c:(i,k) for c,i,k in db.execute("SELECT car,identity,class FROM riders WHERE race_id=?",(r["rid"],))}
    if current:AUDIT["matched_races"]+=1
    for c in cars:
        if current.get(c)!=(ids[c],cls[c]):
            ids[c]=None;AUDIT["current_identity_mismatch"]+=1
    f={};allhist={}
    for u,w in itertools.permutations(cars,2):
        rows=prior_pair(db,ids[u],ids[w],cls[u],cls[w],day)
        same=[x for x in rows if x[1]=="same_declared_line"];diff=[x for x in rows if x[1]=="different_declared_line"]
        roles=[x for x in same if x[2:4]==(lm[u][1],lm[w][1])]
        finals=[x for x in rows if x[6] is not None]
        s,d=stats(same,day),stats(diff,day)
        delta=[s[j]-d[j] if same and diff else np.nan for j in (1,2,3)]
        f[u,w]={"duel":stats(rows,day)+d+stats(finals,day),"line":s+delta,"role":stats(roles,day),
                "residual":resid(rows)+resid(diff)+resid(same)+resid(roles)}
        if u<w:
            AUDIT["pairs"]+=1;AUDIT["history_pairs"]+=bool(rows)
            AUDIT["same_current_pairs"]+=lm[u][0]==lm[w][0]
            AUDIT["same_current_prior"]+=lm[u][0]==lm[w][0] and bool(same)
            AUDIT["same_current_role_prior"]+=lm[u][0]==lm[w][0] and bool(roles)
            AUDIT["residual_pairs"]+=bool([x for x in rows if x[7] is not None])
    triple={}
    for cs in itertools.combinations(cars,3):
        ordered=tuple(sorted(cs,key=lambda c:lm[c][1]))
        if len({lm[c][0] for c in cs})!=1 or any(not ids[c] or not cls[c] for c in cs):
            triple[tuple(sorted(cs))]=[0.,0.,np.nan,np.nan,np.nan,0.,np.nan,np.nan,np.nan];continue
        pair=tuple((ids[c],cls[c]) for c in ordered);key=tuple(sorted(pair))
        hist=[x for x in index.get(key,[]) if x[0]<day]
        roles=[x for x in hist if x[1]==pair and x[2]==tuple(lm[c][1] for c in ordered)]
        triple[tuple(sorted(cs))]=[1.,*trstats(hist),*trstats(roles)]
        AUDIT["current_triples"]+=1;AUDIT["prior_triples"]+=bool(hist);AUDIT["prior_exact_triples"]+=bool(roles)
    keys=("duel","line","role","residual")
    sizes={k:len(next(iter(f.values()))[k]) for k in keys}
    # Each candidate includes the histories of its three pairs plus each rider's
    # relations to its actual current line mates / all other riders, including outsiders.
    rider_context={}
    for u in cars:
        mates=[w for w in cars if w!=u and lm[u][0]==lm[w][0]]
        opponents=[w for w in cars if w!=u and lm[u][0]!=lm[w][0]]
        rider_context[u]={
            "duel":nanmean_rows([f[u,w]["duel"] for w in opponents],sizes["duel"]),
            "line":nanmean_rows([f[u,w]["line"] for w in mates],sizes["line"]),
            "role":nanmean_rows([f[u,w]["role"] for w in mates],sizes["role"]),
            "residual":nanmean_rows([f[u,w]["residual"] for w in mates],sizes["residual"]),
            "triple":nanmean_rows([z for cs,z in triple.items() if u in cs and z[0]==1],9)}
    blocks={k:[] for k in (*keys,"triple")}
    for c in a["c"]:
        for k in keys:
            blocks[k].append([z for u,w in itertools.combinations(c,2) for z in f[u,w][k]]+[z for u in c for z in rider_context[u][k]])
        blocks["triple"].append(triple[tuple(sorted(c))]+[z for u in c for z in rider_context[u]["triple"]])
    X={k:np.asarray(z,dtype=np.float32) for k,z in blocks.items()}
    assert all(len(z)==len(p) for z in X.values()) and np.isclose(np.sum(p),1)
    return {"r":r,"c":a["c"],"y":a["y"],"pat":a["pat"],"p":np.asarray(p,dtype=np.float64),"X":X}
def main():
    # Frozen database artifact and V2 predictions, not a re-ingestion of moving main.
    original=sha(DB)
    db=sqlite3.connect(DB)
    assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
    counts={t:db.execute("SELECT COUNT(*) FROM "+t).fetchone()[0] for t in ("races","pairs","riders","line_members")}
    assert counts["races"]==49947 and counts["pairs"]==1184671
    baselines=opponent_baselines(db)
    index=triple_index(db)
    folds,hold,manifest=base.load()
    results=[]
    for j,fold in enumerate([*folds,hold]):
        a=[feature_race(db,index,x,p) for x,p in fold]
        assert len(a)==len(fold)
        results.append(a)
        print("FEATURE FOLD",j,len(a),sum(len(x["c"]) for x in a),{k:z.shape[1] for k,z in a[0]["X"].items()},dict(AUDIT),flush=True)
    db.close()
    assert AUDIT["matched_races"]>0.99*sum(map(len,results))
    assert AUDIT["history_pairs"]>0 and AUDIT["residual_pairs"]>0 and AUDIT["prior_triples"]>0
    joblib.dump(results,OUT/"folds.joblib",compress=3)
    report={"base":manifest,"history_db_sha256":original,"history_counts":counts,"opponent_baselines":baselines,
            "feature_audit":dict(AUDIT),"fold_sizes":list(map(len,results)),"blocks":{k:z.shape[1] for k,z in results[0][0]["X"].items()},
            "folds_sha256":sha(OUT/"folds.joblib"),"limits":["Composite identity, not official rider ID; declared line, not in-race formation.",
            "Strict earlier date and exact pair class; half-year context baseline fitted only on preceding periods.",
            "F1/F2/G3/G1/G2 existing archive only, no additional external data or rider-detail archive integration."]}
    dump(OUT/"manifest.json",report);print("PREP COMPLETE",report["fold_sizes"],flush=True)
if __name__=="__main__":main()
