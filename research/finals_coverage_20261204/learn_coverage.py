"""V4: outcome-supervised coverage research. No payout targets or price inputs.
V2 frozen podium distribution as base, with prequential calibration. All prefix
counts evaluated. Separate count selection learned from historical hit labels."""
import sys, json, math, argparse, itertools
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import joblib
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
KINDS=('logistic','hist','lightgbm','catboost')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"finals_points_20261204"))
import learn_points as base
v=base.v
OUT=Path("coverage_output");OUT.mkdir(exist_ok=True)
SEED=1204
BET=list(v.BETS)

def dump(path,ob):path.write_text(json.dumps(ob,ensure_ascii=False,indent=2,allow_nan=False))
def vec(a,b):
    r=a["r"];lm=r["lm"];es=r["es"];c=a["c"]
    k,o,_=v.BETS[b]
    tickets=sorted({v.src.key(p[:k],o) for p in c} if b!="wide" else {tuple(sorted(z)) for p in c for z in itertools.combinations(p,2)})
    index={t:i for i,t in enumerate(tickets)}
    hits=np.asarray([[index[tuple(sorted(z))] for z in itertools.combinations(p,2)] if b=="wide" else [index[v.src.key(p[:k],o)]] for p in c],dtype=int)
    target=np.zeros(len(tickets));target[hits[a["y"]]]=1
    return tickets,hits,target

def build(a,p,b):
    tickets,hits,y=vec(a,b);r=a["r"];lm=r["lm"];es=r["es"]
    n=len(tickets);cars=sorted(es)
    marg=np.bincount(hits.ravel(),weights=np.repeat(p,hits.shape[1]),minlength=n)
    assert np.isclose(marg.sum(),hits.shape[1])
    pattern=np.asarray(a["pat"])
    patterns=np.bincount(pattern,weights=p,minlength=5)
    score={c:v.num(es[c].get("score")) for c in cars};avg=v.safe_mean(list(score.values()))
    rows=[]
    for i,t in enumerate(tickets):
        h=np.any(hits==i,axis=1)
        mass=np.bincount(pattern[h],weights=p[h],minlength=5)
        pos=[lm[c][1] for c in t];size=[lm[c][2] for c in t]
        fields=[]
        for c in t:
            e=es[c];fields.extend([score[c]-avg,v.num(e.get("b_count")),v.num(e.get("s_count")),v.num(e.get("top3_rate")),v.num(e.get("age")),lm[c][1],lm[c][2],len(r["history"][c])])
        rows.append([marg[i],math.log(max(marg[i],1e-12)),*patterns,*mass, len(cars),n,*[float(r["group"]==g) for g in v.GROUPS],len(set(lm[c][0] for c in t)),min(pos),max(pos),*pos,*size,*fields])
    X=np.nan_to_num(np.array(rows,dtype=np.float32),nan=0.,posinf=0.,neginf=0.)
    return {"X":X,"p":p,"marg":marg,"hits":hits,"y":y,"tickets":tickets,"a":a,"patterns":patterns,"n":n}

def materialize(f,b):return [build(a,p,b) for a,p in f if b in a["r"]["paid"]]
def fit_rank(rows,kind):
    X=np.concatenate([x["X"] for x in rows]);y=np.concatenate([x["y"] for x in rows])
    w=np.concatenate([np.full(x["n"],1/x["n"]) for x in rows]);w*=len(w)/w.sum()
    if kind=="logistic":
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=600))
        m.fit(X,y,logisticregression__sample_weight=w)
    elif kind=="lightgbm":
        m=LGBMClassifier(n_estimators=240,num_leaves=15,min_child_samples=60,learning_rate=.04,reg_lambda=10,n_jobs=2,verbosity=-1,random_state=SEED)
        m.fit(X,y,sample_weight=w)
    elif kind=="catboost":
        m=CatBoostClassifier(iterations=240,depth=5,learning_rate=.04,l2_leaf_reg=10,thread_count=2,verbose=False,allow_writing_files=False,random_seed=SEED)
        m.fit(X,y,sample_weight=w)
    else:
        m=HistGradientBoostingClassifier(max_iter=220,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=10,learning_rate=.04,early_stopping=False,random_state=SEED)
        m.fit(X,y,sample_weight=w)
    return m,{"races":len(rows),"rows":len(y),"positive":int(y.sum()),"features":X.shape[1],"iterations":int(np.max(m[-1].n_iter_)) if kind=="logistic" else int(m.n_estimators_) if kind=="lightgbm" else int(m.tree_count_) if kind=="catboost" else int(m.n_iter_)}
def ranking(row,model,blend,b):
    q=model.predict_proba(row["X"])[:,1] if model is not None else row["marg"]
    if b!="wide":q=q/q.sum()
    else:q=q*3/max(q.sum(),1e-12);q=np.minimum(q,1.)
    return (1-blend)*row["marg"]+blend*q

def order_tickets(row,q,method,b):
    n=row["n"]
    if method=="rank" or b!="wide":
        return np.argsort(-q,kind="stable")
    # For wide: exact marginal union coverage under the frozen podium probability.
    # Every new ticket adds probability only for podiums not already covered.
    hits=row["hits"];p=row["p"]
    remaining=np.ones(len(p),bool);chosen=np.zeros(n,bool);order=[]
    for i in range(n):
        gain=np.bincount(hits[remaining].ravel(),weights=np.repeat(p[remaining],hits.shape[1]),minlength=n)
        gain[chosen]=-np.inf
        j=int(np.argmax(gain));chosen[j]=True;order.append(j)
        remaining &= ~np.any(hits==j,axis=1)
    return np.asarray(order)

def curves(row,order):
    n=row["n"];inv=np.empty(n,int);inv[order]=np.arange(n)
    first=inv[row["hits"]].min(axis=1)
    cover=np.cumsum(np.bincount(first,weights=row["p"],minlength=n))
    label=(np.arange(n)>=first[row["a"]["y"]]).astype(float)
    assert np.isclose(cover[-1],1) and label[-1]==1 and np.all(np.diff(cover)>=-1e-9)
    return cover,label

def rank_metrics(rows,orders):
    ranks=[]
    for r,o in zip(rows,orders):
        _,h=curves(r,o);ranks.append(int(np.argmax(h))+1)
    maxn=max(r["n"] for r in rows)
    return {"races":len(rows),"mean_first_hit_rank":float(np.mean(ranks)),"mean_normalized_first_hit_rank":float(np.mean([a/r["n"] for a,r in zip(ranks,rows)])),"coverage_by_count":{str(k):float(np.mean(np.array(ranks)<=k)) for k in range(1,maxn+1)}}

def count_features(r,o,q):
    cover,label=curves(r,o);n=r["n"];k=np.arange(1,n+1,dtype=float)
    p=r["p"];a=r["a"];group=a["r"]["group"]
    context=[n,len(a["r"]["es"]),*r["patterns"],float(-np.sum(p*np.log(np.maximum(p,1e-15)))),*[int(group==g) for g in v.GROUPS]]
    X=np.column_stack([np.repeat(np.array(context)[None,:],n,axis=0),k,k/n,np.log1p(k),cover,np.diff(np.r_[0.,cover]),np.cumsum(q[o]),q[o]])
    return X.astype(np.float32),label,cover
def fit_count(rows,orders,qs,kind):
    features=[count_features(r,o,q) for r,o,q in zip(rows,orders,qs)]
    X=np.concatenate([a[0] for a in features]);y=np.concatenate([a[1] for a in features])
    w=np.concatenate([np.full(r["n"],1/r["n"]) for r in rows]);w*=len(w)/w.sum()
    if kind=="logistic":
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=600))
        m.fit(X,y,logisticregression__sample_weight=w)
    elif kind=="lightgbm":
        m=LGBMClassifier(n_estimators=220,num_leaves=15,min_child_samples=80,learning_rate=.04,reg_lambda=8,n_jobs=2,verbosity=-1,random_state=SEED)
        m.fit(X,y,sample_weight=w)
    elif kind=="catboost":
        m=CatBoostClassifier(iterations=220,depth=5,learning_rate=.04,l2_leaf_reg=8,thread_count=2,verbose=False,allow_writing_files=False,random_seed=SEED)
        m.fit(X,y,sample_weight=w)
    else:
        m=HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=8,learning_rate=.045,early_stopping=False,random_state=SEED)
        m.fit(X,y,sample_weight=w)
    return m,{"rows":len(y),"races":len(rows),"features":X.shape[1],"positive":int(y.sum()),"iterations":int(np.max(m[-1].n_iter_)) if kind=="logistic" else int(m.n_estimators_) if kind=="lightgbm" else int(m.tree_count_) if kind=="catboost" else int(m.n_iter_)}
def count_pred(r,o,q,m):
    X,y,c=count_features(r,o,q)
    if m is None:return c
    p=m.predict_proba(X)[:,1]
    # isotonic projection by cumulative maximum, terminal event is certain.
    p=np.maximum.accumulate(p);p[-1]=1.
    return p

def count_metrics(rows,orders,qs,m):
    losses=[];briers=[]
    for r,o,q in zip(rows,orders,qs):
        _,y,_=count_features(r,o,q);p=np.clip(count_pred(r,o,q,m),1e-8,1-1e-8)
        losses.append(float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))))
        briers.append(float(np.mean((p-y)**2)))
    return {"logloss":float(np.mean(losses)),"brier":float(np.mean(briers))}
def cash(rows,orders,ks,b,boot=True):
    # Payout is used exclusively here, after predicted orders/counts are defined.
    rebate=0. if b=="wide" else .05
    rec=[]
    for r,o,k in zip(rows,orders,ks):
        k=int(k);a=r["a"]["r"];pay=sum(a["paid"][b].get(r["tickets"][i],0) for i in o[:k])
        rec.append({"date":a["date"],"race":a["rid"],"group":a["group"],"k":k,"stake":100*k,"payout":float(pay)})
    result=base.stats(rec,rebate,boot)
    sorted_pay=sorted([x["payout"] for x in rec],reverse=True)
    result["largest_hit_share"]=sorted_pay[0]/result["payout"] if result["payout"] else None
    result["top3_hit_share"]=sum(sorted_pay[:3])/result["payout"] if result["payout"] else None
    return result,rec

def select_ranking(f0,f1,b):
    fitted={None:None};audit={}
    for kind in KINDS:
        fitted[kind],audit[kind]=fit_rank(f0,kind)
        print("RANK FIT",b,kind,audit[kind],flush=True)
    candidates=[]
    for kind in (None,*KINDS):
        for blend in ([0.] if kind is None else [.25,.5,.75,1.]):
            for method in (["rank","union"] if kind is None and b=="wide" else ["rank"]):
                qs=[ranking(r,fitted[kind],blend,b) for r in f1]
                os=[order_tickets(r,q,method,b) for r,q in zip(f1,qs)]
                met=rank_metrics(f1,os);rec={"kind":kind,"blend":blend,"method":method,"metrics":met}
                candidates.append(rec)
                print("RANK VALID",b,kind,blend,method,met["mean_normalized_first_hit_rank"],flush=True)
    chosen=min(candidates,key=lambda r:r["metrics"]["mean_normalized_first_hit_rank"])
    return chosen,candidates,fitted
def ordered(rows,m,chosen,b):
    qs=[ranking(r,m,chosen["blend"],b) for r in rows]
    return [order_tickets(r,q,chosen["method"],b) for r,q in zip(rows,qs)],qs

def main(b):
    folds,hold,manifest=base.load()
    f0,f1,f2=[materialize(f,b) for f in folds];fh=materialize(hold,b)
    if min(map(len,(f0,f1,f2,fh)))<50:raise RuntimeError("insufficient data")
    print("DATA",b,manifest,[len(f) for f in (f0,f1,f2,fh)],"ticket_rows",[sum(r["n"] for r in f) for f in (f0,f1,f2,fh)],flush=True)
    chosen,rank_search,fitted=select_ranking(f0,f1,b)
    print("RANK SELECT",b,chosen["kind"],chosen["blend"],chosen["method"],flush=True)
    o1,q1=ordered(f1,fitted[chosen["kind"]],chosen,b)
    m1=fit_rank(f0+f1,chosen["kind"])[0] if chosen["kind"] else None
    o2,q2=ordered(f2,m1,chosen,b)
    # Count learner uses only binary event: did any ticket capture the result?
    count_search=[];models={None:None}
    for kind in (None,*KINDS):
        if kind is not None:
            models[kind],info=fit_count(f1,o1,q1,kind)
            print("COUNT FIT",b,kind,info,flush=True)
        met=count_metrics(f2,o2,q2,models[kind])
        count_search.append({"kind":kind,"metrics":met})
        print("COUNT VALID",b,kind,met,flush=True)
    best=min(count_search,key=lambda x:x["metrics"]["logloss"])
    # Evaluate the entire count/coverage frontier. The confidence target is
    # an explicit research parameter, not an arbitrary fixed ticket count.
    # Do NOT use payout to choose a target or deploy a purchase policy.
    targets=[i/100 for i in range(5,100,5)]
    def counts(rows,orders,qs,model,target):
        return [int(np.searchsorted(count_pred(r,o,q,model),target,side="left")+1) for r,o,q in zip(rows,orders,qs)]
    val={}
    for t in targets:
        ks=counts(f2,o2,q2,models[best["kind"]],t)
        met,_=cash(f2,o2,ks,b);val[str(t)]=met
    frozen={"rank":chosen,"count":best,"targets":targets,"selection":"rank by normalized first hit rank; count by binary log loss; no payout model or target selection"}
    dump(OUT/f"{b}_frozen.json",frozen)
    mf=fit_rank(f0+f1+f2,chosen["kind"])[0] if chosen["kind"] else None
    oh,qh=ordered(fh,mf,chosen,b)
    mc=fit_count(f1+f2,o1+o2,q1+q2,best["kind"])[0] if best["kind"] else None
    base_order=[np.argsort(-r["marg"],kind="stable") for r in fh]
    base_val=[np.argsort(-r["marg"],kind="stable") for r in f2]
    final={}
    for t in targets:
        ks=counts(fh,oh,qh,mc,t)
        met,rows=cash(fh,oh,ks,b);bas,_=cash(fh,base_order,ks,b)
        final[str(t)]={"learned":met,"same_count_probability_baseline":bas,"groups":{g:base.stats([x for x in rows if x["group"]==g],0. if b=="wide" else .05,True) for g in sorted({x["group"] for x in rows})}}
        print("TARGET",b,t,"mean_count",met["mean_points"],"hit",met["hit_rate"],"same_count_baseline",bas["hit_rate"],"roi",met["roi_with_points"],flush=True)
    # Every feasible fixed count is evaluated for both orders on identical races.
    maxn=max(r["n"] for r in fh);fixed={"0":{"learned":cash(fh,oh,[0]*len(fh),b,False)[0],"baseline":cash(fh,base_order,[0]*len(fh),b,False)[0]}}
    for k in range(1,maxn+1):
        ks=[min(k,r["n"]) for r in fh]
        met,_=cash(fh,oh,ks,b,False);bas,_=cash(fh,base_order,ks,b,False)
        fixed[str(k)]={"learned":met,"baseline":bas}
    report={"bet":b,"base":manifest,"rank_search":rank_search,"count_search":count_search,"frozen":frozen,
            "validation_rank":rank_metrics(f2,o2),"validation_baseline_rank":rank_metrics(f2,base_val),
            "historical_holdout_rank":rank_metrics(fh,oh),"historical_holdout_baseline_rank":rank_metrics(fh,base_order),
            "historical_holdout_count":count_metrics(fh,oh,qh,mc),"historical_holdout_baseline_count":count_metrics(fh,oh,qh,None),
            "validation_target_frontier":val,"historical_holdout_target_frontier":final,"historical_holdout_fixed_frontier":fixed,
            "limits":["Same previously inspected V2 holdout; not fresh independent validation.","Base V2 model selection used rolling folds; not fully nested.","Ranking selected on first downstream fold; count models trained on that same fold, validation on later fold.","No payout learning, no price input, no production purchase decisions or single optimal confidence target.","Exclusive bet types have optimal probability ordering if true probabilities known; wide union coverage evaluated separately.","G1/G2/G3 may lack independent 2026H2 coverage.","Four classifiers compared; explicit ticket marginal reranking and wide union greedy rather than arbitrary subset enumeration."]}
    dump(OUT/f"{b}_report.json",report)
    joblib.dump({"rank_model":mf,"count_model":mc,"frozen":frozen,"base":manifest},OUT/f"{b}_model.joblib")
    print("COMPLETE",b,report["historical_holdout_rank"]["mean_first_hit_rank"],flush=True)

def combine():
    result={}
    for b in BET:
        p=Path("all_coverage")/f"coverage-{b}"/f"{b}_report.json"
        r=json.loads(p.read_text());assert r["bet"]==b
        result[b]={k:v for k,v in r.items() if k!="historical_holdout_fixed_frontier"}
    assert len({x["base"]["prepared_sha256"] for x in result.values()})==1
    dump(OUT/"summary.json",result)
    print("ALL FIVE COMPLETE",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--bet",choices=BET);p.add_argument("--combine",action="store_true");a=p.parse_args()
    if a.combine:combine()
    elif a.bet:main(a.bet)
    else:p.error("specify bet or combine")
