"""Trifecta-only conditional probability learning. All legal ordered tickets, same frozen cohort."""
from unrestricted import *
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
import hashlib
from pathlib import Path
from collections import Counter

def groups(df,mask):
    ix=np.flatnonzero(mask)
    if len(ix)==0:raise ValueError("empty split")
    rs=df.rid.to_numpy()[ix]
    start=np.r_[0,1+np.flatnonzero(rs[1:]!=rs[:-1])]
    counts=np.diff(np.r_[start,len(ix)])
    hit=(df.gross.to_numpy()[ix]>0).astype(float)
    assert np.all(np.add.reduceat(hit,start)==1)
    return ix,start,counts,hit
def probs(logits,start,counts):
    mx=np.maximum.reduceat(logits,start)
    x=np.exp(logits-np.repeat(mx,counts))
    den=np.add.reduceat(x,start)
    return x/np.repeat(den,counts),mx+np.log(den)
def fit(X,q,df,mask,alpha):
    ix,start,counts,y=groups(df,mask);x=X[ix];offset=np.log(q[ix]);n=len(start)
    def objective(w):
        z=offset+x@w
        p,lse=probs(z,start,counts)
        loss=(lse.sum()-y@z)/n+alpha*(w@w)/2
        grad=np.asarray(x.T@(p-y)).ravel()/n+alpha*w
        return loss,grad
    res=minimize(objective,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":1000,"ftol":1e-12,"gtol":1e-7})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x
def loss(X,q,df,mask,w):
    ix,start,counts,y=groups(df,mask);z=np.log(q[ix])+X[ix]@w
    p,lse=probs(z,start,counts)
    return float((lse.sum()-y@z)/len(start))
def predict(X,q,df,w):
    ix,start,counts,y=groups(df,np.ones(len(df),dtype=bool))
    p,_=probs(np.log(q)+X@w,start,counts)
    assert np.allclose(np.add.reduceat(p,start),1)
    return p
def metrics(groups,k):
    vals=[];hits=[];counts=[];pays=[];dates=[]
    for rid,z in groups:
        zz=z.iloc[:min(k,len(z))];n=len(zz);pay=float(zz.gross.sum())
        vals.append(pay/n);hits.append(pay>0);counts.append(n);pays.append(pay);dates.append(zz.date.iloc[0])
    vals=np.array(vals);n=len(vals);hits=np.array(hits);pays=np.array(pays);counts=np.array(counts)
    maxidx=int(np.argmax(vals)); streak=best=0
    for i in np.argsort(dates,kind="stable"):
        streak=0 if hits[i] else streak+1;best=max(best,streak)
    daily=pd.DataFrame({"date":dates,"ret":vals}).groupby("date").ret.agg(["sum","count"])
    # Fixed seed day-block bootstrap, descriptive only on reused evaluation.
    rng=np.random.default_rng(20261128);d=len(daily)
    ids=rng.integers(0,d,size=(1000,d)); b=daily["sum"].to_numpy()[ids].sum(1)/daily["count"].to_numpy()[ids].sum(1)
    return dict(races=n,roi=float(100*vals.mean()),hit_rate=float(hits.mean()),hits=int(hits.sum()),mean_points=float(counts.mean()),point_equal_roi=float(100*pays.sum()/counts.sum()),roi_without_largest_payout=float(100*(vals.sum()-vals[maxidx])/(n-1)),largest_contribution_pct=float(100*vals[maxidx]/vals.sum()) if vals.sum()>0 else None,max_miss_streak=int(best),day_bootstrap_ci95=(100*np.quantile(b,[.025,.975])).tolist())
def run_mode(races,pay,clean):
    df,base,detail,cov=prepare(races,pay,"trifecta",clean)
    q=df.q.to_numpy(); dates=df.date.to_numpy(); train=df.period.eq("train").to_numpy(); a=train&(dates<"2025-10-01");b=train&~a
    assert min(df.loc[a,"rid"].nunique(),df.loc[b,"rid"].nunique())>5
    masks={p:df.period.eq(p).to_numpy() for p in PERIODS}
    # Feature definitions from the current four-condition task, not formation templates.
    # The market-offset likelihood learns exactly one winner per race and makes the
    # relationship between hit probability and payout explicit.
    scores={}; models={}
    for name,fs in (("market_only",base),("four_conditions",detail)):
        # Learn scale and vocabulary only from the first training segment for tuning.
        vec0=DictVectorizer();X0=vec0.fit_transform([f for f,m in zip(fs,a) if m])
        sc0=StandardScaler(with_mean=False).fit(X0)
        X0=sc0.transform(vec0.transform(fs)).tocsr()
        results=[]
        for alpha in (0.001,0.01,0.1,1.,10.,100.):
            w=fit(X0,q,df,a,alpha);results.append((loss(X0,q,df,b,w),alpha))
        _,alpha=min(results)
        vec=DictVectorizer();Xtr=vec.fit_transform([f for f,m in zip(fs,train) if m])
        sc=StandardScaler(with_mean=False).fit(Xtr);X=sc.transform(vec.transform(fs)).tocsr()
        w=fit(X,q,df,train,alpha);p=predict(X,q,df,w)
        # For fixed race and pari-mutuel odds, p/q is proportional to p * odds.
        # No payout cap, no odds band, no predefined point limits.
        rank=rank_races(df,p/q)
        max_k=int(df.legal_count.max())
        curves={s:curve(rank[s],max_k) for s in PERIODS}
        count=int(np.argmax(curves["validation"]["roi"]))+1
        multi=int(np.argmax(curves["validation"]["roi"][1:]))+2
        scores[name]={"alpha":alpha,"inner_train_losses":results,"race_logloss":{s:loss(X,q,df,m,w) for s,m in masks.items()},"raw_market_race_logloss":{s:loss(X,q,df,m,np.zeros_like(w)) for s,m in masks.items()},
            "policies":{label:{"count":k,"periods":{s:metrics(rank[s],k) for s in PERIODS}} for label,k in (("unrestricted",count),("multi_ticket",multi))}}
        models[name]=(rank,curves,dict(feature_names=vec.get_feature_names_out().tolist(),scale=sc.scale_.tolist(),coef=w.tolist(),alpha=alpha))
    # The original return regression is a matched comparator, not a new rule.
    old_pred,old_meta=choose_model(df,detail);rank=rank_races(df,old_pred);max_k=int(df.legal_count.max())
    old_curves={s:curve(rank[s],max_k) for s in PERIODS}
    old_k=int(np.argmax(old_curves["validation"]["roi"][1:]))+2
    scores["original_regression"]={"meta":old_meta,"policies":{"multi_ticket":{"count":old_k,"periods":{s:metrics(rank[s],old_k) for s in PERIODS}}}}
    models["original_regression"]=(rank,old_curves,None)
    rows=[];decisions=[]
    for name,(rank,curves,model) in models.items():
        for s in PERIODS:
            for k in range(1,max_k+1):rows.append(dict(mode="clean" if clean else "original",model=name,period=s,count=k,**measure(curves[s],k)))
        k=scores[name]["policies"]["multi_ticket"]["count"]
        for rid,z in rank["test"]:
            zz=z.iloc[:k]
            decisions.append(dict(mode="clean" if clean else "original",model=name,rid=rid,date=zz.date.iloc[0],points=len(zz),tickets=";".join("-".join(map(str,t)) for t in zz.ticket),payout_yen=float(100*zz.gross.sum())))
        if model is not None:
            (OUT/f"trifecta_{'clean' if clean else 'original'}_{name}_model.json").write_text(json.dumps(model,allow_nan=False))
    return {"coverage":cov,"models":scores},rows,decisions
def main():
    races=collect();pay=payments(set(races))
    cohort=dict(Counter(period(r["date"]) for r in races.values()))
    assert cohort=={"train":285,"validation":177,"test":234},cohort
    report={"cohort":cohort,"modes":{},"limitations":["Same historical cohort and reused test dates, final odds, no independent prospective result.","Original condition C includes missing histories. Observed-history sensitivity is separate.","Learn probability by conditional race likelihood, rank p/q. Select count by validation ROI only, show concentration and uncertainty; no cap or minimum hit rate.","No site or other bet changes."]}
    curves=[];decisions=[]
    for clean in (False,True):
        mode="observed_history_only" if clean else "original"
        result,rows,ds=run_mode(races,pay,clean)
        report["modes"][mode]=result;curves+=rows;decisions+=ds
        print("TRIFECTA_MODE",mode,json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
    pd.DataFrame(curves).to_csv(OUT/"trifecta_relearn_all_counts.csv.gz",index=False,compression="gzip")
    pd.DataFrame(decisions).to_csv(OUT/"trifecta_relearn_decisions.csv.gz",index=False,compression="gzip")
    (OUT/"trifecta_relearn_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print("TRIFECTA_RESULT",json.dumps(report,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
