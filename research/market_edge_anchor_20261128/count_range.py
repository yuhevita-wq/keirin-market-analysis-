"""Learn adaptive ticket counts and range bounds for all five bets, without changing the original ranking engine."""
from unrestricted import *
from sklearn.linear_model import Ridge
from release_predict import score as portable_score
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
import hashlib
FROZEN=Path("frozen/models.json")
ALPHAS=(.01,.1,1.,10.,100.)
# Train count learner on rankings generated from strictly earlier dates, not the in-sample frozen rankings.
# The original ticket model is frozen for validation/test and never modified in the release.
def earlier_ticket_model(df,fs,mask,alpha):
    vec=DictVectorizer()
    X0=vec.fit_transform([x for x,m in zip(fs,mask) if m])
    X=vec.transform(fs)
    w=1/df.legal_count.to_numpy()
    m=make_pipeline(StandardScaler(with_mean=False),PoissonRegressor(alpha=alpha,max_iter=400,tol=1e-7))
    m.fit(X0,df.gross.to_numpy()[mask],poissonregressor__sample_weight=w[mask])
    return np.clip(m.predict(X),1e-10,1e12)
def frozen_scores(fs,model):
    # Reconstruct the DictVectorizer/StandardScaler/Poisson regression computation exactly.
    return np.asarray([portable_score(model,f) for f in fs])

def count_data(df,pred,mask,races):
    d=df.loc[mask].copy();d["pred"]=pred[mask];meta=[];fs=[]
    for rid,z in d.groupby("rid",sort=False):
        z=z.sort_values(["pred","q","ticket"],ascending=[False,False,True],kind="mergesort")
        n=len(z);k=np.arange(1,n+1);p=z.pred.to_numpy();q=z.q.to_numpy();gross=z.gross.to_numpy();r=races[rid]
        pg=np.cumsum(p)/k;qq=np.cumsum(q);gg=np.cumsum(gross);entropy=-sum(v*math.log(v) for v in r["trio"].values())/math.log(len(r["trio"]))
        # All features are available before result; no chosen axis or arbitrary count bands.
        common={"field":len(r["cars"]),"entropy":entropy,"A_share":len(r["A"])/len(r["cars"]),"C_share":len(r["C"])/len(r["cars"]),"B_share":len(r["B"])/math.comb(len(r["cars"]),2),"D_share":len(r["D"])/math.comb(len(r["cars"]),2),"log_top":float(np.log1p(p[0])),"log_mean":float(np.log1p(p.mean())),"market_max":float(q.max())}
        for i in range(n):
            frac=(i+1)/n;lk=math.log1p(i+1);lp=float(np.log1p(pg[i]));lm=float(np.log1p(p[i]))
            f={**common,"log_count":lk,"log_count_sq":lk*lk,"fraction":frac,"fraction_sq":frac*frac,"log_prefix_mean":lp,"log_boundary_score":lm,"log_score_drop":float(np.log1p(p[0])-np.log1p(p[i])),"market_prefix_mass":float(qq[i]),"market_boundary":float(q[i]),"market_mean":float(qq[i]/(i+1))}
            for key in common:f[key+"_x_fraction"]=common[key]*frac;f[key+"_x_log_count"]=common[key]*lk
            fs.append(f);meta.append((rid,z.date.iloc[0],i+1,n,float(gg[i]/(i+1)),float(gg[i]),int(gg[i]>0)))
    return pd.DataFrame(meta,columns=["rid","date","k","n","gross","payout100","hit"]),fs
def fit_count(d,fs,mask,alpha):
    v=DictVectorizer();X=v.fit_transform([f for f,m in zip(fs,mask) if m]);s=StandardScaler(with_mean=False).fit(X)
    y=d.gross.to_numpy()[mask];w=1/d.n.to_numpy()[mask]
    model=Ridge(alpha=alpha,solver="lsqr",tol=1e-8).fit(s.transform(X),y,sample_weight=w)
    return v,s,model
def predict_count(model,fs):
    v,s,m=model;return m.predict(s.transform(v.transform(fs)))
def arrays(d,pred):
    result=[]
    for rid,z in d.assign(score=pred).groupby("rid",sort=False):
        z=z.sort_values("k")
        result.append((rid,z.date.iloc[0],z.score.to_numpy(),z.gross.to_numpy(),z.hit.to_numpy(),z.payout100.to_numpy()))
    return result
def choice(a,L,U):
    n=len(a[2]);lo=min(L,n)-1;hi=min(U,n)
    return lo+int(np.argmax(a[2][lo:hi]))
def measure_policy(arr,L,U):
    rows=[]
    for a in arr:
        i=choice(a,L,U);rows.append((a[0],a[1],i+1,float(a[3][i]),int(a[4][i]),float(a[5][i])))
    d=pd.DataFrame(rows,columns=["rid","date","points","gross","hit","payout100"])
    vals=d.gross.to_numpy();imax=int(np.argmax(vals));n=len(vals)
    daily=d.groupby("date").gross.agg(["sum","count"]);rng=np.random.default_rng(20261128)
    ii=rng.integers(0,len(daily),size=(1000,len(daily)))
    boot=daily["sum"].to_numpy()[ii].sum(1)/daily["count"].to_numpy()[ii].sum(1)
    return dict(races=n,roi=float(100*vals.mean()),hit_rate=float(d.hit.mean()),hits=int(d.hit.sum()),mean_points=float(d.points.mean()),point_equal_roi=float(100*d.payout100.sum()/d.points.sum()),point_min=int(d.points.min()),point_max=int(d.points.max()),distinct_points=int(d.points.nunique()),point_distribution={int(k):int(v) for k,v in d.points.value_counts().sort_index().items()},roi_without_largest=float(100*(vals.sum()-vals[imax])/(n-1)),largest_payout_share=float(vals[imax]/vals.sum()) if vals.sum()>0 else None,day_bootstrap_ci95=(100*np.quantile(boot,[.025,.975])).tolist()),d
def search_intervals(arr,K):
    # Exhaust every 1 <= L <= U <= maximum legal count; select on validation only.
    # For each race compute prefix of best score within each interval. A tie selects the smaller count.
    # Store actual return, count, and range of chosen count. No test used to select intervals.
    sums=np.zeros((K,K));counts=np.zeros((K,K));hits=np.zeros((K,K))
    low=np.full((K,K),K+1,dtype=int);high=np.zeros((K,K),dtype=int)
    for a in arr:
        n=len(a[2]);idx=np.minimum(np.arange(K),n-1)
        s=a[2][idx];g=a[3];h=a[4]
        for L in range(K):
            best=np.maximum.accumulate(s[L:])
            prior=np.r_[-np.inf,best[:-1]]
            ii=np.maximum.accumulate(np.where(s[L:]>prior,np.arange(L,K),L))
            sel=idx[ii]
            sums[L,L:]+=g[sel];counts[L,L:]+=sel+1;hits[L,L:]+=h[sel]
            low[L,L:]=np.minimum(low[L,L:],sel+1);high[L,L:]=np.maximum(high[L,L:],sel+1)
    roi=100*sums/len(arr);mean=counts/len(arr);hr=hits/len(arr)
    legal=np.triu(np.ones((K,K),dtype=bool));variable=legal&(high>low)
    def pick(mask):
        if not mask.any():return None
        x=np.argwhere(mask);i,j=min(x,key=lambda ij:(-roi[tuple(ij)],mean[tuple(ij)],ij[1]-ij[0],ij[0],ij[1]))
        return int(i+1),int(j+1)
    return {"best_any":pick(legal),"best_variable":pick(variable),"best_fixed":pick(np.eye(K,dtype=bool))},roi,mean,hr,low,high
def one_kind(races,pay,bundle,kind,clean):
    df,base,detail,cov=prepare(races,pay,kind,clean)
    # Use original coefficients, including for the clean subset sensitivity (no clean-model substitution).
    # For count learner OOF, use only earlier training dates, preserving original feature semantics.
    # clean=True is not used for retraining: observed history sensitivity is evaluated separately below.
    train=df.period.eq("train").to_numpy();dates=df.date.to_numpy()
    fixed=bundle["models"][kind];frozen=frozen_scores(detail,fixed)
    pieces=[];features=[]
    # Monthly expanding time splits; first two months warm up, no future outcomes.
    months=sorted(set(x[:7] for x in dates[train]))
    for month in months[2:]:
        a=train&(dates<month+"-01");b=train&np.array([x.startswith(month) for x in dates])
        if not b.any():continue
        pred=earlier_ticket_model(df,detail,a,float(fixed["fit"]["alpha"]))
        z,f=count_data(df,pred,b,races);pieces.append(z);features+=f
    oof=pd.concat(pieces,ignore_index=True);oof_dates=oof.date.to_numpy()
    # Hyperparameter chosen by inner chronological split of OOF counts, not validation or test.
    mids=sorted(set(x[:7] for x in oof_dates));split=mids[-1]+"-01"
    a=oof_dates<split;b=~a
    losses={}
    for alpha in ALPHAS:
        m=fit_count(oof,features,a,alpha)
        pred=predict_count(m,[f for f,t in zip(features,b) if t])
        losses[alpha]=float(np.average((pred-oof.gross.to_numpy()[b])**2,weights=1/oof.n.to_numpy()[b]))
    alpha=min(losses,key=losses.get);m=fit_count(oof,features,np.ones(len(oof),bool),alpha)
    arrays_by={}
    for period_name in PERIODS:
        mask=df.period.eq(period_name).to_numpy()
        z,f=count_data(df,frozen,mask,races);arrays_by[period_name]=arrays(z,predict_count(m,f))
    # Verify unchanged ranking against original successful research artifact.
    ref=pd.read_csv("reference/unrestricted_formations.csv.gz",dtype={"rid":str})
    ref=ref[(ref["mode"]=="original")&(ref["model"]=="four_conditions")&(ref["policy"]=="multi_ticket")&(ref.kind==kind)]
    saved={x.rid:{tuple(map(int,t.split("-"))) for t in x.tickets.split(";")} for x in ref.itertuples()}
    old_k=bundle["counts"][kind]
    test_rank=rank_races(df,frozen)["test"]
    assert len(test_rank)==len(saved)==171
    for rid,z in test_rank:assert set(z.ticket.iloc[:old_k])==saved[rid],(kind,rid,"frozen ranking mismatch")
    K=int(df.legal_count.max());choices,roi,mean,hr,lo,hi=search_intervals(arrays_by["validation"],K)
    choices["unrestricted_adaptive"]=(1,K)
    # Current proposed counts, for comparison only. Not used to restrict the search.
    prior={"exacta":2,"quinella":4,"wide":4,"trio":3,"trifecta":6}[kind]
    choices["current_proposal"]=(prior,prior)
    report={"coverage":cov,"oof_count_races":int(oof.rid.nunique()),"alpha":alpha,"inner_mse":losses,"legal_max":K,"intervals_tested":K*(K+1)//2,"policies":{}}
    rows=[]
    for label,bounds in choices.items():
        if bounds is None:continue
        L,U=bounds;item={"bounds":[L,U],"periods":{}}
        for s,arr in arrays_by.items():
            met,d=measure_policy(arr,L,U);item["periods"][s]=met
            if s=="test":
                clean_ids={rid for rid,r in races.items() if r["Cclean"]}
                subset=[a for a in arr if a[0] in clean_ids]
                if subset:item["observed_history_cohort_test_same_model"]=measure_policy(subset,L,U)[0]
            d["kind"]=kind;d["policy"]=label;d["period"]=s;rows.append(d)
        report["policies"][label]=item
    v,sc,reg=m
    model=dict(feature_names=v.get_feature_names_out().tolist(),scale=sc.scale_.tolist(),coef=reg.coef_.tolist(),intercept=float(reg.intercept_),alpha=alpha,rank_model_source=bundle["source_run"],range_choices={k:list(x) for k,x in choices.items() if x is not None})
    (OUT/f"count_model_{kind}.json").write_text(json.dumps(model,allow_nan=False))
    interval_rows=[]
    for L in range(K):
        for U in range(L,K):
            interval_rows.append(dict(kind=kind,L=L+1,U=U+1,validation_roi=float(roi[L,U]),validation_mean_points=float(mean[L,U]),validation_hit_rate=float(hr[L,U]),actual_min=int(lo[L,U]),actual_max=int(hi[L,U])))
    return report,rows,interval_rows
def main():
    bundle=json.loads(FROZEN.read_text())
    assert bundle["source_run"]==46144645147 and bundle["mode"]=="original"
    parity=json.loads(Path("frozen/parity.json").read_text());assert parity["status"]=="pass" and parity["ticket_set_matches"]==855
    races=collect();assert len(races)==696
    pay=payments(set(races))
    report={"frozen_source_sha256":hashlib.sha256(FROZEN.read_bytes()).hexdigest(),"models":{},"limitations":["Same historical final odds and previously reused periods; no prospective profitability claim.","Count learner trained on expanding earlier-date ticket rankings, coefficients for production ranking unchanged. Frozen training-period figures are descriptive in-sample.","Range bounds selected by validation equal-race ROI alone; exhaustive search over many intervals may overfit, test is reused historical data.","No arbitrary point range, no forced minimum hit rate, no site changes. Genuine variable-width candidate reported separately from fixed and unrestricted adaptive.","Observed-history subset test preserves original condition memberships and weights; not equivalent to retraining without missingness."]}
    rows=[];intervals=[]
    for kind in KINDS:
        rr,ds,ii=one_kind(races,pay,bundle,kind,False);report["models"][kind]=rr;rows+=ds;intervals+=ii
        print("COUNT_KIND",kind,json.dumps(rr,ensure_ascii=False,allow_nan=False),flush=True)
    pd.concat(rows,ignore_index=True).to_csv(OUT/"adaptive_count_decisions.csv.gz",index=False,compression="gzip")
    pd.DataFrame(intervals).to_csv(OUT/"all_count_intervals.csv.gz",index=False,compression="gzip")
    (OUT/"adaptive_count_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print("COUNT_RANGE_RESULT",json.dumps(report,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
