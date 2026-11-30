"""Repeated chronological model comparison on corrected histories.
No prior ABCD rules or outcome-dependent missingness; no bankroll or site changes.
"""
from clean_interactions import *
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
DEST=Path("rolling_model_search_output");DEST.mkdir(exist_ok=True)
FOLDS=[("2025-10-01","2026-01-01","discovery"),("2026-01-01","2026-04-01","validation"),("2026-04-01","2026-07-01","evaluation")]
def design(r):
    F,l,y,individual=features(r)
    ts=list(permutations(r["cars"],3));ix={a:i for i,a in enumerate(r["cars"])}
    I=np.array([[ix[a] for a in t] for t in ts])
    # Opponent-relative strengths and roles, plus nonlinear transforms; no old rules.
    keys=("history_win","history_top2","history_top3","history_n","term","line_position","line_size")
    A=np.array([[r["fs"][a][k] for k in keys] for a in r["cars"]],float)
    A[:,3]=np.log1p(A[:,3])
    B=(A-A.mean(0))/np.maximum(A.std(0),1e-5)
    cols=[]
    for j in range(3):
        v=B[I[:,j]]
        cols.extend(v.T);cols.extend((v[:,:3]**2).T)
    for j,k in combinations(range(3),2):
        a,b=B[I[:,j]],B[I[:,k]]
        cols.extend((a[:,:3]*b[:,:3]).T)
        cols.extend((a[:,:3]*b[:,5,None]).T)
    # Preserve prefixes so each candidate has a separate, interpretable feature family.
    Z=np.column_stack([F[:,:individual],np.stack(cols,axis=1),F[:,individual:]]).astype(np.float32)
    return Z,l,y,(individual,individual+len(cols),Z.shape[1])
def build_groups(races):
    groups=defaultdict(list)
    for rid,r in races.items():
        F,l,y,dims=design(r);groups[len(l)].append((rid,r["date"],F,l,y))
    return {n:dict(ids=[x[0] for x in z],dates=np.array([x[1] for x in z]),F=np.stack([x[2] for x in z]),logq=np.stack([x[3] for x in z]),y=np.array([x[4] for x in z])) for n,z in groups.items()},dims
def fit_rolling(groups,p,until,alpha):
    # Bounded batches: scale using past rows only; avoid duplicating the whole feature archive.
    pieces=[];sums=np.zeros(p);nrows=N=0
    for g in groups.values():
        ids=np.flatnonzero(g["dates"]<until)
        for j in range(0,len(ids),128):
            ix=ids[j:j+128];F=g["F"][ix,:,:p]
            sums+=np.einsum("ijk,ijk->k",F,F,dtype=np.float64,optimize=True)
            nrows+=F.shape[0]*F.shape[1];N+=len(ix);pieces.append((g,ix))
    scale=np.maximum(np.sqrt(sums/nrows),1e-6).astype(np.float32)
    def objective(w):
        v=0.;grad=np.zeros(p);raw=(w/scale).astype(np.float32)
        for g,ix in pieces:
            F=g["F"][ix,:,:p];l=g["logq"][ix];y=g["y"][ix]
            t=l+F@raw;z=logsumexp(t,axis=1);v+=float((z-t[np.arange(len(y)),y]).sum(dtype=np.float64))
            prob=np.exp(t-z[:,None]);prob[np.arange(len(y)),y]-=1
            grad+=np.einsum("ij,ijk->k",prob,F,dtype=np.float64,optimize=True)/scale
        return v/N+.5*alpha*(w@w),grad/N+alpha*w
    opt=minimize(objective,np.zeros(p),jac=True,method="L-BFGS-B",options={"maxiter":100,"ftol":1e-8})
    return dict(coef=(opt.x/scale).tolist(),alpha=alpha,converged=bool(opt.success),fit_races=N,iterations=int(opt.nit))
def model_predictions(races):
    groups,dims=build_groups(races)
    variants={"market":(0,0),"calibrated":(4,.01),"individual":(dims[0],.01),"relative":(dims[1],.01),"relative_strong_reg":(dims[1],.1),"interactions":(dims[2],.1)}
    pred={k:{} for k in variants};metrics={};fits={}
    for start,end,label in FOLDS:
        for name,(p,alpha) in variants.items():
            m=fit_rolling(groups,p,start,alpha) if p else None
            fits.setdefault(name,{})[label]=m
            vals=[];hits=[]
            for g in groups.values():
                ids=np.flatnonzero((g["dates"]>=start)&(g["dates"]<end))
                if not len(ids):continue
                z={k:g[k][ids] for k in ("F","logq","y")}
                P=probs(z,m)
                vals.extend(-np.log(np.maximum(P[np.arange(len(ids)),z["y"]],1e-30)))
                hits.extend(P.argmax(1)==z["y"])
                for i,q in zip(ids,P):pred[name][g["ids"][i]]=q
            metrics.setdefault(name,{})[label]={"races":len(vals),"logloss":float(np.mean(vals)),"top1":float(np.mean(hits))}
        print("ROLLING_PREDICTION",label,json.dumps({k:v[label] for k,v in metrics.items()}),flush=True)
    return pred,metrics,fits
def split(d):
    return "discovery" if d<"2026-01-01" else "validation" if d<"2026-04-01" else "evaluation"
def counts(n):
    # Broad common search grid, not the previous learned ranges. At least two tickets.
    return sorted(set(k for k in list(range(2,13))+[16,24,36,56,84,126,210,n] if 2<=k<=n))
def race_base(r):
    f=race_features(r)
    return [float(f[k]) for k in sorted(f)]
def prepare_kind(races,pred,pay,kind,name):
    data=[]
    for rid,r in races.items():
        if r["date"]<"2025-10-01":continue
        y=verified(r,kind,pay[rid].get(kind,set()))
        if y is None:continue
        q=market_probabilities(r,kind);ts=list(permutations(r["cars"],3))
        tickets=list(q);Q=np.array([q[t] for t in tickets]);actual=r["prices"].get(kind)
        price=np.array([actual[t] for t in tickets]) if actual else 1/np.maximum(Q,1e-12)
        gross=np.array([y.get(t,0) for t in tickets]);base=race_base(r)
        P0=aggregate(r,ts,pred[name][rid])[kind];P=np.array([P0[t] for t in tickets])
        data.append((rid,r["date"],Q,price,gross,base,P))
    return data
def make_rows(data,exponent):
    rows=[]
    for rid,date,Q,price,gross,base,P in data:
        score=P*price**exponent
        rank=np.lexsort((np.arange(len(P)),-Q,-score));p=P[rank];qq=Q[rank];ss=score[rank];pp=price[rank];gg=gross[rank]
        cumsum=np.cumsum(gg);cp=np.cumsum(p);cq=np.cumsum(qq);cs=np.cumsum(ss);ce=np.cumsum(p*pp);cl=np.cumsum(np.log(pp))
        for k in counts(len(rank)):
            j=k-1
            f=np.asarray(base+[k,k/len(rank),float(cp[j]),float(cq[j]),float(cp[j]-cq[j]),float(cs[j]/k),float(ss[0]),float(ss[j]),float(ce[j]/k),float(p[0]),float(p[j]),float(qq[j]),float(cl[j]/k)],dtype=np.float32)
            rows.append((rid,date,split(date),k,int(cumsum[j]),f))
    return pd.DataFrame(rows,columns=["rid","date","stage","points","payout","features"])
def choose(d,score,cut):
    v=d.assign(score=score).sort_values(["rid","score","points"],ascending=[True,False,True],kind="mergesort").drop_duplicates("rid")
    return v[v.score>=cut] if cut is not None else v.iloc[:0]
def threshold(d,score):
    v=choose(d,score,-np.inf).sort_values("score",ascending=False,kind="mergesort")
    c=np.cumsum((v.payout-v.points*100).to_numpy());s=v.score.to_numpy();ends=np.flatnonzero(np.r_[s[1:]!=s[:-1],True])
    if not len(ends) or max(c[ends])<=0:return None,0
    i=ends[np.argmax(c[ends])];return float(s[i]),int(c[i])
def stats(d):
    a=payout_metrics(d.to_dict("records"))
    if len(d):
        a["hit_rate"]=float((d.payout>0).mean());a["mean_points"]=float(d.points.mean())
        a["months"]={m:payout_metrics(z.to_dict("records")) for m,z in d.groupby(d.date.str[:7])}
        daily=d.groupby("date").agg(payout=("payout","sum"),points=("points","sum"));rng=np.random.default_rng(42);i=rng.integers(0,len(daily),(1000,len(daily)))
        a["day_bootstrap_roi95"]=np.quantile(daily.payout.to_numpy()[i].sum(1)/daily.points.to_numpy()[i].sum(1),[.025,.975]).tolist()
    return a
def run_kind(races,pred,pay,kind):
    candidates=[];best_rows=None;best_profit=-float("inf");best_name=""
    for name in pred:
      data=prepare_kind(races,pred,pay,kind,name)
      for exponent in (0.,.5,1.):
        d=make_rows(data,exponent)
        tr=d[d.stage=="discovery"];va=d[d.stage=="validation"];te=d[d.stage=="evaluation"]
        X=lambda z:np.asarray(z.features.tolist(),dtype=np.float32)
        x=X(tr);vx=X(va);tx=X(te);y=tr.payout.to_numpy()/(100*tr.points.to_numpy())-1
        w=1/tr.groupby("rid").rid.transform("size").to_numpy()
        # Training on out-of-time ranking predictions, not in-sample predictions.
        for label,m in (("ridge",make_pipeline(StandardScaler(),Ridge(alpha=100.))),("boost",HistGradientBoostingRegressor(max_leaf_nodes=7,max_iter=80,l2_regularization=20,min_samples_leaf=100,random_state=42))):
            if label=="ridge":m.fit(x,y,ridge__sample_weight=w)
            else:m.fit(x,y,sample_weight=w)
            vscore=m.predict(vx);cut,profit=threshold(va,vscore)
            key=f"{name}|{exponent}|{label}"
            vd=choose(va,vscore,cut);td=choose(te,m.predict(tx),cut)
            item={"name":key,"validation_profit":profit,"cut":cut,"validation":stats(vd),"evaluation":stats(td)}
            candidates.append(item)
            if (item["validation_profit"],key)>(best_profit,best_name):
                best_profit=item["validation_profit"];best_name=key;best_rows=td.drop(columns="features").copy()
        # Also measure unselected fixed-count prediction for fair controlled comparisons.
        for k in (2,3,4,5,8,12):
            if k not in set(te.points):continue
            key=f"{name}|{exponent}|fixed{k}"
            vd=va[va.points==k];td=te[te.points==k]
            item={"name":key,"validation_profit":int((vd.payout-vd.points*100).sum()),"cut":None,"validation":stats(vd),"evaluation":stats(td)}
            candidates.append(item)
            if (item["validation_profit"],key)>(best_profit,best_name):
                best_profit=item["validation_profit"];best_name=key;best_rows=td.drop(columns="features").copy()
    # Cash-only fixed unit research: choose once on validation, with no-purchase comparator.
    best=max(candidates,key=lambda a:(a["validation_profit"],a["name"]))
    if best["validation_profit"]<=0:
        best={"name":"no_selection","validation_profit":0,"validation":stats(pd.DataFrame()),"evaluation":stats(pd.DataFrame())}
    else:best_rows.to_csv(DEST/(kind+"_selected.csv.gz"),index=False,compression="gzip")
    return {"candidate_count":len(candidates),"chosen":best,"all_candidates":candidates}
def main():
    races=collect_clean();pay=payments(set(races));coverage=Counter(r["date"][:7] for r in races.values())
    print("ROLLING_COVERAGE",json.dumps(dict(coverage)),flush=True)
    pred,met,fits=model_predictions(races)
    report={"coverage":dict(coverage),"audit":dict(AUD),"probability":met,"fits":fits,"bets":{},"limitations":["Corrected histories exclude all current-day results; complete observed input cohort. Same-line identity absent, only roles/positions available.","Three rolling training/evaluation folds. Q4 2025 out-of-time outputs train selector, Q1 2026 chooses policy and threshold, Q2 2026 evaluated unchanged. Q2 already reused historically, not untouched prospective evidence.","Actual archived final odds for trio/trifecta; marginal proxy for other three. Actual payout labels independently verified. No pre-close odds, no real purchases.","Six prediction families, predeclared feature interactions, three ranking exponents, point grid and two regressors plus fixed-count comparisons are researcher-defined search space; many candidates can overfit validation. All candidates retained. No prior four-condition membership, no bankroll, no site change."]}
    for kind in BET:
        item=run_kind(races,pred,pay,kind);report["bets"][kind]=item
        print("ROLLING_KIND",kind,json.dumps({"candidate_count":item["candidate_count"],"chosen":item["chosen"],"top_validation":sorted(item["all_candidates"],key=lambda a:-a["validation_profit"])[:5]},allow_nan=False),flush=True)
        save(DEST/"report.json",report)
    print("ROLLING_DONE",flush=True)
if __name__=="__main__":main()
