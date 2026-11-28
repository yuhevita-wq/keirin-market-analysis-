"""Learn conditional joint returns and bankroll-dependent ticket-type allocation.
No new race filter, no changed ticket ranking, no forced purchase of every type.
Historical research only; the only money unit is 100 yen per existing ticket.
"""
from count_range import *
from release_adaptive import linear
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
import hashlib
DEST=Path("bankroll_learning_output");DEST.mkdir(exist_ok=True)
BOUNDS={"exacta":[4,6],"quinella":[2,4],"wide":[3,5],"trio":[5,8],"trifecta":[5,10]}
BET=list(BOUNDS)
INITIAL=10000
def load_json(p):return json.loads(Path(p).read_text())
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
def count_features_selected(df,pred,mask,races,model,kind):
    z,fs=count_data(df,pred,mask,races)
    if isinstance(model,dict):scores=np.array([linear(model,f) for f in fs])
    else:scores=predict_count(model,fs)
    z["score"]=scores;L,U=BOUNDS[kind];out={}
    for rid,g in z.groupby("rid",sort=False):
        n=int(g.n.iloc[0]);lo,hi=min(L,n),min(U,n)
        gg=g[(g.k>=lo)&(g.k<=hi)]
        i=int(gg.score.idxmax());x=z.loc[i];f=fs[i]
        # All x features are pre-result; gross/payout are labels only.
        desc={k:float(f[k]) for k in ("field","entropy","A_share","B_share","C_share","D_share","log_top","log_mean","market_max","log_count","log_prefix_mean","log_boundary_score","log_score_drop","market_prefix_mass","market_boundary","market_mean")}
        desc["count_model_score"]=float(x.score)
        out[rid]=dict(date=x.date,points=int(x.k),gross=float(x.gross),payout100=float(x.payout100),desc=desc)
    return out
def oof_counts(df,detail,train,dates,races,kind):
    months=sorted(set(x[:7] for x in dates[train]));past=[];pastfs=[];out={}
    # First two months warm up rank model; first OOF month warms up count model.
    # No target race result enters either stage of its own OOF prediction.
    for month in months[2:]:
        a=train&(dates<month+"-01");b=train&np.array([d.startswith(month) for d in dates])
        if not b.any():continue
        # Choose original model family regularization strictly within available earlier months.
        prev=sorted(set(d[:7] for d in dates[a]));cut=prev[-1]+"-01";a0=a&(dates<cut);a1=a&~a0
        losses={}
        for alpha in (.01,.1,1.,10.):
            pp=earlier_ticket_model(df,detail,a0,alpha)
            losses[alpha]=float(mean_poisson_deviance(df.gross.to_numpy()[a1],pp[a1],sample_weight=1/df.legal_count.to_numpy()[a1]))
        alpha=min(losses,key=losses.get)
        pred=earlier_ticket_model(df,detail,a,alpha)
        z,fs=count_data(df,pred,b,races)
        if past:
            d=pd.concat(past,ignore_index=True);dd=d.date.to_numpy();mm=sorted(set(x[:7] for x in dd))
            if len(mm)>1:
                cut=mm[-1]+"-01";m0=dd<cut;m1=~m0
                losses={}
                for alpha in ALPHAS:
                    m=fit_count(d,pastfs,m0,alpha);pp=predict_count(m,[f for f,v in zip(pastfs,m1) if v])
                    losses[alpha]=float(np.average((pp-d.gross.to_numpy()[m1])**2,weights=1/d.n.to_numpy()[m1]))
                ca=min(losses,key=losses.get)
            else:ca=1.0
            cm=fit_count(d,pastfs,np.ones(len(d),bool),ca)
            out.update(count_features_selected(df,pred,b,races,cm,kind))
        past.append(z);pastfs+=fs
    return out
def records(races,pay,bundle,cmodels):
    output={s:{} for s in ("train","validation","test")}
    for kind in BET:
        df,base,detail,cov=prepare(races,pay,kind,False)
        assert [cov[s+"_valid"] for s in PERIODS]==[202,131,171]
        dates=df.date.to_numpy();train=df.period.eq("train").to_numpy()
        pp=frozen_scores(detail,bundle["models"][kind])
        output["train"][kind]=oof_counts(df,detail,train,dates,races,kind)
        for s in ("validation","test"):
            output[s][kind]=count_features_selected(df,pp,df.period.eq(s).to_numpy(),races,cmodels[kind],kind)
        print("BANKROLL_DATA",kind,{s:len(output[s][kind]) for s in output},flush=True)
    out={}
    for s,bykind in output.items():
        ids=set.intersection(*(set(v) for v in bykind.values()));assert all(set(v)==ids for v in bykind.values())
        rows=[]
        for rid in ids:
            a=[bykind[k][rid] for k in BET]
            f={k+"_"+x:y for k,v in zip(BET,a) for x,y in v["desc"].items()}
            rows.append(dict(rid=rid,date=a[0]["date"],features=f,points=[v["points"] for v in a],gross=[v["gross"] for v in a],payout100=[v["payout100"] for v in a]))
        # Date and race-id chronological proxy; within-day real post-time not available.
        out[s]=sorted(rows,key=lambda a:(a["date"],a["rid"]))
    return out
def matrix(rows,keys):return np.asarray([[r["features"][k] for k in keys] for r in rows],dtype=float)
def fit_distribution(rows):
    keys=sorted(rows[0]["features"]);X=matrix(rows,keys);Y=np.asarray([r["gross"] for r in rows]);sc=StandardScaler().fit(X)
    return dict(keys=keys,X=sc.transform(X),Y=Y,sc=sc)
def weights(model,rows,frac,shrink):
    X=model["sc"].transform(matrix(rows,model["keys"]));D=cdist(X,model["X"],"euclidean");n=len(model["Y"]);k=max(1,min(n,int(np.ceil(frac*n))))
    ids=np.argsort(D,axis=1,kind="stable")[:,:k];W=np.full((len(rows),n),shrink/n)
    np.put_along_axis(W,ids,np.take_along_axis(W,ids,axis=1)+(1-shrink)/k,axis=1)
    return W
def tune_dist(train):
    dates=sorted(set(r["date"][:7] for r in train));cut=dates[-1]+"-01";a=[r for r in train if r["date"]<cut];b=[r for r in train if r["date"]>=cut]
    assert len(a)>5 and len(b)>5
    m=fit_distribution(a)
    # Proper multivariate energy score on log gross ratios, preserving joint payouts.
    Y=np.log1p(m["Y"]);T=np.log1p(np.asarray([r["gross"] for r in b]));D=cdist(T,Y);DD=cdist(Y,Y)
    scores=[]
    for frac in (.1,.25,.5,1.):
        for shrink in (0.,.25,.5,1.):
            W=weights(m,b,frac,shrink);es=np.mean(np.sum(W*D,axis=1)-.5*np.sum((W@DD)*W,axis=1))
            scores.append((float(es),frac,shrink))
    _,frac,shrink=min(scores)
    return fit_distribution(train),frac,shrink,scores
def utility(w,gamma):
    if gamma==0:return w
    if gamma==1:return np.log(w)
    return (w**(1-gamma)-1)/(1-gamma)
def action(balance,points,Y,w,gamma):
    # x = fraction of bankroll committed to each entire bet-type portfolio.
    # Same integer 100-yen stake per combination inside a selected type.
    if balance<100:return np.zeros(len(BET),dtype=int)
    cost=np.asarray(points,dtype=int)*100
    avail=cost<=balance
    if not avail.any():return np.zeros(len(BET),dtype=int)
    R=Y-1;eps=100/balance
    def obj(x):
        z=np.maximum(1+R@x+eps,eps)
        return float(w@utility(z,gamma))
    def jac(x):
        z=np.maximum(1+R@x+eps,eps)
        return (w*z**(-gamma))@R
    if gamma==0:
        mu=w@R;order=np.argsort(-mu,kind="stable");a=np.zeros(len(BET),dtype=int);left=balance
        for i in order:
            if mu[i]>0:a[i]=left//cost[i];left-=a[i]*cost[i]
        return a
    opt=minimize(lambda x:-obj(x),np.zeros(len(BET)),jac=lambda x:-jac(x),method="SLSQP",bounds=[(0.,1. if v else 0.) for v in avail],constraints=[{"type":"ineq","fun":lambda x:1-x.sum(),"jac":lambda x:-np.ones(len(BET))}],options={"ftol":1e-11,"maxiter":200})
    x=np.clip(opt.x,0,1)
    if x.sum()>1:x=x/x.sum()
    a=np.floor(x*balance/cost+1e-10).astype(int)
    if a@cost>balance:raise RuntimeError("budget")
    def val(a):return obj(a*cost/balance)
    # Integer local search: add, remove, and exchange a single stake unit; no arbitrary candidate bet subsets.
    # Continuous concave optimum is used as the starting point, discrete optimality is not claimed.
    if val(a)<val(np.zeros(len(BET),int)):a=np.zeros(len(BET),int)
    for _ in range(60):
        cur=val(a);best=cur;chosen=a
        candidates=[]
        for i in range(len(BET)):
            b=a.copy();b[i]+=1;candidates.append(b)
            if a[i]>0:
                b=a.copy();b[i]-=1;candidates.append(b)
                for j in range(len(BET)):
                    if j!=i:
                        b=a.copy();b[i]-=1;b[j]+=1;candidates.append(b)
        for b in candidates:
            if b@cost<=balance:
                v=val(b)
                if v>best+1e-12:best=v;chosen=b
        if np.array_equal(chosen,a):break
        a=chosen
    return a
def replay(rows,Y,W,gamma,initial=INITIAL,constant=False):
    balance=initial;peak=initial;minbal=initial;dd=0.;ds=[];stake_sum=0;pay_sum=0
    for r,w in zip(rows,W):
        if constant:balance=initial
        before=balance;points=np.array(r["points"]);a=action(balance,points,Y,w,gamma)
        stake=int(a@points*100);payout=int(round(a@np.asarray(r["payout100"])*100))
        assert 0<=stake<=balance and payout>=0
        balance+=payout-stake;stake_sum+=stake;pay_sum+=payout
        peak=max(peak,balance);minbal=min(minbal,balance);dd=max(dd,1-balance/peak)
        ds.append(dict(rid=r["rid"],date=r["date"],balance_before=before,balance_after=balance,stake=stake,payout=payout,profit=payout-stake,**{k+"_yen_per_ticket":int(v)*100 for k,v in zip(BET,a)},**{k+"_points":int(v) for k,v in zip(BET,points)}))
    d=pd.DataFrame(ds);n=len(d);p=d.stake>0
    result=dict(races=n,bet_races=int(p.sum()),profitable_races=int((d.profit>0).sum()),skipped_races=int((~p).sum()),end_balance=int(balance) if not constant else None,minimum_balance=int(minbal),max_drawdown_pct=float(100*dd),total_stake=stake_sum,total_payout=pay_sum,roi=float(100*pay_sum/stake_sum) if stake_sum else None,mean_stake=float(d.stake.mean()),median_stake=float(d.stake.median()),max_stake=int(d.stake.max()),bet_type_races={k:int((d[k+"_yen_per_ticket"]>0).sum()) for k in BET},bet_type_stake={k:int((d[k+"_yen_per_ticket"]*d[k+"_points"]).sum()) for k in BET},no_funds_races=int((d.balance_before<100).sum()))
    if constant:result.update(max_drawdown_pct=None,minimum_balance=None,no_funds_races=None)
    return result,d
def main():
    bundle=load_json("frozen/models.json");parity=load_json("frozen/parity.json")
    assert bundle["source_run"]==46144645147 and parity["status"]=="pass"
    cmodels={k:load_json("adaptive/count_model_"+k+".json") for k in BET}
    for m in cmodels.values():assert m["rank_model_source"]==46144645147
    races=collect();assert len(races)==696;pay=payments(set(races))
    rows=records(races,pay,bundle,cmodels)
    model,frac,shrink,scores=tune_dist(rows["train"])
    gammas=(0.,.5,1.,2.,4.,8.)
    W={s:weights(model,rows[s],frac,shrink) for s in ("validation","test")}
    result={"initial_yen":INITIAL,"bounds":BOUNDS,"train_oof_races":len(rows["train"]),"distribution":{"neighbor_fraction":frac,"global_shrinkage":shrink,"energy_scores":scores},"validation_candidates":{},"test":{},"limitations":["No independent prospective test, archived final odds only. Original ticket model and count model remain frozen on validation/test. OOF upstream models differ from deployed frozen models; OOF training has fewer races.","Within-day order uses race ID because post time is not verified. No deposits or borrowing. Equal 100-yen multiples per ticket within a selected type; type allocation may be zero, no predetermined bet type or bankroll percentage.","Conditional joint payout distribution is k-nearest-neighbor ML; utility curvature selected only on validation ending bankroll, not on test. Discrete local search is approximate, not guaranteed global optimum.","No operational site change or real betting. Validation selection may overfit and prior research reused test dates. Missing history and final-odds differences remain."]}
    for gamma in gammas:
        v,d=replay(rows["validation"],model["Y"],W["validation"],gamma);result["validation_candidates"][str(gamma)]=v
        print("BANKROLL_VALIDATION",gamma,json.dumps(v,ensure_ascii=False),flush=True)
    # Select by validation end balance; break exact ties by lower realized drawdown then smaller stake.
    best=max(gammas,key=lambda g:(result["validation_candidates"][str(g)]["end_balance"],-result["validation_candidates"][str(g)]["max_drawdown_pct"],-result["validation_candidates"][str(g)]["total_stake"]))
    # Cash-only comparator; no forced betting if learned policies fail validation.
    if result["validation_candidates"][str(best)]["end_balance"]<INITIAL:best=None
    result["selected_gamma"]=best
    if best is not None:
        for s in ("validation","test"):
            m,d=replay(rows[s],model["Y"],W[s],best);result[s+"_selected"]=m;d.to_csv(DEST/(s+"_bankroll_path.csv"),index=False)
            m,d=replay(rows[s],model["Y"],W[s],best,constant=True);result[s+"_at_10000"]=m;d.to_csv(DEST/(s+"_actions_at_10000.csv"),index=False)
    else:result["cash_only_selected"]=True
    dump(DEST/"report.json",result)
    dump(DEST/"model.json",dict(keys=model["keys"],scaler_mean=model["sc"].mean_.tolist(),scaler_scale=model["sc"].scale_.tolist(),training_X=model["X"].tolist(),training_joint_gross=model["Y"].tolist(),neighbor_fraction=frac,global_shrinkage=shrink,selected_gamma=best,bounds=BOUNDS))
    print("BANKROLL_RESULT",json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
