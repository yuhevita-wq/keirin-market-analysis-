"""Direct policy learning: maximize final cash from 10,000 yen, no risk penalty.
Use frozen current Haruq ticket model and count model; no target race outcome in policy input.
Historical fixed-payout counterfactual, not a real betting execution.
"""
from bankroll_learn import *
from itertools import combinations
from scipy.special import expit
DEST=Path("terminal_wealth_output");DEST.mkdir(exist_ok=True)
SEED=20261129
def get_records(races,pay,bundle,cmodels):
    by={s:{} for s in PERIODS}
    for k in BET:
        df,_,detail,cov=prepare(races,pay,k,False)
        assert [cov[s+"_valid"] for s in PERIODS]==[202,131,171]
        pred=frozen_scores(detail,bundle["models"][k])
        for s in PERIODS:
            by[s][k]=count_features_selected(df,pred,df.period.eq(s).to_numpy(),races,cmodels[k],k)
        print("WEALTH_DATA",k,flush=True)
    out={}
    for s,bykind in by.items():
        ids=set.intersection(*(set(v) for v in bykind.values()));assert all(set(v)==ids for v in bykind.values())
        rows=[]
        for rid in ids:
            a=[bykind[k][rid] for k in BET]
            f={k+"_"+x:y for k,v in zip(BET,a) for x,y in v["desc"].items()}
            rows.append(dict(rid=rid,date=a[0]["date"],features=f,points=[v["points"] for v in a],payout=[int(round(v["payout100"]*100)) for v in a]))
        out[s]=sorted(rows,key=lambda x:(x["date"],x["rid"]))
    return out
def data(rows,sc,keys):
    return sc.transform(matrix(rows,keys)),np.array([r["points"] for r in rows])*100,np.array([r["payout"] for r in rows])
# Six outputs: first five positive logits give nonnegative stake shares; sixth gives fraction of cash.
# Separate seventh output determines base stake in 100-yen units. Max of fractional and base stake
# makes flat betting and compounding both possible; base never overrides cash/selected fraction.
# Balance inputs are log(balance/10000) and a constant.
def batch_end(P,X,C,Y):
    N=len(P);b=np.full(N,10000.,dtype=float)
    base=np.einsum("rf,pof->rpo",X,P[:,:,:X.shape[1]],optimize=True)+P[:, :, -1][None,:,:]
    for j in range(len(X)):
        v=base[j]+np.log(np.maximum(b,1)/10000)[:,None]*P[:,:,-2]
        w=np.maximum(v[:,:5],0);w=np.where(C[j]<=b[:,None],w,0)
        den=w.sum(1);w/=np.maximum(den[:,None],1e-300)
        frac=np.clip(v[:,5],0,1)
        units=np.maximum(np.floor(v[:,6]),0)
        budget=np.minimum(b,np.maximum(b*frac,100*units))
        # At most one whole ticket set per 100-yen stake unit; no borrowing.
        a=np.floor(budget[:,None]*w/C[j]+1e-12)
        b+=a@(Y[j]-C[j])
        b=np.maximum(b,0)
    return b
def seed_policies(d):
    p=[]
    # Exhaust all 31 nonempty bet-type subsets for constant fraction and flat amount baselines.
    for mask in range(1,32):
        w=[int(bool(mask&(1<<i))) for i in range(5)]
        for frac in (0,.01,.02,.03,.05,.075,.1,.15,.2,.3,.4,.5,.6,.7,.8,.9,1.):
            for units in (0,5,10,20) if frac==0 else (0,):
                t=np.zeros((7,d+2));t[:5,-1]=w;t[5,-1]=frac;t[6,-1]=units;p.append(t)
    p.append(np.zeros((7,d+2)))
    return np.asarray(p)
def action_exact(p,x,b,c):
    v=p[:,:len(x)]@x+p[:,-2]*math.log(max(b,1)/10000)+p[:,-1]
    w=np.maximum(v[:5],0);w=np.where(c<=b,w,0)
    if not w.sum()>0:return [0]*5
    w=w/w.sum()
    # Exact integer arithmetic for the monetary ledger, float policy ratios represented exactly.
    frac=float(np.clip(v[5],0,1));fn,fd=frac.as_integer_ratio()
    budget=min(b,max(b*fn//fd,100*max(0,int(math.floor(v[6])))))
    a=[]
    for q,cost in zip(w,c):
        n,d=float(q).as_integer_ratio();a.append(budget*n//(d*int(cost)))
    # Repair possible floating sum excess (usually only relevant to fantastically large nominal balances).
    excess=sum(int(z)*int(t) for z,t in zip(a,c))-b
    if excess>0:
        for i in np.argsort(w):
            if excess<=0:break
            cut=min(a[i],(excess+int(c[i])-1)//int(c[i]));a[i]-=cut;excess-=cut*int(c[i])
    assert sum(z*int(t) for z,t in zip(a,c))<=b
    return a
def replay(P,rows,X,C,Y,initial=10000):
    b=int(initial);peak=b;low=b;dd=0.;stake_sum=0;pay_sum=0;ds=[]
    for r,x,c,y in zip(rows,X,C,Y):
        before=b;a=action_exact(P,x,b,c)
        stake=sum(z*int(t) for z,t in zip(a,c));pay=sum(z*int(t) for z,t in zip(a,y))
        b+=pay-stake;assert b>=0;peak=max(peak,b);low=min(low,b)
        dd=max(dd,1-b/peak) if peak else dd
        stake_sum+=stake;pay_sum+=pay
        ds.append(dict(date=r["date"],rid=r["rid"],balance_before=before,balance_after=b,stake=stake,payout=pay,profit=pay-stake,**{k+"_yen_per_ticket":z*100 for k,z in zip(BET,a)},**{k+"_points":int(t)//100 for k,t in zip(BET,c)}))
    met=dict(start=initial,end=b,profit=b-initial,minimum_balance=low,peak_balance=peak,max_drawdown_pct=100*dd,bet_races=sum(d["stake"]>0 for d in ds),profitable_races=sum(d["profit"]>0 for d in ds),zero_balance_races=sum(d["balance_after"]==0 for d in ds),total_stake=stake_sum,total_payout=pay_sum,bet_type_races={k:sum(d[k+"_yen_per_ticket"]>0 for d in ds) for k in BET},first_action=next((d for d in ds if d["stake"]>0),None),last_action=next((d for d in reversed(ds) if d["stake"]>0),None))
    return met,ds
def main():
    frozen=load_json("frozen/models.json");assert load_json("frozen/parity.json")["status"]=="pass"
    cm={k:load_json("adaptive/count_model_"+k+".json") for k in BET}
    races=collect();assert len(races)==696;pay=payments(set(races));rows=get_records(races,pay,frozen,cm)
    keys=sorted(rows["train"][0]["features"]);sc=StandardScaler().fit(matrix(rows["train"],keys));D={s:data(rows[s],sc,keys) for s in PERIODS}
    X,C,Y=D["train"];rng=np.random.default_rng(SEED);base=seed_policies(len(keys))
    b=batch_end(base,X,C,Y);order=np.argsort(-b,kind="stable")
    # Evolutionary policy optimization: terminal wealth is the sole fitness.
    # Keep best learned policies, perturb their coefficients; no drawdown penalty or validation selection.
    elite=base[order[:32]].copy();tested=len(base);history=[]
    candidates=[base[i].copy() for i in order[:12]]
    for gen in range(100):
        parents=elite[rng.integers(0,len(elite),size=192)].copy()
        sigma=10**rng.uniform(-3,-.15,size=(len(parents),1,1))
        noise=rng.normal(size=parents.shape)*sigma
        # Standardize effect of feature dimension; stake fraction and logits are learned, not predefined.
        noise[:,:,:len(keys)]/=math.sqrt(len(keys))
        pop=np.concatenate([elite,parents+noise]);scores=batch_end(pop,X,C,Y);ix=np.argsort(-scores,kind="stable")
        elite=pop[ix[:32]].copy();tested+=len(parents)
        candidates.append(elite[0].copy())
        history.append(dict(generation=gen+1,train_ending_float=float(scores[ix[0]])))
        if (gen+1)%20==0:print("WEALTH_GENERATION",gen+1,float(scores[ix[0]]),flush=True)
    candidates+=list(elite)
    exact=[replay(p,rows["train"],*D["train"])[0]["end"] for p in candidates]
    # Exact yen ledger determines winner among finalist candidates, never validation or test.
    P=candidates[max(range(len(candidates)),key=lambda i:exact[i])]
    report={"initial_yen":10000,"bounds":BOUNDS,"tested_policies":tested,"objective":"maximize training terminal cash only","training_races":len(rows["train"]),"periods":{},"history":history,"limitations":["Training uses frozen Haruq models already fitted to 2025 H2 outcomes, so training replay is in-sample; final wealth can overfit heavily.","Validation and test are untouched by policy parameter selection but are previously reused Haruq research periods.","Same-day order is race ID proxy, not verified actual post time; settlement is assumed immediate.","Historical payouts held fixed even for large simulated stakes; real pari-mutuel payouts change and large nominal results are not realizable forecasts.","Search is finite evolutionary optimization, not proven global optimum; batched search uses float balances, finalist ranking and ledger use exact integer yen arithmetic.","Equal stake within each chosen existing bet-type portfolio; no actual wagers, no changes to site."]}
    continuous=10000
    for s in PERIODS:
        met,ds=replay(P,rows[s],*D[s]);report["periods"][s]=met
        pd.DataFrame(ds).to_csv(DEST/(s+"_path.csv"),index=False)
        cm2,ds2=replay(P,rows[s],*D[s],initial=continuous);continuous=cm2["end"]
        report.setdefault("continuous_periods",{})[s]=cm2
        pd.DataFrame(ds2).to_csv(DEST/(s+"_continuous.csv"),index=False)
    # Same training-selected fixed-policy baseline, not selected on test.
    q=base[order[0]]
    report["best_constant_baseline"]={s:replay(q,rows[s],*D[s])[0] for s in PERIODS}
    dump(DEST/"model.json",dict(keys=keys,scaler_mean=sc.mean_.tolist(),scaler_scale=sc.scale_.tolist(),coef=P.tolist(),bounds=BOUNDS))
    dump(DEST/"report.json",report)
    print("WEALTH_RESULT",json.dumps(report,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
