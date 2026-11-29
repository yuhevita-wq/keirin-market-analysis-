"""Research: terminal-wealth objective, frozen Haruq ticket candidates, type vs ticket allocation.
Allocation fitting on 2026 Q1 (outside original rank fit), test on Q2; Q2 previously reused.
10k exposure ceiling is an additional diagnostic only, not a prescribed operating constraint.
"""
from terminal_wealth import *
from itertools import permutations
DEST=Path("wealth_depth_output");DEST.mkdir(exist_ok=True)
MAXP=np.array([BOUNDS[k][1] for k in BET]);M=int(MAXP.sum());T=np.repeat(np.arange(5),MAXP)
SEED=20261129
def wins(t,k,p):
    if k=="exacta":return t==p[:2]
    if k=="quinella":return t==tuple(sorted(p[:2]))
    if k=="wide":return set(t)<=set(p)
    if k=="trio":return t==tuple(sorted(p))
    return t==p
def make_data(races,pay,frozen,cm):
    by={}
    for kind in BET:
        df,_,detail,cov=prepare(races,pay,kind,False)
        assert [cov[s+"_valid"] for s in PERIODS]==[202,131,171]
        pred=frozen_scores(detail,frozen["models"][kind])
        z,fs=count_data(df,pred,np.ones(len(df),bool),races)
        z["score"]=[linear(cm[kind],f) for f in fs]
        chosen={}
        for rid,g in z.groupby("rid",sort=False):
            L,U=BOUNDS[kind];n=int(g.n.iloc[0]);g=g[g.k.between(min(L,n),min(U,n))]
            i=int(g.score.idxmax());v=z.loc[i]
            desc={k:float(fs[i][k]) for k in ("field","entropy","A_share","B_share","C_share","D_share","log_top","log_mean","market_max","log_count","log_prefix_mean","log_boundary_score","log_score_drop","market_prefix_mass","market_boundary","market_mean")}
            desc["count_model_score"]=float(v.score)
            chosen[rid]=(int(v.k),desc,float(v.payout100))
        by[kind]={}
        for s,groups in rank_races(df,pred).items():
            for rid,g in groups:
                k,desc,total=chosen[rid];a=g.iloc[:k];assert abs(float(a.gross.sum())-total)<1e-8
                by[kind][rid]=dict(date=a.date.iloc[0],desc=desc,tickets=[tuple(t) for t in a.ticket],q=a.q.tolist(),pred=a.prediction.tolist(),pay=[int(round(v*100)) for v in a.gross])
        print("DEPTH_DATA",kind,len(by[kind]),flush=True)
    ids=set.intersection(*(set(x) for x in by.values()));assert len(ids)==504
    rows={s:[] for s in PERIODS}
    for rid in sorted(ids,key=lambda rid:(races[rid]["date"],rid)):
        a=[by[k][rid] for k in BET];date=a[0]["date"];r=races[rid]
        f={k+"_"+x:y for k,v in zip(BET,a) for x,y in v["desc"].items()}
        allp=list(permutations(r["cars"],3));q=np.array([r["three"][p] for p in allp])
        tk=[];m=[];Y=np.zeros(M,dtype=np.int64);F=np.zeros((M,10));valid=np.zeros(M,bool)
        off=0
        for k,v,n in zip(BET,a,MAXP):
            for j,t in enumerate(v["tickets"]):
                i=off+j;tk.append((i,k,t));valid[i]=True;Y[i]=v["pay"][j]
                m.append(np.asarray([wins(t,k,p) for p in allp],bool))
                F[i,:5]=[math.log1p(v["pred"][j]),math.log(max(v["q"][j],1e-12)),j/max(1,len(v["tickets"])-1),math.log1p(v["pred"][j])-math.log1p(v["pred"][0]),math.log(max(v["q"][j],1e-12))-math.log(max(v["q"][0],1e-12))]
            off+=n
        masks=np.asarray(m);weighted=masks*q[None,:];joint=weighted@masks.T;mass=weighted.sum(1)
        for z,(i,k,t) in enumerate(tk):
            for h,kind in enumerate(BET):
                ix=[j for j,(_,kk,_) in enumerate(tk) if kk==kind]
                # Probability any chosen ticket of each type also hits, given this ticket hits, using only pre-result market.
                u=masks[ix].any(0);F[i,5+h]=float(weighted[z]@u/max(mass[z],1e-12))
        rows[period(date)].append(dict(rid=rid,date=date,features=f,points=[len(v["tickets"]) for v in a],payout=[sum(v["pay"]) for v in a],F=F,valid=valid,Y=Y,tickets={i:{"kind":k,"ticket":list(t)} for i,k,t in tk}))
    return rows
def dataset(rows,sc,keys,tsc):
    X=sc.transform(matrix(rows,keys));F=np.array([r["F"] for r in rows]);V=np.array([r["valid"] for r in rows]);F=tsc.transform(F.reshape(-1,F.shape[-1])).reshape(F.shape);F=np.where(V[:,:,None],F,0)
    return X,F,V,np.array([r["Y"] for r in rows]),np.array([r["points"] for r in rows])
def batch(P,Q,D,cap=None):
    X,F,V,Y,C=D;n=len(P);b=np.full(n,10000.)
    base=np.einsum("rf,pof->rpo",X,P[:,:,:X.shape[1]],optimize=True)+P[:,:,-1][None,:,:]
    # ticket weight is rectified linear; Q=0 is uniform within selected type.
    ticket=np.einsum("rmf,pmf->rpm",F,Q[:,T,:],optimize=True)
    for j in range(len(X)):
        usable=b if cap is None else np.minimum(b,cap)
        v=base[j]+np.log(np.maximum(usable,1)/10000)[:,None]*P[:,:,-2]
        w=np.maximum(v[:,:5],0);w/=np.maximum(w.sum(1)[:,None],1e-300)
        frac=np.clip(v[:,5],0,1);units=np.maximum(np.floor(v[:,6]),0)
        budget=np.minimum(usable,np.maximum(usable*frac,100*units))
        # Normalize weights within type; a zero weight means the candidate is not purchased.
        t=np.maximum(1+ticket[j],0)*V[j]
        for k in range(5):
            z=T==k;t[:,z]/=np.maximum(t[:,z].sum(1)[:,None],1e-300)
        a=np.floor(budget[:,None]*w[:,T]*t/100+1e-12)
        b+=a@(Y[j]-100);b=np.maximum(b,0)
    return b
def ledger(P,Q,rows,D,cap=None,previous=False):
    X,F,V,Y,C=D;b=10000;peak=b;low=b;dd=0;ds=[];type_stake=[0]*5
    for j,r in enumerate(rows):
        before=b;usable=b if cap is None else min(b,cap)
        if previous:
            aa=action_exact(P,X[j],usable,C[j]*100);a=[aa[k] if V[j,i] else 0 for i,k in enumerate(T)]
        else:
            v=P[:,:X.shape[1]]@X[j]+P[:,-2]*math.log(max(usable,1)/10000)+P[:,-1]
            w=np.maximum(v[:5],0);w/=max(float(w.sum()),1e-300)
            t=np.maximum(1+np.sum(F[j]*Q[T],axis=1),0)*V[j]
            for k in range(5):
                z=T==k;t[z]/=max(float(t[z].sum()),1e-300)
            f=float(np.clip(v[5],0,1));u,d=f.as_integer_ratio()
            budget=min(usable,max(usable*u//d,100*max(0,int(math.floor(v[6])))))
            a=[]
            for q in w[T]*t:
                n,d=float(q).as_integer_ratio();a.append(budget*n//(100*d))
            excess=sum(a)*100-usable
            if excess>0:
                for i in np.argsort(w[T]*t):
                    if excess<=0:break
                    v=min(a[i],(excess+99)//100);a[i]-=v;excess-=v*100
        stake=sum(a)*100;pay=sum(int(v)*int(y) for v,y in zip(a,Y[j]));assert 0<=stake<=usable
        b+=pay-stake;assert b>=0;peak=max(peak,b);low=min(low,b);dd=max(dd,1-b/peak)
        s=[sum(a[i]*100 for i in range(M) if T[i]==k) for k in range(5)]
        type_stake=[x+y for x,y in zip(type_stake,s)]
        ds.append(dict(date=r["date"],rid=r["rid"],before=before,after=b,stake=stake,payout=pay,profit=pay-stake,**{k+"_stake":v for k,v in zip(BET,s)},tickets=json.dumps([dict(**r["tickets"][i],stake=int(v)*100,payout=int(v)*int(Y[j,i])) for i,v in enumerate(a) if v],ensure_ascii=False)))
    wins=[x for x in ds if x["profit"]>0];st=sum(x["stake"] for x in ds);pa=sum(x["payout"] for x in ds)
    met=dict(start=10000,end=b,profit=b-10000,minimum=low,peak=peak,max_drawdown_pct=100*dd,bet_races=sum(x["stake"]>0 for x in ds),profitable_races=len(wins),total_stake=st,total_payout=pa,roi=100*pa/st if st else None,type_stake=dict(zip(BET,type_stake)),first=next((x for x in ds if x["stake"]>0),None),largest_profit=max((x["profit"] for x in ds),default=0))
    return met,ds
def learn(rows,D,prior,mode,cap):
    X,F,V,Y,C=D;rng=np.random.default_rng(SEED)
    base=seed_policies(X.shape[1]);base=np.concatenate([base,prior[None]])
    q=np.zeros((len(base),5,F.shape[-1]));scores=batch(base,q,D,cap)
    ix=np.argsort(-scores,kind="stable")[:24];P=base[ix];Q=q[ix];candidates=[(p.copy(),q.copy()) for p,q in zip(P,Q)]
    n=len(base)
    for gen in range(75):
        ix=rng.integers(0,len(P),size=128);pp=P[ix].copy();qq=Q[ix].copy();sigma=10**rng.uniform(-3,-.15,size=(len(pp),1,1))
        noise=rng.normal(size=pp.shape)*sigma;noise[:,:,:X.shape[1]]/=math.sqrt(X.shape[1]);pp+=noise
        if mode=="ticket":qq+=rng.normal(size=qq.shape)*sigma/math.sqrt(F.shape[-1])
        p=np.concatenate([P,pp]);q=np.concatenate([Q,qq]);s=batch(p,q,D,cap);ix=np.argsort(-s,kind="stable")[:24];P=p[ix];Q=q[ix];n+=len(pp)
        candidates.append((P[0].copy(),Q[0].copy()))
        if (gen+1)%25==0:print("DEPTH_GEN",mode,cap,gen+1,float(s[ix[0]]),flush=True)
    candidates+=list(zip(P,Q))
    # Exact ledger determines the finalist using only the allocator training period.
    i=max(range(len(candidates)),key=lambda i:ledger(*candidates[i],rows,D,cap)[0]["end"])
    return *candidates[i],n
def main():
    frozen=load_json("frozen/models.json");cm={k:load_json("adaptive/count_model_"+k+".json") for k in BET}
    assert load_json("frozen/parity.json")["status"]=="pass"
    prev=load_json("previous/model.json");races=collect();pay=payments(set(races));rows=make_data(races,pay,frozen,cm)
    keys=prev["keys"];assert set(keys)==set(rows["validation"][0]["features"])
    # Previous allocator fitted on original rank model's in-sample H2; new allocator trained on Q1.
    # Convert old coefficients to new scaler as a search seed, not as a constraint.
    sc=StandardScaler().fit(matrix(rows["validation"],keys));oldmean=np.array(prev["scaler_mean"]);oldscale=np.array(prev["scaler_scale"])
    oldP=np.array(prev["coef"]);P=oldP.copy();P[:,-1]+=oldP[:,:len(keys)]@((sc.mean_-oldmean)/oldscale);P[:,:len(keys)]*=sc.scale_/oldscale
    tsc=StandardScaler().fit(np.concatenate([r["F"][r["valid"]] for r in rows["validation"]]))
    D={s:dataset(rows[s],sc,keys,tsc) for s in PERIODS}
    result={"bounds":BOUNDS,"objective":"maximize final historical cash, no risk penalty","allocator_fit":"2026 Q1; frozen rank model fitted on 2025 H2","models":{},"limitations":["Q2 has been reused in the project; not prospective. Same-day race ID order proxy; no sales pool or real post-time verified. Historical payout held fixed, unlimited compounding is a mathematical diagnostic only.","Exposure cap of 10000 yen is a sensitivity experiment: any extra cash stays outside the available stake bankroll, but all cash counted at the end. Not a user-specified real operating rule.","Candidate ticket sets unchanged; ticket weighting can give zero stake to individual candidates. Both models train on Q1 only, finite evolutionary search, no guarantee of global optimum.","Frozen ranking and point models unchanged; no actual bets or site changes. Market probabilities derived from archived final odds."]}
    configs=[("previous",None),("previous",10000),("portfolio",None),("ticket",None),("portfolio",10000),("ticket",10000)]
    for mode,cap in configs:
        name=mode+("_uncapped" if cap is None else "_exposure10000")
        if mode=="previous":p,q,n=P,np.zeros((5,10)),0
        else:p,q,n=learn(rows["validation"],D["validation"],P,mode,cap)
        rr={"fit_policy_count":n,"periods":{}}
        for s in PERIODS:
            met,ds=ledger(p,q,rows[s],D[s],cap,mode=="previous");rr["periods"][s]=met
            pd.DataFrame(ds).to_csv(DEST/(name+"_"+s+".csv"),index=False)
        result["models"][name]=rr
        dump(DEST/(name+"_model.json"),dict(keys=keys,scaler_mean=sc.mean_.tolist(),scaler_scale=sc.scale_.tolist(),ticket_mean=tsc.mean_.tolist(),ticket_scale=tsc.scale_.tolist(),type_coef=p.tolist(),ticket_coef=q.tolist(),cap=cap,bounds=BOUNDS))
        print("DEPTH_RESULT",name,json.dumps(rr,ensure_ascii=False,allow_nan=False),flush=True)
        dump(DEST/"report.json",result)
if __name__=="__main__":main()
