"""Audit Haruq race selection and ticket generation, independently of stake sizing.
Joint conditional podium model; chronological train/calibration/selection/test.
No site changes. Final odds are historical, not pre-bet snapshots.
"""
from count_range import *
from release_adaptive import linear
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor
from collections import defaultdict
DEST=Path("system_depth_output");DEST.mkdir(exist_ok=True)
BOUNDS={"exacta":[4,6],"quinella":[2,4],"wide":[3,5],"trio":[5,8],"trifecta":[5,10]}
BET=list(BOUNDS)
def save(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
def collect_all():
    cards=load();out={};seen=set()
    for year in (2025,2026):
        with gzip.open(Path("data/odds_only")/f"odds_{year}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                obj=json.loads(line);rid=obj["race_id"]
                if rid not in cards or rid in seen:continue
                g=cards[rid];date=g.race_date.iloc[0]
                if date<"2025-07-01":continue
                cars=tuple(sorted(map(int,g.car)));raw=obj["odds"]
                three=book(raw.get("3連単",{}),cars,3,True);trio=book(raw.get("3連複",{}),cars,3,False)
                if three is None or trio is None:continue
                seen.add(rid);fs=feats(g,cars)
                p2={a:sum(v for t,v in three.items() if a in t[:2]) for a in cars}
                p3={a:sum(v for t,v in trio.items() if a in t) for a in cars}
                p1={a:sum(v for t,v in three.items() if a==t[0]) for a in cars}
                ent=-sum(p*math.log(p) for p in trio.values())/math.log(len(trio))
                h=lambda a,k:fs[a][k] if np.isfinite(fs[a][k]) else -1
                A={a for a in cars if h(a,"history_top2")>0.036474499851465225 and a>3 and p2[a]>0.07931389287114143}
                C={a for a in cars if h(a,"history_top2")<=0.036474499851465225}
                B={ab for ab in combinations(cars,2) if max(ab)>3 and max(h(a,"line_position") for a in ab)>2.5 and ent>0.7395333647727966}
                D={ab for ab in combinations(cars,2) if max(ab)<=3 and min(h(a,"history_n") for a in ab)>45.5}
                Cclean={a for a in C if h(a,"history_top2")>=0 and h(a,"history_n")>0}
                podium=tuple(int(g.loc[g.pos==i,"car"].iloc[0]) for i in (1,2,3))
                # Actual archived prices retained for only the two books that have prices.
                prices={}
                for key,kind in (("3連単","trifecta"),("3連複","trio")):
                    prices[kind]={tuple(map(int,re.findall(r"\d+",str(t)))) if kind=="trifecta" else tuple(sorted(map(int,re.findall(r"\d+",str(t))))):float(v) for t,v in raw[key].items()}
                out[rid]=dict(date=date,cars=cars,A=A,B=B,C=C,Cclean=Cclean,D=D,p1=p1,p2=p2,p3=p3,ent=ent,podium=podium,three=three,trio=trio,fs=fs,prices=prices)
    return out
def mask4(r):return sum(1<<i for i,k in enumerate(("A","B","C","D")) if r[k])
def block(r):
    cars=r["cars"];ts=list(permutations(cars,3));tt=np.array(ts);ix={a:i for i,a in enumerate(cars)}
    I=np.array([[ix[a] for a in t] for t in ts]);q=np.array([r["three"][t] for t in ts]);l=np.log(q)
    tq=np.array([r["trio"][tuple(sorted(t))] for t in ts])
    rider=[]
    for a in cars:
        f=r["fs"][a];n=f["history_n"];missing=not np.isfinite(n)
        lp=f["line_position"];ls=f["line_size"];term=f["term"]
        rider.append([0 if missing else math.log1p(max(n,0)),0 if missing else f["history_top2"],0 if missing else f["history_top3"],int(missing),0 if not np.isfinite(lp) else lp,0 if not np.isfinite(ls) else ls,int(not np.isfinite(lp)),0 if not np.isfinite(term) else term/100, f["front"],f["chase"],a/len(cars)])
    R=np.array(rider)
    # Position-dependent continuous rider features and discrepancy between two market books.
    cols=[l,l*l,np.log(tq),np.log(tq)-l]
    for j in range(3):cols.extend(R[I[:,j]].T)
    basic=np.stack(cols,axis=1)
    rules=[]
    for j in range(3):
        rules.extend([np.isin(tt[:,j],list(r[k])).astype(float) for k in ("A","C")])
    for j,h in combinations(range(3),2):
        for k in ("B","D"):
            rules.append(np.array([tuple(sorted((t[j],t[h]))) in r[k] for t in ts],float))
    F=np.column_stack([basic,*rules]).astype(np.float32)
    return F,l.astype(np.float32),ts.index(r["podium"]),ts,basic.shape[1]
def make_groups(races):
    groups=defaultdict(list);basic=None
    for rid,r in races.items():
        F,l,y,ts,basic=block(r)
        groups[len(ts)].append((rid,r["date"],F,l,y))
    out={}
    for n,a in groups.items():
        out[n]=dict(ids=[x[0] for x in a],dates=np.array([x[1] for x in a]),F=np.stack([x[2] for x in a]),logq=np.stack([x[3] for x in a]),y=np.array([x[4] for x in a]))
    return out,basic
def fit(groups,p,until,alpha,after="2025-07-01"):
    pieces=[]
    for g in groups.values():
        m=(g["dates"]>=after)&(g["dates"]<until)
        if m.any():pieces.append((g["F"][m,:,:p],g["logq"][m],g["y"][m]))
    N=sum(len(y) for F,l,y in pieces)
    scale=np.sqrt(sum((F.astype(np.float64)**2).sum(axis=(0,1)) for F,l,y in pieces)/sum(F.shape[0]*F.shape[1] for F,l,y in pieces));scale=np.maximum(scale,1e-6).astype(np.float32)
    pieces=[(F/scale,l,y) for F,l,y in pieces]
    def objective(w):
        loss=0.;grad=np.zeros(p);w32=w.astype(np.float32)
        for F,l,y in pieces:
            s=l+F@w32;z=logsumexp(s,axis=1);loss+=float((z-s[np.arange(len(y)),y]).sum(dtype=np.float64))
            prob=np.exp(s-z[:,None]);prob[np.arange(len(y)),y]-=1
            grad+=np.einsum("ij,ijk->k",prob,F,dtype=np.float64,optimize=True)
        return loss/N+.5*alpha*(w@w),grad/N+alpha*w
    opt=minimize(objective,np.zeros(p),jac=True,method="L-BFGS-B",options={"maxiter":100,"ftol":1e-8})
    return dict(coef=(opt.x/scale).tolist(),alpha=alpha,converged=bool(opt.success),fit_races=N,iterations=int(opt.nit))
def probs(g,model):
    if model is None:s=g["logq"]
    else:
        w=np.array(model["coef"],np.float32);s=g["logq"]+g["F"][:,:,:len(w)]@w
    return np.exp(s-logsumexp(s,axis=1)[:,None])
def loss(groups,model,start,end):
    a=[]
    for g in groups.values():
        m=(g["dates"]>=start)&(g["dates"]<end);p=probs(g,model)
        a.extend(-np.log(np.maximum(p[np.arange(len(p)),g["y"]][m],1e-30)))
    return float(np.mean(a))
def choose_fit(groups,p):
    choices=[]
    for alpha in (.001,.01,.1,1.):
        m=fit(groups,p,"2025-10-01",alpha);v=loss(groups,m,"2025-10-01","2026-01-01");choices.append((v,alpha))
    _,alpha=min(choices);m=fit(groups,p,"2026-01-01",alpha);m["inner_logloss"]=choices;return m
def aggregate(r,ts,p):
    d={k:defaultdict(float) for k in BET}
    for t,v in zip(ts,p):
        d["trifecta"][t]+=v;d["trio"][tuple(sorted(t))]+=v;d["exacta"][t[:2]]+=v;d["quinella"][tuple(sorted(t[:2]))]+=v
        for ab in combinations(sorted(t),2):d["wide"][ab]+=v
    return d
def rank_candidates(r,p,kind,old=None):
    q=market_probabilities(r,kind);actual=r["prices"].get(kind)
    # For missing three bet-type price books only a normalized proxy is used, never called true EV.
    if old is None:
        score={t:p[t]*(actual[t] if actual else 1/max(q[t],1e-12)) for t in q}
    else:
        score={t:portable_score(old,feature(r,t,q[t],kind)[1]) for t in q}
    return sorted(q,key=lambda t:(-score[t],-q[t],t)),score,q
def payout_metrics(rows):
    if not rows:return dict(races=0,stake=0,payout=0,roi=None,profit=0,hits=0,median_hit_payout=None,largest_share=None,roi_without_largest=None)
    n=len(rows);st=sum(r["points"]*100 for r in rows);pa=sum(r["payout"] for r in rows);hit=[r["payout"] for r in rows if r["payout"]>0];maxr=max(rows,key=lambda r:r["payout"]);st2=st-maxr["points"]*100
    return dict(races=n,stake=st,payout=pa,roi=100*pa/st,profit=pa-st,hits=len(hit),median_hit_payout=float(np.median(hit)) if hit else None,largest_share=max(hit)/pa if hit else None,roi_without_largest=100*(pa-maxr["payout"])/st2 if st2 else None)
def race_inputs(r,kind,chosen,scores,q,p):
    z=np.array([scores[t] for t in chosen]);qq=np.array([q[t] for t in chosen]);pp=np.array([p[t] for t in chosen])
    return [len(r["cars"]),r["ent"],len(r["A"])/len(r["cars"]),len(r["C"])/len(r["cars"]),len(r["B"])/math.comb(len(r["cars"]),2),len(r["D"])/math.comb(len(r["cars"]),2),float(np.mean([not np.isfinite(f["history_n"]) for f in r["fs"].values()])),len(chosen),float(z.mean()),float(z.max()),float(z.min()),float(qq.sum()),float(pp.sum()),float(qq.max()),float(pp.max())]
def main():
    races=collect_all();selected={rid:r for rid,r in races.items() if mask4(r)==15};assert len(selected)==696,(len(races),len(selected))
    pay=payments(set(races));groups,basic=make_groups(races);pdim=next(iter(groups.values()))["F"].shape[-1]
    frozen=json.loads(FROZEN.read_text());cm={k:json.loads(Path("adaptive/count_model_"+k+".json").read_text()) for k in BET}
    models={"market":None,"calibrated_market":choose_fit(groups,4),"continuous":choose_fit(groups,basic),"continuous_plus_four":choose_fit(groups,pdim)}
    report={"coverage":{s:sum(period(r["date"])==s for r in races.values()) for s in PERIODS},"four_condition_coverage":{s:sum(period(r["date"])==s for r in selected.values()) for s in PERIODS},"models":models,"prediction":{},"ticket":{},"selection":{},"limitations":["All inputs use archived final odds, not verified purchase-time snapshots. Q2 is reused research data, not untouched prospective evidence.","Three actual odds books missing: exacta, quinella and wide ranking uses marginal probability proxy; actual verified payouts used for evaluation.","The four condition discovery itself used historical periods. Ablation and new models do not make the previously reused Q2 independent.","No bankroll simulation, no site changes, no actual wagers. 100 yen per ticket is an evaluation unit only. Count range unchanged; new model point counts compared using matching current counts on the four-condition cohort, and learned separately using Q1 March on all races. Selection models use only Q1 Jan-Feb labels; thresholds and counts selected on March."]}
    pred={}
    for name,model in models.items():
        pr={};parts=defaultdict(list)
        for g in groups.values():
            pp=probs(g,model)
            for i,rid in enumerate(g["ids"]):
                r=races[rid];ts=list(permutations(r["cars"],3));p=pp[i];pr[rid]=p
                y=g["y"][i];v=float(-np.log(max(p[y],1e-30)));hit=float(np.argmax(p)==y);brier=float(np.sum(p*p)-2*p[y]+1)
                parts[(period(r["date"]),"all")].append((v,hit,brier))
                if mask4(r)==15:parts[(period(r["date"]),"four")].append((v,hit,brier))
        report["prediction"][name]={s+"_"+c:dict(races=len(a),logloss=float(np.mean(a,axis=0)[0]),top1=float(np.mean(a,axis=0)[1]),brier=float(np.mean(a,axis=0)[2])) for (s,c),a in parts.items()}
        pred[name]=pr
        print("SYSTEM_PREDICTION",name,json.dumps(report["prediction"][name]),flush=True)
    del groups
    # Recreate actual deployed counts and old rankings on the original qualified cohort.
    old={}
    for kind in BET:
        df,_,detail,cov=prepare(selected,pay,kind,False);pred0=frozen_scores(detail,frozen["models"][kind]);z,fs=count_data(df,pred0,np.ones(len(df),bool),selected);z["score"]=[linear(cm[kind],f) for f in fs];counts={}
        for rid,g in z.groupby("rid",sort=False):
            L,U=BOUNDS[kind];n=int(g.n.iloc[0]);h=g[g.k.between(min(L,n),min(U,n))];i=h.score.idxmax();counts[rid]=int(z.loc[i,"k"])
        old[kind]=counts
    data=[]
    for rid,r in races.items():
        ts=list(permutations(r["cars"],3));m=mask4(r)
        aggregated={name:aggregate(r,ts,pred[name][rid]) for name in models}
        for kind in BET:
            y=verified(r,kind,pay[rid].get(kind,set()))
            if y is None:continue
            for name in models:
                p=aggregated[name][kind]
                ranked,scores,q=rank_candidates(r,p,kind)
                if name=="market":
                    # Market probabilities alone imply no edge; deterministic popularity baseline.
                    ranked=sorted(q,key=lambda t:(-q[t],t))
                    scores={t:1.0 for t in q}
                for k in range(BOUNDS[kind][0],min(BOUNDS[kind][1],len(ranked))+1):
                    chosen=ranked[:k]
                    data.append(dict(rid=rid,date=r["date"],period=period(r["date"]),mask=m,kind=kind,model=name,points=k,payout=sum(y.get(t,0) for t in chosen),matched=(old[kind].get(rid)==k),features=race_inputs(r,kind,chosen,scores,q,p)))
            if rid in old[kind]:
                p=aggregated["market"][kind];ranked,scores,q=rank_candidates(r,p,kind,frozen["models"][kind]);k=old[kind][rid];chosen=ranked[:k]
                data.append(dict(rid=rid,date=r["date"],period=period(r["date"]),mask=m,kind=kind,model="current",points=k,payout=sum(y.get(t,0) for t in chosen),matched=True,features=race_inputs(r,kind,chosen,scores,q,p)))
    # No evaluation outcome used to choose the model on Q2; retain all candidates separately.
    df=pd.DataFrame(data)
    for (kind,name,s),d in df[df.matched].groupby(["kind","model","period"]):
        report["ticket"].setdefault(kind,{}).setdefault(name,{})[s]=payout_metrics(d.to_dict("records"))
    for kind in BET:
        report["selection"][kind]={}
        for name in models:
            d=df[(df.kind==kind)&(df.model==name)].copy()
            tr=d[(d.date>="2026-01-01")&(d.date<"2026-03-01")];va=d[(d.date>="2026-03-01")&(d.date<"2026-04-01")];te=d[d.period=="test"]
            if min(tr.rid.nunique(),va.rid.nunique(),te.rid.nunique())<30:continue
            X=lambda z:np.asarray(z.features.tolist())
            target=tr.payout.to_numpy()/(100*tr.points.to_numpy())-1
            # Train only on earlier Q1. Weight each race equally across its available counts.
            w=1/tr.groupby("rid").rid.transform("size").to_numpy()
            candidates=[]
            for leaves in (3,7,15):
                m=HistGradientBoostingRegressor(max_leaf_nodes=leaves,max_iter=100,l2_regularization=10,min_samples_leaf=30,random_state=42).fit(X(tr),target,sample_weight=w)
                v=va.assign(pred=m.predict(X(va))).sort_values(["rid","pred","points"],ascending=[True,False,True]).drop_duplicates("rid")
                # Threshold candidates are every distinct validation prediction, plus no purchase.
                v=v.sort_values("pred",ascending=False);profits=(v.payout-v.points*100).to_numpy();cum=np.cumsum(profits);ends=np.flatnonzero(np.r_[v.pred.to_numpy()[1:]!=v.pred.to_numpy()[:-1],True])
                if len(ends) and np.max(cum[ends])>0:
                    i=ends[np.argmax(cum[ends])];cut=float(v.pred.iloc[i]);profit=int(cum[i])
                else:cut=None;profit=0
                candidates.append((profit,-leaves,cut,m))
            _,neg,cut,m=max(candidates,key=lambda x:(x[0],x[1]))
            item={"leaves":-neg,"threshold":cut,"periods":{},"all_combinations":{}}
            for s,z in (("march",va),("test",te)):
                v=z.assign(pred=m.predict(X(z))).sort_values(["rid","pred","points"],ascending=[True,False,True]).drop_duplicates("rid")
                chosen=v[v.pred>=cut] if cut is not None else v.iloc[:0]
                item["periods"][s]=payout_metrics(chosen.to_dict("records"))
                item["all_combinations"][s]=payout_metrics(v.to_dict("records"))
                chosen.drop(columns="features").to_csv(DEST/(kind+"_"+name+"_"+s+"_selected.csv"),index=False)
            report["selection"][kind][name]=item
        # Ablate all conjunctions of the four conditions, with the same learned rank/count model;
        # report Q1 and Q2 separately instead of choosing a rule on Q2.
        d=df[(df.kind==kind)&(df.model=="continuous")];k=BOUNDS[kind][0];d=d[d.points==k]
        report["selection"][kind]["four_ablation"]={str(m):{s:payout_metrics(d[(d.period==s)&((d["mask"]&m)==m)].to_dict("records")) for s in ("validation","test")} for m in range(16)}
        print("SYSTEM_TICKET",kind,json.dumps(report["ticket"][kind],allow_nan=False),flush=True)
        print("SYSTEM_SELECTION",kind,json.dumps(report["selection"][kind],allow_nan=False),flush=True)
        save(DEST/"report.json",report)
    df.drop(columns="features").to_csv(DEST/"all_rank_count_outcomes.csv.gz",index=False,compression="gzip")
    print("SYSTEM_DONE",flush=True)
if __name__=="__main__":main()
