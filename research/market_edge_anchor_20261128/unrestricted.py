"""Unrestricted legal-ticket formation learning; four frozen condition memberships only."""
from train import load,book,feats,OUT
from itertools import combinations,permutations,product
from collections import defaultdict,Counter
import csv,gzip,json,math,re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import PoissonRegressor
KINDS={"exacta":("2車単",2,True),"quinella":("2車複",2,False),"wide":("ワイド",2,False),"trio":("3連複",3,False),"trifecta":("3連単",3,True)}
def payments(ids):
    out=defaultdict(lambda:defaultdict(set))
    for family in ("2025","2026_h1","a_class_12","a3_challenge","all_classes"):
        for p in Path("data",family).rglob("payouts.csv"):
            with p.open(encoding="utf-8-sig",newline="") as f:
                for x in csv.DictReader(f):
                    rid=x.get("race_id")
                    if rid not in ids or x.get("status","paid") not in ("paid",""):continue
                    label=x.get("ticket_type") or x.get("bet_code") or x.get("bet_type")
                    for kind,(name,k,ordered) in KINDS.items():
                        if label not in (kind,name):continue
                        t=tuple(map(int,re.findall(r"\d+",str(x.get("combination","")))))
                        try:v=int(str(x.get("payout_yen","")).replace(",",""))
                        except ValueError:continue
                        if len(t)==k and len(set(t))==k and v>=100:
                            out[rid][kind].add((t if ordered else tuple(sorted(t)),v))
    return out
def collect():
    cards=load();out={};seen=set()
    for year in (2025,2026):
        with gzip.open(Path("data/odds_only")/f"odds_{year}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                obj=json.loads(line);rid=obj["race_id"]
                if rid not in cards or rid in seen:continue
                g=cards[rid];date=g.race_date.iloc[0]
                if date<"2025-07-01":continue
                cars=tuple(sorted(map(int,g.car)))
                three=book(obj["odds"].get("3連単",{}),cars,3,True);trio=book(obj["odds"].get("3連複",{}),cars,3,False)
                if three is None or trio is None:continue
                seen.add(rid);fs=feats(g,cars)
                p2={a:sum(v for t,v in three.items() if a in t[:2]) for a in cars}
                p3={a:sum(v for t,v in trio.items() if a in t) for a in cars}
                p1={a:sum(v for t,v in three.items() if a==t[0]) for a in cars}
                ent=-sum(p*math.log(p) for p in trio.values())/math.log(len(trio))
                h=lambda a,k:fs[a][k] if np.isfinite(fs[a][k]) else -1
                A={a for a in cars if h(a,"history_top2")>0.036474499851465225 and a>3 and p2[a]>0.07931389287114143}
                C={a for a in cars if h(a,"history_top2")<=0.036474499851465225}
                Cclean={a for a in C if h(a,"history_top2")>=0 and h(a,"history_n")>0}
                B={ab for ab in combinations(cars,2) if max(ab)>3 and max(h(a,"line_position") for a in ab)>2.5 and ent>0.7395333647727966}
                D={ab for ab in combinations(cars,2) if max(ab)<=3 and min(h(a,"history_n") for a in ab)>45.5}
                if not(A and B and C and D):continue
                podium=tuple(int(g.loc[g.pos==i,"car"].iloc[0]) for i in (1,2,3))
                out[rid]=dict(date=date,cars=cars,A=A,B=B,C=C,Cclean=Cclean,D=D,p1=p1,p2=p2,p3=p3,ent=ent,podium=podium,three=three,trio=trio)
    return out
def verified(r,kind,p):
    podium=r["podium"]
    expected={"exacta":{podium[:2]},"quinella":{tuple(sorted(podium[:2]))},"wide":set(combinations(sorted(podium),2)),"trio":{tuple(sorted(podium))},"trifecta":{podium}}[kind]
    d=dict(p)
    return d if set(d)==expected and len(p)==len(expected) else None

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.filterwarnings("always",category=ConvergenceWarning)
PERIODS=("train","validation","test")
def period(date):
    return "train" if date<"2026-01-01" else "validation" if date<"2026-04-01" else "test"
def all_tickets(r,kind):
    _,k,ordered=KINDS[kind]
    return list(permutations(r["cars"],k) if ordered else combinations(r["cars"],k))
def market_probabilities(r,kind):
    if kind=="trifecta":return r["three"]
    if kind=="trio":return r["trio"]
    q=defaultdict(float)
    if kind=="wide":
        for t,v in r["trio"].items():
            for ab in combinations(t,2):q[ab]+=v
    else:
        for t,v in r["three"].items():
            ab=t[:2] if kind=="exacta" else tuple(sorted(t[:2]))
            q[ab]+=v
    return q
def graph(r,t):
    nodes=[str(int(a in r["A"]))+str(int(a in r["C"])) for a in t]
    edges=[str(int(tuple(sorted(ab)) in r["B"]))+str(int(tuple(sorted(ab)) in r["D"])) for ab in combinations(t,2)]
    return "_".join(nodes)+"|"+"_".join(edges)
def feature(r,t,q,kind):
    # Only information derived from the four frozen rules and the historical market.
    # No car number rankings, axis templates, shape constraints, exclusion policies.
    l=math.log(max(q,1e-12))
    basic={"market_log_probability":l,"market_log_probability_squared":l*l,"field_size":len(r["cars"])}
    ordered=KINDS[kind][2]
    sig=graph(r,t) if ordered else min(graph(r,p) for p in permutations(t))
    detailed=dict(basic)
    detailed.update({"role_graph":sig,"role_graph_market_"+sig:l})
    for name in ("A","C"):
        detailed["ticket_"+name]=sum(a in r[name] for a in t)
        detailed["race_"+name]=len(r[name])/len(r["cars"])
    for name in ("B","D"):
        detailed["ticket_"+name]=sum(tuple(sorted(ab)) in r[name] for ab in combinations(t,2))
        detailed["race_"+name]=len(r[name])/math.comb(len(r["cars"]),2)
    if ordered:
        for i,a in enumerate(t):
            for name in ("A","C"):detailed[f"slot{i}_{name}"]=int(a in r[name])
        for i,j in combinations(range(len(t)),2):
            for name in ("B","D"):detailed[f"slots{i}{j}_{name}"]=int(tuple(sorted((t[i],t[j]))) in r[name])
    return basic,detailed
def prepare(races,pay,kind,clean):
    rows=[];base=[];detail=[];coverage=Counter()
    for rid,r0 in races.items():
        if clean and not r0["Cclean"]:continue
        p=period(r0["date"]);coverage[p+"_cohort"]+=1
        pp=verified(r0,kind,pay[rid].get(kind,set()))
        if pp is None:coverage[p+"_missing_or_mismatch"]+=1;continue
        r=dict(r0)
        if clean:r["C"]=r["Cclean"]
        ts=all_tickets(r,kind);qs=market_probabilities(r,kind)
        assert set(ts)==set(qs)
        assert np.isclose(sum(qs.values()),3 if kind=="wide" else 1)
        assert len(ts)==(math.perm(len(r["cars"]),KINDS[kind][1]) if KINDS[kind][2] else math.comb(len(r["cars"]),KINDS[kind][1]))
        coverage[p+"_valid"]+=1
        for t in ts:
            gross=pp.get(t,0)/100
            b,d=feature(r,t,qs[t],kind)
            rows.append((rid,r["date"],p,t,gross,qs[t],len(ts)))
            base.append(b);detail.append(d)
    df=pd.DataFrame(rows,columns=["rid","date","period","ticket","gross","q","legal_count"])
    return df,base,detail,dict(coverage)
def choose_model(df,features):
    train=df.period.eq("train").to_numpy()
    first=(df.date<"2025-10-01").to_numpy()&train
    second=train&~first
    if min(df.loc[first,"rid"].nunique(),df.loc[second,"rid"].nunique())<5:raise ValueError("too few training dates")
    vec=DictVectorizer()
    Xtr=vec.fit_transform([f for f,m in zip(features,train) if m])
    X=vec.transform(features)
    assert X.shape[0]==len(df)
    y=df.gross.to_numpy()
    w=1/df.legal_count.to_numpy()
    scores={}
    for alpha in (0.001,0.01,0.1,1.0,10.0):
        model=make_pipeline(StandardScaler(with_mean=False),PoissonRegressor(alpha=alpha,max_iter=400,tol=1e-7))
        model.fit(X[first],y[first],poissonregressor__sample_weight=w[first])
        pred=np.clip(model.predict(X[second]),1e-10,1e12)
        scores[alpha]=float(mean_poisson_deviance(y[second],pred,sample_weight=w[second]))
    alpha=min(scores,key=scores.get)
    model=make_pipeline(StandardScaler(with_mean=False),PoissonRegressor(alpha=alpha,max_iter=400,tol=1e-7))
    model.fit(Xtr,y[train],poissonregressor__sample_weight=w[train])
    pred=np.clip(model.predict(X),1e-10,1e12)
    return pred,{"alpha":alpha,"training_time_split_losses":scores,"feature_count":X.shape[1]}
def rank_races(df,pred):
    d=df.copy();d["prediction"]=pred
    out={p:[] for p in PERIODS}
    for rid,z in d.groupby("rid",sort=False):
        # Deterministic tie break on market probability then tuple; all legal tickets remain eligible.
        z=z.sort_values(["prediction","q","ticket"],ascending=[False,False,True],kind="mergesort")
        out[z.period.iloc[0]].append((rid,z))
    return out
def curve(groups,max_k):
    if not groups:return None
    k=np.arange(1,max_k+1);gross=np.zeros(max_k);hits=np.zeros(max_k);points=np.zeros(max_k);payout=np.zeros(max_k)
    for _,z in groups:
        count=np.minimum(k,len(z))
        cum=np.cumsum(z.gross.to_numpy())[count-1]
        gross+=cum/count;hits+=cum>0;points+=count;payout+=cum
    n=len(groups)
    return {"n":n,"roi":100*gross/n,"hit":hits/n,"mean_points":points/n,"point_equal_roi":100*payout/points}
def measure(c,k):
    i=k-1
    return {"races":c["n"],"roi":float(c["roi"][i]),"hit_rate":float(c["hit"][i]),"mean_points":float(c["mean_points"][i]),"point_equal_roi":float(c["point_equal_roi"][i])}
def summarize_shape(ts,kind):
    common=set(ts[0])
    for t in ts[1:]:common.intersection_update(t)
    result={"points":len(ts),"common_riders":len(common),"distinct_riders":len(set(a for t in ts for a in t))}
    if KINDS[kind][2]:
        result["slot_cardinalities"]=[len(set(t[i] for t in ts)) for i in range(len(ts[0]))]
        if kind=="exacta":result["reverse_pair_fraction"]=sum(tuple(reversed(t)) in set(ts) for t in ts)/len(ts)
    else:
        result["slot_cardinalities"]=None
    return result
def compact_formation(ts,kind):
    # Exact compression only. Group by the first k-1 slots (ascending tuples for unordered).
    # No extra tickets introduced by compression.
    blocks=defaultdict(set)
    for t in sorted(ts):blocks[t[:-1]].add(t[-1])
    sep="-" if KINDS[kind][2] else "="
    return "; ".join(sep.join(map(str,a))+sep+"{"+",".join(map(str,sorted(b)))+"}" for a,b in blocks.items())
def selected_summary(groups,k,kind,races,clean,mode,label,policy):
    decisions=[];shapes=Counter();nodes=Counter();edges=Counter();slot=Counter()
    total_tickets=0;total_positions=0;total_pairs=0
    for rid,z in groups:
        z=z.iloc[:min(k,len(z))]
        ts=z.ticket.tolist();shape=summarize_shape(ts,kind)
        sh=str(shape["slot_cardinalities"]) if shape["slot_cardinalities"] is not None else "common="+str(shape["common_riders"])
        shapes[sh]+=1
        r=dict(races[rid])
        if clean:r["C"]=r["Cclean"]
        for t in ts:
            total_tickets+=1;total_positions+=len(t);total_pairs+=math.comb(len(t),2)
            for name in ("A","C"):
                nodes[name]+=sum(a in r[name] for a in t)
                if KINDS[kind][2]:
                    for i,a in enumerate(t):slot[f"{name}_slot{i+1}"]+=int(a in r[name])
            for name in ("B","D"):edges[name]+=sum(tuple(sorted(ab)) in r[name] for ab in combinations(t,2))
        decisions.append(dict(mode=mode,kind=kind,model=label,policy=policy,rid=rid,date=z.date.iloc[0],points=len(ts),payout_yen=float(z.gross.sum()*100),hit=bool(z.gross.sum()>0),formation=compact_formation(ts,kind),tickets=";".join("-".join(map(str,t)) for t in ts),**{x:y for x,y in shape.items() if x!="points"}))
    return {"shapes":dict(shapes.most_common(12)),"condition_share_positions":{k:v/total_positions for k,v in nodes.items()},"condition_share_pairs":{k:v/total_pairs for k,v in edges.items()},"ordered_slot_condition_share":{k:v/total_tickets for k,v in slot.items()},"examples":[{k:x[k] for k in ("rid","date","formation","points")} for x in decisions[:3]]},decisions
def self_test():
    r={"cars":(1,2,3,4),"A":{4},"C":{1},"B":{(2,4)},"D":{(1,2)}}
    assert len(all_tickets(r,"exacta"))==12 and len(all_tickets(r,"trifecta"))==24
    assert len(all_tickets(r,"trio"))==4 and len(all_tickets(r,"wide"))==6
    assert feature(r,(1,2,4),.1,"trio")==feature(r,(4,1,2),.1,"trio")
    assert feature(r,(1,4),.1,"exacta")[1]!=feature(r,(4,1),.1,"exacta")[1]
    assert compact_formation([(1,2,3),(1,2,4)],"trifecta")=="1-2-{3,4}"
    print("SELF_TEST_OK",flush=True)
def main():
    self_test()
    if "--self-test" in __import__("sys").argv:return
    races=collect();pay=payments(set(races))
    print("COHORT",dict(Counter(period(r["date"]) for r in races.values())),flush=True)
    result={"cohort":dict(Counter(period(r["date"]) for r in races.values())),"clean_cohort":dict(Counter(period(r["date"]) for r in races.values() if r["Cclean"])),"modes":{},"limitations":[
        "Only the four explicitly retained conditions and market probability derived from existing books. No predetermined formations, anchors, ranking cuts, or point-count caps.",
        "All legal tickets evaluated; for equal ticket stake, the highest expected gross tickets maximize additive expected gross at any fixed count. Learn count from every possible count in the validation period, including one-point as diagnostic and multi-point separately.",
        "Market-only baseline and condition graph model both trained; regularization selected by earlier training time split. No test-based model or count choice.",
        "Actual payouts required; missing/mismatched race excluded per bet. Exacta, quinella, wide market probability proxies; historical final odds only.",
        "Clean cohort recomputes C membership from observed histories. Same previously used time splits, not independent future results; small cohort. No live recommendation or site change.",
        "Five car-number bet types; bracket pools not included. Equal-race normalized ROI and equal-point ROI both shown. Count selection uses equal-race validation ROI, not proven profitability."]}
    decisions=[];curves=[]
    for mode in ("original","observed_history_only"):
        clean=mode!="original";result["modes"][mode]={}
        for kind in KINDS:
            df,base,detail,cov=prepare(races,pay,kind,clean)
            obj={"coverage":cov};result["modes"][mode][kind]=obj
            print("COVERAGE",mode,kind,cov,flush=True)
            if df.empty or min(df[df.period==p].rid.nunique() for p in PERIODS)<20:
                obj["status"]="insufficient";continue
            max_k=int(df.legal_count.max())
            obj["legal_max"]=max_k;obj["models"]={}
            for label,fs in (("market_only",base),("four_conditions",detail)):
                try:pred,meta=choose_model(df,fs)
                except ValueError as e:
                    obj["models"][label]={"status":str(e)};continue
                ranked=rank_races(df,pred);cs={p:curve(ranked[p],max_k) for p in PERIODS}
                opts={"unrestricted":int(np.argmax(cs["validation"]["roi"]))+1,"multi_ticket":int(np.argmax(cs["validation"]["roi"][1:]))+2}
                res={"model":meta,"policies":{}}
                for policy,k in opts.items():
                    measures={p:measure(cs[p],k) for p in PERIODS}
                    shape,rows=selected_summary(ranked["test"],k,kind,races,clean,mode,label,policy)
                    decisions+=rows
                    res["policies"][policy]={"learned_count":k,"periods":measures,"test_structure":shape}
                obj["models"][label]=res
                for p in PERIODS:
                    for k in range(1,max_k+1):curves.append(dict(mode=mode,kind=kind,model=label,period=p,count=k,**measure(cs[p],k)))
                print("POLICY",mode,kind,label,json.dumps(res,ensure_ascii=False,allow_nan=False),flush=True)
    if decisions:pd.DataFrame(decisions).to_csv(OUT/"unrestricted_formations.csv.gz",index=False,compression="gzip")
    if curves:pd.DataFrame(curves).to_csv(OUT/"all_legal_counts.csv.gz",index=False,compression="gzip")
    (OUT/"unrestricted_report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    print("UNRESTRICTED_RESULT",json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
