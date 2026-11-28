"""Portable frozen inference: copied research feature definitions, no fitting or results needed."""
from itertools import combinations,permutations
from collections import defaultdict
import math,re,json,sys
# The original book parser uses np.isfinite. Equivalent scalar implementation.
class np:
    isfinite=staticmethod(math.isfinite)
KINDS={"exacta":("2車単",2,True),"quinella":("2車複",2,False),"wide":("ワイド",2,False),"trio":("3連複",3,False),"trifecta":("3連単",3,True)}
def book(raw,cars,k,ordered):
    target=set(permutations(cars,k) if ordered else combinations(cars,k));out={}
    for key,v in raw.items():
        t=tuple(map(int,re.findall(r"\d+",str(key))))
        if not ordered:t=tuple(sorted(t))
        try:v=float(v)
        except (ValueError,TypeError):return None
        if t not in target or t in out or not np.isfinite(v) or v<1:return None
        out[t]=1/v
    if set(out)!=target:return None
    z=sum(out.values())
    return {k:v/z for k,v in out.items()}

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

def compact_formation(ts,kind):
    # Exact compression only. Group by the first k-1 slots (ascending tuples for unordered).
    # No extra tickets introduced by compression.
    blocks=defaultdict(set)
    for t in sorted(ts):blocks[t[:-1]].add(t[-1])
    sep="-" if KINDS[kind][2] else "="
    return "; ".join(sep.join(map(str,a))+sep+"{"+",".join(map(str,sorted(b)))+"}" for a,b in blocks.items())

COUNTS={"exacta":2,"quinella":15,"wide":4,"trio":3,"trifecta":2}
def make_race(payload):
    riders=payload["riders"]
    cars=tuple(sorted(int(x["car"]) for x in riders))
    if not 5<=len(cars)<=9 or len(set(cars))!=len(cars) or any(a<1 or a>9 for a in cars):raise ValueError("invalid runners")
    if any(k not in x for x in riders for k in ("history_n","history_top2_count","line_position")):raise ValueError("explicit history and line fields required")
    three=book(payload["odds"].get("3連単",{}),cars,3,True)
    trio=book(payload["odds"].get("3連複",{}),cars,3,False)
    if three is None or trio is None:raise ValueError("complete valid odds books required")
    p2={a:sum(v for t,v in three.items() if a in t[:2]) for a in cars}
    p3={a:sum(v for t,v in trio.items() if a in t) for a in cars}
    p1={a:sum(v for t,v in three.items() if a==t[0]) for a in cars}
    ent=-sum(p*math.log(p) for p in trio.values())/math.log(len(trio))
    fs={}
    for x in riders:
        n=x["history_n"];s=x["history_top2_count"];pos=x["line_position"]
        if n is not None and (not isinstance(n,int) or n<0):raise ValueError("invalid history_n")
        if s is not None and (not isinstance(s,int) or s<0 or (n is not None and s>n)):raise ValueError("invalid history_top2_count")
        if pos is not None and (not isinstance(pos,(int,float)) or not math.isfinite(pos)):raise ValueError("invalid line_position")
        fs[int(x["car"])]=(n if n is not None else -1,(s+1)/(n+7) if n is not None and s is not None else -1,pos if pos is not None else -1)
    h=lambda a,k:fs[a][k]
    A={a for a in cars if h(a,1)>0.036474499851465225 and a>3 and p2[a]>0.07931389287114143}
    C={a for a in cars if h(a,1)<=0.036474499851465225}
    Cclean={a for a in C if h(a,1)>=0 and h(a,0)>0}
    B={ab for ab in combinations(cars,2) if max(ab)>3 and max(h(a,2) for a in ab)>2.5 and ent>0.7395333647727966}
    D={ab for ab in combinations(cars,2) if max(ab)<=3 and min(h(a,0) for a in ab)>45.5}
    return dict(cars=cars,A=A,B=B,C=C,Cclean=Cclean,D=D,p1=p1,p2=p2,p3=p3,ent=ent,three=three,trio=trio)
def score(model,features):
    # DictVectorizer numeric values and string categories; same column order as fit.
    values={}
    for k,v in features.items():
        if isinstance(v,str):values[k+"="+v]=1.0
        else:values[k]=float(v)
    linear=float(model["intercept"])+sum((values.get(k,0.0)/s)*w for k,s,w in zip(model["feature_names"],model["scale"],model["coef"]))
    return math.exp(max(math.log(1e-10),min(math.log(1e12),linear)))
def predict_race(r,bundle):
    membership={k:sorted(r[k]) for k in ("A","B","C","D")}
    if not all(membership.values()):return {"status":"not_qualified","conditions":membership,"bets":{}}
    out={}
    for kind,count in COUNTS.items():
        qs=market_probabilities(r,kind);ts=all_tickets(r,kind)
        if set(qs)!=set(ts):raise ValueError("market book coverage mismatch")
        ranked=sorted(((score(bundle["models"][kind],feature(r,t,qs[t],kind)[1]),qs[t],t) for t in ts),key=lambda z:(-z[0],-z[1],z[2]))
        chosen=ranked[:count];tickets=[t for _,_,t in chosen]
        out[kind]={"points":len(tickets),"tickets":tickets,"formation":compact_formation(tickets,kind),
                   "model_expected_gross":sum(v for v,_,_ in chosen)/len(chosen)}
    return {"status":"qualified","conditions":membership,"history_missing_sensitive":not bool(r["Cclean"]),"bets":out}
def predict(payload,bundle):
    try:return predict_race(make_race(payload),bundle)
    except (ValueError,TypeError,KeyError,OverflowError) as e:return {"status":"unavailable","reason":str(e),"bets":{}}
if __name__=="__main__":
    bundle=json.load(open(sys.argv[1],encoding="utf8"))
    payload=json.load(sys.stdin)
    print(json.dumps(predict(payload,bundle),ensure_ascii=False,allow_nan=False))
