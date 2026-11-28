"""Portable bounded adaptive inference, using frozen research coefficients."""
import math,json,sys
from release_predict import make_race,market_probabilities,all_tickets,feature,score,compact_formation,KINDS
BOUNDS={"exacta":[4,8],"quinella":[2,4],"wide":[3,7],"trio":[6,12],"trifecta":[5,10]}
def linear(model,f):
    return float(model["intercept"])+sum((float(f.get(k,0))/s)*w for k,s,w in zip(model["feature_names"],model["scale"],model["coef"]))
def count_features(r,ranked):
    n=len(ranked);p=[v for v,q,t in ranked];q=[q for v,q,t in ranked]
    common={"field":len(r["cars"]),"entropy":-sum(v*math.log(v) for v in r["trio"].values())/math.log(len(r["trio"])),"A_share":len(r["A"])/len(r["cars"]),"C_share":len(r["C"])/len(r["cars"]),"B_share":len(r["B"])/math.comb(len(r["cars"]),2),"D_share":len(r["D"])/math.comb(len(r["cars"]),2),"log_top":math.log1p(p[0]),"log_mean":math.log1p(sum(p)/n),"market_max":max(q)}
    sp=sq=0.;out=[]
    for i in range(n):
        k=i+1;sp+=p[i];sq+=q[i];frac=k/n;lk=math.log1p(k);lm=math.log1p(p[i])
        f={**common,"log_count":lk,"log_count_sq":lk*lk,"fraction":frac,"fraction_sq":frac*frac,"log_prefix_mean":math.log1p(sp/k),"log_boundary_score":lm,"log_score_drop":common["log_top"]-lm,"market_prefix_mass":sq,"market_boundary":q[i],"market_mean":sq/k}
        for key,value in common.items():f[key+"_x_fraction"]=value*frac;f[key+"_x_log_count"]=value*lk
        out.append(f)
    return out
def predict_race(r,bundle,bounds=None):
    bounds=bundle["bounds"] if bounds is None else bounds
    membership={k:sorted(r[k]) for k in ("A","B","C","D")}
    if not all(membership.values()):return {"status":"not_qualified","conditions":membership,"bets":{}}
    out={}
    for kind in KINDS:
        qs=market_probabilities(r,kind);ts=all_tickets(r,kind)
        if set(qs)!=set(ts):raise ValueError("market book coverage mismatch")
        ranked=sorted(((score(bundle["models"][kind],feature(r,t,qs[t],kind)[1]),qs[t],t) for t in ts),key=lambda z:(-z[0],-z[1],z[2]))
        L,U=bounds[kind];n=len(ranked);lo,hi=min(L,n),min(U,n)
        f=count_features(r,ranked)
        vals=[linear(bundle["count_models"][kind],f[k-1]) for k in range(lo,hi+1)]
        k=lo+max(range(len(vals)),key=lambda i:vals[i])
        chosen=ranked[:k];tickets=[t for _,_,t in chosen]
        out[kind]={"points":k,"bounds":[L,U],"tickets":tickets,"formation":compact_formation(tickets,kind),"model_expected_gross":sum(v for v,_,_ in chosen)/k,"count_model_score":vals[k-lo]}
    return {"status":"qualified","conditions":membership,"history_missing_sensitive":not bool(r["Cclean"]),"bets":out}
def predict(payload,bundle):
    try:return predict_race(make_race(payload),bundle)
    except (ValueError,TypeError,KeyError,OverflowError) as e:return {"status":"unavailable","reason":str(e),"bets":{}}
if __name__=="__main__":
    bundle=json.load(open(sys.argv[1],encoding="utf8"))
    print(json.dumps(predict(json.load(sys.stdin),bundle),ensure_ascii=False,allow_nan=False))
