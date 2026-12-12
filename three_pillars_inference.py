"""Frozen inference adapter. Feature code copied verbatim from original race_array up to label boundary."""
import json, sys
from pathlib import Path
import numpy as np
from market_formulas import geometry, base_probs, structural, cross_features, prediction
CONFIG=json.loads((Path(__file__).resolve().parent/"three_pillars_models.json").read_text())
def features_only(row,target):
    es=row["features"]["entries"];n=len(es);keys,maps=geometry(n)
    if target not in keys:return None
    p,odds=base_probs(row,keys);q=p[target];o=odds[target]
    if target.startswith("2waku"):
        # Frame features are averages over eligible ordered/unordered car pairs,
        # not a fictional single rider assigned to a frame.
        carmarket="2shatan" if target=="2wakutan" else "2shafuku"
        ck=keys[carmarket]
        x0=structural(row,np.asarray(ck)-1,carmarket=="2shatan")
        group={k:i for i,k in enumerate(keys[target])}
        i=np.array([group[(frame(a),frame(b)) if target=="2wakutan" else tuple(sorted((frame(a),frame(b))) )] for a,b in ck])
        denom=np.bincount(i,minlength=len(q))
        x=np.stack([np.bincount(i,weights=x0[:,j],minlength=len(q))/denom for j in range(x0.shape[1])],1)
    else:
        x=structural(row,np.asarray(keys[target])-1,target in ("2shatan","3rentan"))
    meta=row["features"]["race"];rt=meta["race_type"];g=meta["meeting_grade"]
    logq=np.clip(np.log(q*len(q))/3,-5,5)
    a3=float("チャレンジ" in rt);sc=float(all(str(e["class"]).startswith("S") for e in es))
    # Context-specific favorite/longshot effects; race-constant terms alone cancel.
    context=np.stack([logq,logq**2/3,logq*a3,logq*sc,logq*(n-7)/2,logq*float(g.startswith("G")),
                      logq*float("決勝" in rt),logq*float("予選" in rt),logq*x[:,19],x[:,0]*x[:,19]],1)
    cross,avail=cross_features(p,target,keys,maps)
    full=np.concatenate([context,x,cross],1).astype(np.float32)
    return dict(q=q.astype(np.float32)[None,:],lo=o[:,0].astype(np.float32)[None,:],hi=o[:,1].astype(np.float32)[None,:],x=full[None,:,:],avail=avail.astype(np.float32)[None,:])

def model_dict(spec):
    b=np.asarray(spec["coef"],dtype=np.float32)
    return {spec["formula"]:(b,spec["alpha"]) if spec["formula"]=="rulsif" else b}

def score(row):
    # No result labels are accepted by this inference interface.
    if "labels" in row:raise ValueError("outcomes forbidden in inference input")
    if row.get("price_phase") not in ("final","preclose"):raise ValueError("price phase required")
    n=len(row["features"]["entries"])
    keys,_=geometry(n)
    output=[]
    cache={}
    for spec in CONFIG["models"]:
        m=spec["market"]
        if m not in cache:cache[m]=features_only(row,m)
        g=cache[m];mass=3 if m=="wide" else 1
        p=prediction(spec["formula"],g,model_dict(spec),m)[0]*mass
        if not np.isfinite(p).all() or np.any(p>1+1e-5) or not np.isclose(p.sum(),mass,atol=1e-5):raise ValueError("invalid prediction")
        ev=p*g["lo"][0];mask=ev>=spec["threshold"]
        tickets=[{"selection":"-".join(map(str,k)),"market_probability":float(g["q"][0,i]*mass),"model_probability":float(p[i]),"odds_min":float(g["lo"][0,i]),"odds_max":float(g["hi"][0,i]),"expected_return_proxy":float(ev[i])} for i,k in enumerate(keys[m]) if mask[i]]
        output.append({"id":spec["id"],"market":m,"threshold":spec["threshold"],"price_phase":row["price_phase"],"tickets":tickets})
    return {"model_version":CONFIG["version"],"race_id":row["race_id"],"pillars":output}

if __name__=="__main__":
    try:print(json.dumps(score(json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
    except Exception as e:print(json.dumps({"status":"unavailable","error":str(e)},ensure_ascii=False));sys.exit(2)
