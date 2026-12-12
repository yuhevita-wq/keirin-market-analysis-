"""Frozen consensus inference. No labels, fitting or stake adjustments."""
from collections import Counter
import numpy as np
from market_formulas import geometry,base_probs,project,cap
from three_pillars_inference import score as original_score
ID="wide_consensus"
VERSION="wide-consensus-v1"
THRESHOLD=1.
def shin_book(o,diag):
    # Identical arithmetic to fifteen_theories.py (raw Shin).
    r=1/np.sqrt(o[:,0]*o[:,1]);B=r.sum();a=r*r/B
    def normp(x):
        x=np.maximum(x,1e-12)
        return x/x.sum(axis=-1,keepdims=True)
    if B<=1+1e-10:
        diag["shin_nonoverround_fallbacks"]+=1;return normp(r)
    lo,hi=0.,1.-1e-10
    for _ in range(30):
        z=(lo+hi)/2
        p=2*a/(np.sqrt(z*z+4*(1-z)*a)+z)
        if p.sum()>1:lo=z
        else:hi=z
    if abs(p.sum()-1)>1e-5:
        diag["shin_no_root_fallbacks"]+=1;return normp(r)
    return normp(p)
def append_consensus(row,original):
    if "labels" in row:raise ValueError("outcomes forbidden in inference input")
    if row.get("price_phase") not in ("final","preclose"):raise ValueError("price phase required")
    if original["race_id"]!=row["race_id"]:raise ValueError("race mismatch")
    if any(p["id"]==ID for p in original["pillars"]):raise ValueError("duplicate consensus")
    cross=next(p for p in original["pillars"] if p["id"]=="cross_logit_wide")
    if cross["market"]!="wide" or cross["threshold"]!=THRESHOLD or cross["price_phase"]!=row["price_phase"]:
        raise ValueError("unexpected frozen cross model")
    keys,maps=geometry(len(row["features"]["entries"]))
    _,odds=base_probs(row,keys)
    diag=Counter()
    joint=shin_book(odds["3rentan"],diag)
    shin=cap(project(joint,"wide",keys,maps),"wide")*3
    if not np.isfinite(shin).all() or np.any(shin>1+1e-6) or not np.isclose(shin.sum(),3,atol=1e-6):
        raise ValueError("invalid Shin probability")
    sh_ev=shin*odds["wide"][:,0]
    by_key={"-".join(map(str,k)):i for i,k in enumerate(keys["wide"])}
    tickets=[]
    for t in cross["tickets"]:
        i=by_key[t["selection"]]
        if sh_ev[i]>=THRESHOLD:
            tickets.append({"selection":t["selection"],"market_probability":t["market_probability"],
                "odds_min":float(odds["wide"][i,0]),"odds_max":float(odds["wide"][i,1]),
                "cross_probability":t["model_probability"],"cross_expected_return_proxy":t["expected_return_proxy"],
                "shin_probability":float(shin[i]),"shin_expected_return_proxy":float(sh_ev[i])})
    agreement={"id":ID,"market":"wide","threshold":THRESHOLD,"price_phase":row["price_phase"],
      "method_version":VERSION,"tickets":tickets,"diagnostics":dict(diag)}
    # Original model output and version unchanged; no invented combined probability.
    return {**original,"consensus_version":VERSION,"pillars":[*original["pillars"],agreement]}
def score(row):
    return append_consensus(row,original_score(row))
