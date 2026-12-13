"""Final portfolio experiment: select rules on Jan-Jun 2026 only.
All race signals remain odds-free. Payouts are retrospective rule evaluation only.
No claim of a new independent holdout: Jul-Oct was previously examined.
"""
import sys,json,math,hashlib,itertools
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"first_place_mechanism_v4"))
from discover import frame,load,ROOT,ROLE_FILTERS
SOURCE=ROOT/"results/first_place_mechanism_v4"
OUT=ROOT/"results/first_place_final_v5";OUT.mkdir(parents=True,exist_ok=True)
FLOORS=(.30,.40,.50,.60,.70)
MID="2026-04-01";END="2026-07-01"
def sanitize(v):
    if isinstance(v,dict):return {str(k):sanitize(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [sanitize(x) for x in v]
    if isinstance(v,np.generic):return sanitize(v.item())
    if isinstance(v,float) and not math.isfinite(v):return None
    return v
def save(name,data):
    (OUT/name).write_text(json.dumps(sanitize(data),ensure_ascii=False,indent=2,allow_nan=False))
def stats(g,n):
    hit=g[g.y==1];both=g.dropna(subset=["exacta","trifecta"]);bh=both[both.y==1]
    out={"selected":len(g),"hits":len(hit),"capture":len(hit)/len(g) if len(g) else None,
         "coverage":len(g)/n if n else None,"both_matched":len(both),"both_hit":len(bh),
         "matched_capture":len(bh)/len(both) if len(both) else None}
    for t in ("exacta","trifecta"):
        a=hit[t].dropna()
        out[t+"_matched_hits"]=len(a)
        out[t+"_median"]=float(a.median()) if len(a) else None
        out[t+"_mean"]=float(a.mean()) if len(a) else None
        out[t+"_paired_median"]=float(bh[t].median()) if len(bh) else None
        out[t+"_under5"]=float((a<5).mean()) if len(a) else None
        out[t+"_over30"]=float((a>=30).mean()) if len(a) else None
    return out
def wilson(h,n):
    z=1.96
    if not n:return 0
    p=h/n
    return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
def matches(d,rules):
    # Reproduce the exact V4 singleton match, including family-specific role restriction.
    groups=defaultdict(list)
    for r in rules:
        groups[(r["family"],tuple(sorted(r["conditions"])))].append(r)
    records=[]
    for (family,fs),rr in groups.items():
        e=d[d.role.isin(ROLE_FILTERS[family])] if family in ROLE_FILTERS else d
        cols=list(dict.fromkeys(["race_id","date","car","y",*fs]))
        x=e.loc[(e[list(fs)]!="unknown").all(axis=1),cols]
        x=x.loc[~x.duplicated(["race_id",*fs],keep=False)]
        # "method" is also a pre-race feature (dominant winning style).
        # Never overwrite it with the rule identifier.
        spec=pd.DataFrame([{"rule_id":r["method"],**r["conditions"]} for r in rr])
        assert "rule_id" not in fs
        assert not spec.duplicated(list(fs)).any()
        z=x.merge(spec,on=list(fs),how="inner",validate="many_to_one")
        if len(z):records.append(z[["rule_id","race_id","date","car","y"]].rename(columns={"rule_id":"method"}))
    p=pd.concat(records,ignore_index=True) if records else pd.DataFrame(columns=["method","race_id","date","car","y"])
    assert set(p.method)<=set(r["method"] for r in rules)
    assert not p.duplicated(["method","race_id"]).any()
    return p
def rankpct(x):
    return x.rank(method="average",pct=True)
def candidate_screen(V):
    # Exhaustive V4 table is read, then reduce computational work with
    # validation-only Pareto and stratified rank screens. No test results used.
    V=V[(V.selected>=30)&(V.both_hit>=20)&(V.both_matched>=30)].copy()
    p=V[["capture","exacta_paired_median","trifecta_paired_median","both_hit"]].rank(pct=True)
    V["screen_score"]=p.min(axis=1)
    chosen=set()
    for fam,g in V.groupby("family"):
        for floor in FLOORS:
            x=g[g.capture>=floor]
            for key in ("screen_score","capture","exacta_paired_median","trifecta_paired_median","both_hit"):
                chosen.update(x.sort_values([key,"both_hit","method"],ascending=[False,False,True]).head(40).method)
    # Keep all eligible validation Pareto rules, not just the compact examples.
    par=pd.read_csv(SOURCE/"validation_pareto_holdout.csv.gz",usecols=["method"])
    chosen.update(par.method)
    return V[V.method.isin(chosen)].copy()
def self_test():
    # Two competing styles, two families, same race: each ID remains distinct.
    d=pd.DataFrame([
        {"race_id":"A","date":"2026-01-01","car":1,"y":1,"role":"lead","method":"escape","score_rank":"1"},
        {"race_id":"A","date":"2026-01-01","car":2,"y":0,"role":"lead","method":"sprint","score_rank":"2"},
        {"race_id":"B","date":"2026-01-02","car":1,"y":0,"role":"lead","method":"escape","score_rank":"1"},
        {"race_id":"B","date":"2026-01-02","car":2,"y":1,"role":"lead","method":"escape","score_rank":"2"}])
    rules=[
        {"method":"rule_escape","family":"lead_pressure","conditions":{"role":"lead","method":"escape"}},
        {"method":"rule_sprint","family":"lead_pressure","conditions":{"role":"lead","method":"sprint"}},
        {"method":"rule_rank","family":"different_strengths","conditions":{"role":"lead","score_rank":"1"}}]
    p=matches(d,rules)
    assert set(zip(p.method,p.race_id,p.car))=={("rule_escape","A",1),("rule_sprint","A",2),("rule_rank","A",1),("rule_rank","B",1)}
    print("SELF TEST PASSED: style / rule-ID separation and singleton matching",flush=True)

def main():
    self_test()
    results=pd.read_csv(SOURCE/"all_rule_results.csv.gz")
    V=results[results.period=="validation"].copy()
    del results
    rules=json.loads((SOURCE/"rulebook.json").read_text())
    lookup={r["method"]:r for r in rules}
    screen=candidate_screen(V)
    print("screened",len(screen),"of",len(V),flush=True)
    days,rawaudit=load()
    d,u=frame(days);u=u[u.date>="2026-01-01"].drop_duplicates("race_id")
    d=d[d.date>="2026-01-01"]
    val=d[d.date<END].copy()
    pay=pd.read_csv(SOURCE/"matched_payouts.csv.gz",dtype={"race_id":str})
    # Restrict payout table to validation race IDs before candidate choice.
    vpay=pay[pay.race_id.isin(set(val.race_id))].pivot(index="race_id",columns="ticket",values="odds")
    vpay=vpay.reindex(columns=["exacta","trifecta"])
    p=matches(val,[lookup[k] for k in screen.method])
    p=p.join(vpay,on="race_id",validate="many_to_one")
    # Verify exact agreement with original per-rule result counts before optimizing.
    check=p.groupby("method").y.agg(selected="size",hits="sum").reset_index()
    q=screen.merge(check,on="method",suffixes=("_v4","_replay"),validate="one_to_one")
    assert len(q)==len(screen)
    assert (q.selected_v4==q.selected_replay).all() and (q.hits_v4==q.hits_replay).all()
    n1=u[(u.date<MID)].race_id.nunique();n2=u[(u.date>=MID)&(u.date<END)].race_id.nunique()
    values=[];signatures={};identical=defaultdict(list)
    for key,g in p.groupby("method",sort=False):
        a=g[g.date<MID];b=g[g.date>=MID]
        ma=stats(a,n1);mb=stats(b,n2);m=stats(g,n1+n2)
        # Require temporal support, but do not require any odds threshold.
        if min(ma["selected"],mb["selected"])<15 or min(ma["both_hit"],mb["both_hit"])<8:continue
        if abs(ma["capture"]-mb["capture"])>.20:continue
        sig=frozenset(zip(g.race_id,g.car))
        digest=hashlib.sha256("\n".join(sorted(r+":"+str(c) for r,c in sig)).encode()).hexdigest()
        signatures[key]=sig;identical[digest].append(key)
        values.append({"method":key,"family":lookup[key]["family"],"signature":digest,
                       "worst_capture":min(ma["capture"],mb["capture"]),
                       "worst_wilson":min(wilson(ma["hits"],ma["selected"]),wilson(mb["hits"],mb["selected"])),
                       "worst_exacta":min(ma["exacta_paired_median"],mb["exacta_paired_median"]),
                       "worst_trifecta":min(ma["trifecta_paired_median"],mb["trifecta_paired_median"]),
                       "min_paired_hits":min(ma["both_hit"],mb["both_hit"]),
                       "q1_capture":ma["capture"],"q2_capture":mb["capture"],**m})
    C=pd.DataFrame(values)
    assert len(C)>0
    # Exact aliases contribute one vote in total, never one vote per family.
    C["complexity"]=C.method.map(lambda k:len(lookup[k]["conditions"]))
    C=C.sort_values(["complexity","method"]).drop_duplicates("signature").copy()
    C.to_csv(OUT/"stable_unique_rules.csv.gz",index=False,compression="gzip")
    alias={k:sorted(v) for k,v in identical.items() if len(v)>1}
    save("exact_aliases.json",alias)
    # Two predeclared ranking objectives, five capture floors, at most 3
    # independent representatives per family; exclude >=90% overlap in race/car
    # predictions, even if rule labels or family names differ.
    portfolios={};meta={}
    for floor in FLOORS:
        pool=C[C.worst_capture>=floor].copy()
        if pool.empty:continue
        pool["price_rank"]=np.minimum(rankpct(pool.worst_exacta),rankpct(pool.worst_trifecta))
        pool["precision_rank"]=rankpct(pool.worst_wilson)
        pool["support_rank"]=rankpct(pool.min_paired_hits)
        pool["balanced"]=pool[["price_rank","precision_rank","support_rank"]].min(axis=1)
        for objective in ("balanced","price_rank"):
            chosen=[];counts=Counter()
            for row in pool.sort_values([objective,"worst_wilson","min_paired_hits","method"],ascending=[False,False,False,True]).itertuples():
                if counts[row.family]>=3:continue
                sig=signatures[row.method]
                if any(len(sig&signatures[k])/len(sig|signatures[k])>=.90 for k in chosen):continue
                chosen.append(row.method);counts[row.family]+=1
            if not chosen:continue
            tag=f"{floor:.2f}/{objective}"
            portfolios[tag]=chosen
            meta[tag]={"rule_count":len(chosen),"family_counts":dict(counts),"capture_floor":floor,"ranking":objective}
    selected=sorted(set(itertools.chain.from_iterable(portfolios.values())))
    assert selected
    frozen={"candidate_rules_total":len(V),"screened_rules":len(screen),"stable_rules_before_alias_removal":len(values),
            "stable_unique_rules":len(C),"exact_alias_groups":len(alias),"portfolios":portfolios,"portfolio_meta":meta,
            "rules":[{**lookup[k],"validation":C[C.method==k].iloc[0].to_dict()} for k in selected],
            "selection_protocol":"Jan-Jun only; both quarters >=15 decisions and >=8 paired hits, capture difference <=20pp. Floors 30/40/50/60/70%; no price cutoff. Validation outcome payouts rank rules after predictions; runtime uses no odds.",
            "comparison_warning":"Jul-Oct has been viewed in previous studies; not a fresh independent holdout."}
    save("frozen_rule_selection.json",frozen)
    # Create predictions for the frozen portfolios without consulting test payouts or test outcomes.
    # y is not needed for decisions; it is joined separately in audit.
    allp=matches(d,[lookup[k] for k in selected]).drop(columns="y")
    assert not allp.duplicated(["method","race_id"]).any()
    allp.to_csv(OUT/"frozen_rule_predictions.csv.gz",index=False,compression="gzip")
    d[["race_id","car","y"]].to_csv(OUT/"outcomes.csv.gz",index=False,compression="gzip")
    u.to_csv(OUT/"universe.csv.gz",index=False,compression="gzip")
    print("FROZEN",len(selected),"rules",len(portfolios),"portfolios",len(allp),"decisions",flush=True)
if __name__=="__main__":main()
