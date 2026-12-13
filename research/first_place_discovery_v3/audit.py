import csv,gzip,io,json,re,unicodedata,zipfile
from pathlib import Path
from collections import defaultdict,Counter
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/"data"; B=ROOT/"results/first_place_discovery_v3"; O=B; O.mkdir(parents=True,exist_ok=True)
U=pd.read_csv(B/"race_universe.csv.gz",dtype={"race_id":str})
U=U[U.date>="2026-04-01"]
ids=set(U.race_id); outcomes=defaultdict(lambda:defaultdict(set))
with gzip.open(D/"rider_condition_2025_202610_full/rider_races_2026.csv.gz","rt",encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r["race_id"] in ids and r["finish_position"] in ("1","2","3"):
            outcomes[r["race_id"]][int(r["finish_position"])].add(int(r["car_no"]))
assert len(outcomes)==len(ids) and all(len(x[1])==1 for x in outcomes.values())
def norm(v):return unicodedata.normalize("NFKC",str(v or "")).strip()
types={"exacta":2,"trifecta":3}
found=defaultdict(lambda:defaultdict(set)); rejected=Counter(); paths=[]
def consume(rows,source):
    for r in rows:
        rid=norm(r.get("race_id")); typ=norm(r.get("bet_code"))
        if typ not in types:typ={"2車単":"exacta","3連単":"trifecta"}.get(norm(r.get("ticket_type")),"")
        if rid not in ids or typ not in types or norm(r.get("status")).lower() not in ("paid",""):continue
        n=types[typ]; combo=tuple(map(int,re.findall(r"[1-9]",norm(r.get("combination")))))
        try: amt=int(norm(r.get("payout_yen")).replace(",",""))
        except ValueError:rejected["invalid_payout"]+=1;continue
        if len(combo)!=n or len(set(combo))!=n or amt<=0:rejected["invalid_combo_or_amount"]+=1;continue
        if any(c not in outcomes[rid][i+1] for i,c in enumerate(combo)):
            rejected["outcome_mismatch"]+=1;continue
        found[(rid,typ)][combo].add(amt)
for pat in ("2026_h1/**/payouts.csv","2026_future_block1/**/payouts.csv","a_class_12/2026*/payouts.csv","a3_challenge/2026*/payouts.csv","rider_condition_2026_backfill/**/payouts.csv","rider_condition_gap_2026/**/payouts.csv","g3/**/payouts.csv"):
    paths+=list(D.glob(pat))
for p in sorted(set(paths)):
    with p.open(encoding="utf-8-sig") as f:consume(csv.DictReader(f),str(p))
for p in sorted(D.glob("grade_races/**/*.zip")):
    if "2026" not in str(p):continue
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if n.rsplit("/",1)[-1]=="payouts.csv":
                with z.open(n) as b,io.TextIOWrapper(b,encoding="utf-8-sig") as f:consume(csv.DictReader(f),str(p))
def extract():
    data=[]
    for rid in sorted(ids):
        for typ in types:
            d=found.get((rid,typ),{})
            if any(len(v)!=1 for v in d.values()):rejected["conflicting_amount_race_ticket"]+=1;continue
            if not d:continue
            if len(d)>1:rejected["multiple_winning_combos"]+=1;continue
            combo,amounts=next(iter(d.items()))
            data.append({"race_id":rid,"ticket":typ,"odds":next(iter(amounts))/100,"combination":"-".join(map(str,combo))})
    return pd.DataFrame(data,columns=["race_id","ticket","odds","combination"])

# Actual result payouts only, loaded after the prediction file was finalized.
import hashlib
frozen=B/"frozen_predictions.csv.gz"
digest=hashlib.sha256(frozen.read_bytes()).hexdigest()
P=pd.read_csv(frozen,dtype={"race_id":str,"method":"category"},usecols=["method","race_id","date","car","y","stage","cls","grade"])
assert not P.duplicated(["method","race_id"]).any()
winner={k:next(iter(v[1])) for k,v in outcomes.items()}
assert (P.car.eq(P.race_id.map(winner)).astype(int)==P.y).all()
table=extract()
wide=table.pivot(index="race_id",columns="ticket",values="odds")
P=P.join(wide,on="race_id",validate="many_to_one")
U=U.join(wide,on="race_id",validate="one_to_one")
P["period"]=np.where(P.date<"2026-07-01","validation","test")
U["period"]=np.where(U.date<"2026-07-01","validation","test")
def metrics(g,den):
    n=len(g);hit=g[g.y==1];both=g.dropna(subset=["exacta","trifecta"]);bh=both[both.y==1]
    d={"selected":n,"universe":den,"coverage":n/den if den else None,"hits":len(hit),"capture":len(hit)/n if n else None,
       "both_matched":len(both),"both_hit":len(bh),"matched_capture":len(bh)/len(both) if len(both) else None}
    for t in types:
        a=hit[t].dropna()
        d.update({t+"_matched_hits":len(a),t+"_median":float(a.median()) if len(a) else None,
                  t+"_mean":float(a.mean()) if len(a) else None,
                  t+"_p25":float(a.quantile(.25)) if len(a) else None,
                  t+"_p75":float(a.quantile(.75)) if len(a) else None,
                  t+"_under5":float((a<5).mean()) if len(a) else None,
                  t+"_over30":float((a>=30).mean()) if len(a) else None,
                  t+"_paired_median":float(bh[t].median()) if len(bh) else None})
    return d
# Each subgroup is declared here by pre-race metadata, not by realized payout.
den=U.groupby("period").size().to_dict()
den_cls=U.groupby(["period","cls"]).size().to_dict()
den_stage=U.groupby(["period","stage"]).size().to_dict()
rows=[]
for (method,period),g in P.groupby(["method","period"],observed=True):
    rows.append({"method":str(method),"period":period,"cohort":"all",**metrics(g,den[period])})
    for c,x in g.groupby("cls"):
        rows.append({"method":str(method),"period":period,"cohort":"class:"+str(c),**metrics(x,den_cls.get((period,c),0))})
    for c,x in g.groupby("stage"):
        rows.append({"method":str(method),"period":period,"cohort":"stage:"+str(c),**metrics(x,den_stage.get((period,c),0))})
A=pd.DataFrame(rows)
A.to_csv(O/"all_method_results.csv.gz",index=False,compression="gzip")
# Compare capture rate, coverage, and both median payouts without imposing a payout cutoff
# or choosing a scalar tradeoff. Only validation can nominate the Pareto candidates.
def pareto(a):
    x=a[(a.both_hit>=50)&(a.both_matched>=100)].copy()
    fields=["capture","coverage","exacta_paired_median","trifecta_paired_median"]
    v=x[fields].to_numpy()
    keep=[]
    for i in range(len(v)):
        dominated=np.any(np.all(v>=v[i],axis=1)&np.any(v>v[i],axis=1))
        keep.append(not dominated)
    return x.loc[keep]
V=A[A.period=="validation"]; T=A[A.period=="test"]
picks=[]
for cohort,g in V.groupby("cohort"):
    p=pareto(g)
    for r in p.itertuples():
        picks.append({"cohort":cohort,"method":r.method})
chosen=pd.DataFrame(picks,columns=["cohort","method"]).drop_duplicates()
joined=chosen.merge(V,on=["cohort","method"]).merge(T,on=["cohort","method"],suffixes=("_validation","_test"),how="left")
joined.to_csv(O/"validation_pareto_holdout.csv.gz",index=False,compression="gzip")
# Compact reader-facing examples: highest capture at each preset coverage and highest paired payout
# on validation, not the best-looking test outcomes. Full tables retained for inspection.
short=[]
for cohort,g in V.groupby("cohort"):
    p=pareto(g)
    if p.empty:continue
    p=p.assign(target=p.method.str.split("/").str[-1])
    for target,z in p.groupby("target"):
        for criterion in ("capture","exacta_paired_median","trifecta_paired_median"):
            best=z.sort_values([criterion,"both_hit","method"],ascending=[False,False,True]).iloc[0]
            test=T[(T.cohort==cohort)&(T.method==best.method)]
            if test.empty:continue
            fields=["selected","universe","hits","capture","coverage","both_matched","both_hit","matched_capture",
                    "exacta_median","trifecta_median","exacta_mean","trifecta_mean","exacta_matched_hits","trifecta_matched_hits"]
            short.append({"cohort":cohort,"method":best.method,"criterion":criterion,
                 "validation":best[fields].to_dict(),"test":test.iloc[0][fields].to_dict()})
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
import math
summary={"prediction_sha256":digest,"payout_data":"archived published actual payouts, no odds used for model or race selection",
         "audit":dict(rejected),"universe":{k:{"races":len(g),"exacta":int(g.exacta.notna().sum()),"trifecta":int(g.trifecta.notna().sum())} for k,g in U.groupby("period")},
         "method_count":int(P.method.nunique()),"pareto_count":len(chosen),
         "criteria":"validation Pareto, at least 50 matched winners and 100 matched races; no fixed odds cutoff",
         "all_cohort_shortlist":[r for r in short if r["cohort"]=="all"],
         "subgroup_shortlist":[r for r in short if r["cohort"]!="all"]}
(O/"summary.json").write_text(json.dumps(clean(summary),ensure_ascii=False,indent=2,allow_nan=False))
table.to_csv(O/"matched_payouts.csv.gz",index=False,compression="gzip")
print("AUDIT COMPLETE",summary["method_count"],summary["universe"],"pareto",len(chosen),flush=True)
