import csv,gzip,io,json,re,unicodedata,zipfile
from pathlib import Path
from collections import defaultdict,Counter
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/"data"; B=ROOT/"results/first_place_mechanism_v4"; O=B; O.mkdir(parents=True,exist_ok=True)
U=pd.read_csv(B/"race_universe.csv.gz",dtype={"race_id":str})
U=U[U.date>="2026-01-01"]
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
winner={k:next(iter(v[1])) for k,v in outcomes.items()}
table=extract()
wide=table.pivot(index="race_id",columns="ticket",values="odds").reindex(columns=["exacta","trifecta"])
U=U.join(wide,on="race_id",validate="one_to_one")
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

# Rules are fixed before payouts are accessed. Outcome comparisons only.
den=U.groupby("period").size().to_dict()
rules=json.loads((B/"rulebook.json").read_text())
lookup={r["method"]:r for r in rules}
rows=[]
def process(p):
    assert not p.duplicated(["method","race_id"]).any()
    assert (p.car.eq(p.race_id.map(winner)).astype(int)==p.y).all()
    p=p.join(wide,on="race_id",validate="many_to_one")
    p["period"]=np.where(p.date<"2026-07-01","validation","test")
    for (method,period),g in p.groupby(["method","period"],sort=False):
        r=lookup[str(method)]
        rows.append({"method":str(method),"family":r["family"],"period":period,**metrics(g,den[period])})
carry=None
for p in pd.read_csv(frozen,dtype={"race_id":str,"method":str},chunksize=250000):
    if carry is not None:p=pd.concat([carry,p],ignore_index=True)
    end=p.method.iloc[-1]
    carry=p[p.method==end].copy()
    process(p[p.method!=end])
if carry is not None:process(carry)
A=pd.DataFrame(rows)
assert not A.duplicated(["method","period"]).any()
A.to_csv(O/"all_rule_results.csv.gz",index=False,compression="gzip")
V=A[A.period=="validation"].copy();T=A[A.period=="test"].copy()
# Prespecified minimum paired sample for comparing payout distributions.
V=V[(V.both_hit>=20)&(V.both_matched>=30)].copy()
fields=["capture","coverage","exacta_paired_median","trifecta_paired_median"]
def pareto(x):
    a=x[fields].to_numpy()
    # compare in blocks to avoid quadratic memory
    keep=np.ones(len(x),dtype=bool)
    for i in range(len(a)):
        keep[i]=not np.any(np.all(a>=a[i],axis=1)&np.any(a>a[i],axis=1))
    return x.iloc[np.flatnonzero(keep)]
short=[];candidates=[]
for fam,g in V.groupby("family"):
    p=pareto(g)
    candidates.extend(p.method.tolist())
    # No fixed price bands or weighted payoff; show several nondominated rules.
    # Coverage, capture, and the two price medians are separately reported.
    for criterion in fields:
        q=p.sort_values([criterion,"both_hit","method"],ascending=[False,False,True]).head(3)
        for method in q.method:short.append((fam,criterion,method))
J=V.merge(T,on=["method","family"],suffixes=("_validation","_test"),how="left")
J[J.method.isin(candidates)].to_csv(O/"validation_pareto_holdout.csv.gz",index=False,compression="gzip")
cols=["selected","universe","hits","capture","coverage","both_matched","both_hit","matched_capture","exacta_median","trifecta_median","exacta_mean","trifecta_mean","exacta_matched_hits","trifecta_matched_hits"]
vi=V.set_index("method");ti=T.set_index("method")
out=[]
for fam,criterion,key in short:
    if key not in ti.index:continue
    out.append({"family":fam,"criterion":criterion,**lookup[key],"validation":vi.loc[key,cols].to_dict(),"test":ti.loc[key,cols].to_dict()})
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
import math
summary={"prediction_sha256":digest,"payout_data":"published result payouts read after predictions frozen",
         "audit":dict(rejected),"rule_count":len(rules),"validation_eligible":len(V),
         "pareto_count":len(set(candidates)),
         "universe":{k:{"races":len(g),"exacta":int(g.exacta.notna().sum()),"trifecta":int(g.trifecta.notna().sum())} for k,g in U.groupby("period")},
         "family_counts":A[A.period=="test"].family.value_counts().to_dict(),
         "shortlist":out,"note":"Comparison period previously inspected in earlier research; not a brand-new independent holdout. No final rule adopted."}
(O/"summary.json").write_text(json.dumps(clean(summary),ensure_ascii=False,indent=2,allow_nan=False))
table.to_csv(O/"matched_payouts.csv.gz",index=False,compression="gzip")
print("AUDIT COMPLETE",summary["rule_count"],summary["universe"],"pareto",summary["pareto_count"],flush=True)
