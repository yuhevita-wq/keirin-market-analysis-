import csv,gzip,io,json,re,unicodedata,zipfile
from pathlib import Path
from collections import defaultdict,Counter
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
D=ROOT/"data"; B=ROOT/"results/first_place_capture_v1"; O=ROOT/"results/first_place_odds_audit_v1"; O.mkdir(parents=True,exist_ok=True)
P=pd.read_csv(B/"holdout_predictions.csv.gz",dtype={"race_id":str})
assert len(P)==8458*8 and not P.duplicated(["target_coverage","race_id"]).any()
ids=set(P.race_id); outcomes=defaultdict(lambda:defaultdict(set))
with gzip.open(D/"rider_condition_2025_202610_full/rider_races_2026.csv.gz","rt",encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r["race_id"] in ids and r["finish_position"] in ("1","2","3"):
            outcomes[r["race_id"]][int(r["finish_position"])].add(int(r["car_no"]))
assert len(outcomes)==len(ids) and all(len(x[1])==1 for x in outcomes.values())
for r in P.itertuples(): assert int(r.car in outcomes[r.race_id][1])==r.winner_hit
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
def summarize(x,typ,table):
    y=x.merge(table[table.ticket==typ],on="race_id",how="inner",validate="one_to_one")
    a=y.odds.to_numpy()
    out={"races":len(x),"matched":len(y),"missing":len(x)-len(y),"coverage":len(y)/len(x) if len(x) else None}
    if len(a):
        out.update({"mean":float(a.mean()),"median":float(np.median(a)),"p10":float(np.quantile(a,.1)),"p25":float(np.quantile(a,.25)),"p75":float(np.quantile(a,.75)),"p90":float(np.quantile(a,.9)),"min":float(a.min()),"max":float(a.max()),"bands":{}})
        bounds=[0,2,3,5,10,20,30,50,100,200,500,float("inf")]
        for lo,hi in zip(bounds,bounds[1:]):
            k=f"{lo:g}-{hi:g}";v=int(((a>=lo)&(a<hi)).sum());out["bands"][k]={"n":v,"share":v/len(a)}
    return out
def report(table,label):
    report={"source":label,"odds_definition":"published winning payout per 100 yen; not pre-race quotes; no payout imputation","audit":dict(rejected),"source_csv_files":len(set(paths)),"groups":{}}
    for c,g in P.groupby("target_coverage"):
        groups={"selected":g[g.selected],"hit":g[g.selected & (g.winner_hit==1)],"miss":g[g.selected & (g.winner_hit==0)],"not_selected":g[~g.selected]}
        report["groups"][str(c)]={"method":g.method.iloc[0],"tickets":{t:{k:summarize(x,t,table) for k,x in groups.items()} for t in types}}
    (O/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    table.to_csv(O/"matched_payouts.csv.gz",index=False,compression="gzip")
    print(json.dumps({c:{t:{k:{z:v.get(z) for z in ("races","matched","median","mean","p25","p75")} for k,v in group.items()} for t,group in val["tickets"].items()} for c,val in report["groups"].items()},ensure_ascii=False),flush=True)
table=extract()
report(table,"archived published payouts only; missing races explicitly reported")
