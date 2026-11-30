"""Race-only ML gate; never generates or edits LaboQ tickets.
Input JSONL: one record per race, frozen source SHA, pre-race features and
official returns for every original bundle. See --help. No simulated substitutes.
"""
import argparse, hashlib, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.dummy import DummyRegressor

NUM = [
 "field_size","line_count","largest_line_size","singleton_count",
 "score_mean","score_std","score_gap_top2","score_gap_top3",
 "rider_top3_mean","rider_top3_std","rider_top3_gap_top2",
 "line_score_gap","line_strength_std","b_rate_std","s_rate_std",
 "market_entropy","market_top_share","market_top2_gap",
 "market_line_concentration","bank_length","race_number","meeting_day",
]
CAT = ["venue","race_class","race_type","line_pattern"]
POOLS = ["wide","quinella","exacta","trio","trifecta"]
BUNDLE_NUM = ["ticket_count","stake","synthetic_odds","min_odds","max_odds",
 "mean_odds","estimated_hit_probability","market_probability_mass",
 "axis_count","line_count_covered","rider_count_covered"]
NUM += [f"{p}_{k}" for p in POOLS for k in BUNDLE_NUM]
def load(path, sha):
 rows=[]; seen=set()
 if not re.fullmatch(r"[0-9a-f]{40}",sha): raise ValueError("require exact source commit SHA")
 for line in Path(path).open(encoding="utf-8"):
  if not line.strip(): continue
  r=json.loads(line)
  assert r["source_sha"]==sha, "mixed source versions"
  assert r["race_id"] not in seen, "duplicate race"
  seen.add(r["race_id"])
  cutoff=pd.Timestamp(r["cutoff_at"])
  snapshot=pd.Timestamp(r["snapshot_at"])
  result=pd.Timestamp(r["result_at"])
  assert all(t.tzinfo is not None for t in [cutoff,snapshot,result]), "timezone required"
  assert snapshot<cutoff<result, "invalid chronology"
  assert r["feature_provenance"]=="pre_cutoff", "pre-cutoff provenance required"
  f=r["features"]
  assert not (set(f)-set(NUM)-set(CAT)), "unapproved feature names"
  row={k:f.get(k) for k in NUM+CAT}
  for k in NUM:
   v=row[k]
   assert v is None or (isinstance(v,(int,float)) and math.isfinite(v)), k
  for k in CAT:
   assert row[k] is None or isinstance(row[k],str), k
  bundles=r["bundles"]
  assert set(bundles)==set(POOLS), "all five pools required, empty bundles explicit"
  stake=pay=0
  for p,b in bundles.items():
   assert isinstance(b["tickets"],list)
   tickets=b["tickets"]
   keys=[str(t["key"]) for t in tickets]
   assert len(keys)==len(set(keys)), "duplicate ticket"
   assert all(isinstance(t["stake"],int) and t["stake"]>0 for t in tickets)
   s=sum(t["stake"] for t in tickets); y=b["official_return"]
   assert isinstance(y,int) and y>=0 and (s>0 or y==0)
   row[p+"_ticket_count"]=len(tickets);row[p+"_stake"]=s
   row[p+"_return"]=y
   stake+=s;pay+=y
  row.update(race_id=r["race_id"],date=cutoff.tz_convert("Asia/Tokyo").strftime("%Y-%m-%d"),
             stake=stake,payout=pay)
  rows.append(row)
 d=pd.DataFrame(rows)
 assert len(d)>0,"empty ledger"
 d=d.sort_values(["date","race_id"]).reset_index(drop=True)
 return d

def stats(d, buy):
 x=d.loc[buy];s=float(x.stake.sum());p=float(x.payout.sum())
 return dict(races=len(x),available=len(d),stake=s,payout=p,profit=p-s,
  roi=100*p/s if s else None,hit_rate=float((x.payout>0).mean()) if len(x) else None,
  largest_payout_removed_profit=p-s-float(x.payout.max()) if len(x) else 0)

def model(name, features):
 nums=[k for k in NUM if k in features];cats=[k for k in CAT if k in features]
 pre=ColumnTransformer([("num",SimpleImputer(strategy="constant",fill_value=-999),nums),
 ("cat",make_pipeline(SimpleImputer(strategy="constant",fill_value="missing"),
 OneHotEncoder(handle_unknown="ignore",sparse_output=False)),cats)])
 est={"hist":HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,
 min_samples_leaf=40,l2_regularization=10,random_state=42),
 "rf":RandomForestRegressor(n_estimators=150,max_depth=6,min_samples_leaf=40,
 n_jobs=2,random_state=42),"mean":DummyRegressor()}[name]
 return make_pipeline(pre,est)
def fit(m,d,features):
 x=d[features].copy()
 for k in CAT:
  if k in features:x[k]=x[k].fillna("missing")
 m.fit(x,(d.payout-d.stake)/d.stake,**{m.steps[-1][0]+"__sample_weight":d.stake.to_numpy()})
 return m
def pred(m,d,features):
 x=d[features].copy()
 for k in CAT:
  if k in features:x[k]=x[k].fillna("missing")
 return m.predict(x)
def evaluate(d):
 d=d[d.stake>0].copy()
 d["month"]=d.date.str[:7]
 features=[k for k in NUM+CAT if d[k].notna().any()]
 assert len(features)>0
 months=sorted(d.month.unique())
 selections=[]; reports=[]
 for i in range(8,len(months)):
  month=months[i]; val_months=months[i-2:i]
  tr=d[d.month<val_months[0]]
  va=d[d.month.isin(val_months)]
  te=d[d.month==month]
  if len(tr)<500 or len(va)<100: continue
  # Model choice and thresholds only use earlier months. Zero purchases is a valid baseline.
  best=(0,None,None)
  for name in ["mean","hist","rf"]:
   m=fit(model(name,features),tr,features)
   score=pred(m,va,features)
   thresholds=np.unique(np.r_[0.,np.quantile(score,np.linspace(0,1,21))])
   for t in thresholds:
    mask=score>=t
    v=stats(va,mask)
    # objective is total net profit; avoid selecting a threshold on one outlier
    if v["races"]>=20 and v["largest_payout_removed_profit"]>0 and v["profit"]>best[0]:
     best=(v["profit"],name,float(t))
  if best[1] is None:
   buy=np.zeros(len(te),dtype=bool); score=np.full(len(te),np.nan)
  else:
   # Keep validation-calibrated model fixed for this test month.
   m=fit(model(best[1],features),tr,features);score=pred(m,te,features)
   buy=score>=best[2]
  report={"month":month,"train_races":len(tr),"validation_races":len(va),
   "validation_months":val_months,"selected_model":best[1],"threshold":best[2],
   "validation_profit":best[0],"all_buy":stats(te,np.ones(len(te),dtype=bool)),
   "gate":stats(te,buy)}
  reports.append(report)
  out=te[["race_id","date","stake","payout"]+[p+"_stake" for p in POOLS]+[p+"_return" for p in POOLS]].copy()
  out["buy"]=buy;out["score"]=score;selections.append(out)
 assert selections,"not enough chronologically ordered data"
 z=pd.concat(selections,ignore_index=True)
 combined={"all_buy":stats(z,np.ones(len(z),dtype=bool)),"gate":stats(z,z.buy),
           "no_buy":stats(z,np.zeros(len(z),dtype=bool))}
 combined["pool_diagnostics"]={}
 for p in POOLS:
  y=z.copy();y["stake"]=y[p+"_stake"];y["payout"]=y[p+"_return"]
  y=y[y.stake>0]
  combined["pool_diagnostics"][p]={"all_buy":stats(y,np.ones(len(y),dtype=bool)),
   "gate":stats(y,y.buy)}
 return reports,combined,z
def main():
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument("--ledger",required=True)
 a.add_argument("--source-sha",required=True)
 a.add_argument("--output",default="laboq-gate-output")
 args=a.parse_args()
 d=load(args.ledger,args.source_sha)
 reports,combined,z=evaluate(d)
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 z.to_csv(out/"race_decisions.csv",index=False)
 summary={"status":"historical_walk_forward_not_live_proof","source_sha":args.source_sha,
 "ledger_sha256":hashlib.sha256(Path(args.ledger).read_bytes()).hexdigest(),
 "input_races":len(d),"excluded_empty_races":int((d.stake==0).sum()),
 "monthly":reports,"combined":combined}
 (out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False))
 print(json.dumps(combined,indent=2))
if __name__=="__main__":main()
