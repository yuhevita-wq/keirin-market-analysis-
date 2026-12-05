"""V19 diagnostic only. Frozen condition196 as reference.
Paired component removal and actual feature-block refits on identical OOF inputs.
No target count, target ROI, production update, or holdout-based model selection.
"""
import argparse,json,time
from pathlib import Path
from collections import defaultdict
import importlib.util
import numpy as np
import joblib
P=Path(__file__).resolve().parents[1]/"finals_calibration_v18/train.py"
sp=importlib.util.spec_from_file_location("v18",P)
v18=importlib.util.module_from_spec(sp);sp.loader.exec_module(v18)
v17=v18.v17
OUT=Path("ablation_output")
POLICY=("consensus","conditional:0.03","q99")
BLOCKS={
 "inherited":(0,113), "v17_derived":(113,190),
 "component_forecasts":(190,213), "forecast_summary":(213,228),
 "branch_context":(228,256), "race_context":(256,265)}
GK=["q99:"+str(r) for r in v17.REGS]+["tree:q99:7","tree:q99:15"]
DK=[f"{k}:q99:{r}" for k in ("direct","factor") for r in v17.REGS]+["tree:q99:7","tree:q99:15"]
VARIANTS=["original","without_factor_side","without_direct_side","without_prefix_correction","without_third_correction"]+["without_payout_"+k for k in GK]+["without_direct_"+k for k in DK]+["without_payout_trees","without_payout_linear","without_direct_trees","without_direct_linear","without_direct_offset","without_factor_offset","no_minimum_DIAGNOSTIC"]
def dump(p,x):v17.dump(p,x)
def prepare():
 c0,c1,c2,h,manifest,meta=v18.prepare()
 # Preserve the exact out-of-time inputs and all labels for diagnostics.
 # Never load a holdout outcome into any training fold.
 assert [len(z) for z in (c0,c1,c2,h)]==[106,125,325,324]
 for a,b in zip((c0,c1,c2),(c1,c2,h)):
  assert max(r["date"] for r in a)<min(r["date"] for r in b)
 assert all(r["X"].shape[1]==265 for f in (c0,c1,c2,h) for r in f)
 Path("ablation_prepared").mkdir(exist_ok=True)
 joblib.dump((c0,c1,c2,h,manifest,meta),"ablation_prepared/folds.joblib",compress=3)
 print("PREPARED",list(map(len,(c0,c1,c2,h))),flush=True)
def mask(rows,name):
 lo,hi=BLOCKS[name]
 out=[]
 for r in rows:
  X=np.delete(r["X"],np.s_[lo:hi],axis=1)
  GX,GP=v18.group_features(X,r["p"],r["groups"])
  assert np.allclose(GP,r["GP"])
  out.append({**r,"X":X,"GX":GX,"GP":GP})
 return out
def fit_baseline(c0,c1,c2,h):
 m0,i0=v18.fit(c0);m1,i1=v18.fit(c0+c1)
 z=joblib.load("v18/model.joblib")
 assert tuple(v18.specs()[196])==POLICY
 assert any(x["id"]==196 and tuple(x["spec"])==POLICY for x in z["frontier"])
 return [m0,m1,z["model"]],[i0,i1,{"frozen":True}]
def value(r,pred,m,variant):
 p,g,d=pred
 prob=p["conditional:0.03"]
 factor=prob*g["learned:q99"];direct=d["learned:q99"]
 assert np.allclose(g["learned:q99"],np.median(np.stack([g[k] for k in GK]),axis=0))
 assert np.allclose(d["learned:q99"],np.median(np.stack([d[k] for k in DK]),axis=0))
 if variant=="without_factor_side":return direct,prob
 if variant=="without_direct_side":return factor,prob
 if variant in ("without_prefix_correction","without_third_correction"):
  prefix=r["GP"] if variant=="without_prefix_correction" else v17.soft(v17.log(r["GP"])+v17.choice_delta(m["choice"]["prefix"],r["GX"],.03))
  z=v17.log(r["p"])
  if variant!="without_third_correction":z=z+v17.choice_delta(m["choice"]["third"],r["X"],.03)
  q=np.zeros(r["n"])
  for mass,ix in zip(prefix,r["groups"]):q[ix]=mass*v17.soft(z[ix])
  prob=v17.norm(q);factor=prob*g["learned:q99"]
 elif variant.startswith("without_payout_"):
  k=variant[len("without_payout_"):]
  keys=[x for x in GK if (not x.startswith("tree:") if k=="trees" else x.startswith("tree:") if k=="linear" else x!=k)]
  factor=prob*np.median(np.stack([g[x] for x in keys]),axis=0)
 elif variant.startswith("without_direct_"):
  k=variant[len("without_direct_"):]
  keys=[x for x in DK if (not x.startswith("tree:") if k=="trees" else x.startswith("tree:") if k=="linear" else not x.startswith("direct:") if k=="offset" else x!=k)]
  direct=np.median(np.stack([d[x] for x in keys]),axis=0)
 elif variant=="without_factor_offset":
  direct=np.median(np.stack([d[x] for x in DK if not x.startswith("factor:")]),axis=0)
 elif variant not in ("original","no_minimum_DIAGNOSTIC"):raise ValueError(variant)
 return np.minimum(factor,direct),prob
def rows_for(rows,preds,m,variant):
 out=[]
 for r,pr in zip(rows,preds):
  g,p=value(r,pr,m,variant)
  ids,forced=v17.select(g)
  natural=np.flatnonzero(g>v17.NET_COST)
  # All deployed candidates retain the >=2/all-finals rule. This diagnostic
  # alone examines the cost of forced minimum, including zero selections.
  if variant=="no_minimum_DIAGNOSTIC":ids=natural;forced=0
  hit=bool(r["winner"] in ids);pay=float(r["payout"]*100 if hit else 0.)
  out.append({"rid":r["rid"],"date":r["date"],"group":r["group"],"k":int(len(ids)),
   "hit":hit,"stake":100*len(ids),"payout":pay,"profit":pay-95*len(ids),"forced":int(forced),
   "tickets":[list(r["cs"][i]) for i in ids],"ids":list(map(int,ids)),
   "natural_count":len(natural),"winner":r["winner"],"winner_payout":float(r["payout"]*100),
   "nll":float(-np.log(max(p[r["winner"]],1e-14))),
   "winner_factor":float(pr[0]["conditional:0.03"][r["winner"]]*pr[1]["learned:q99"][r["winner"]]),
   "winner_direct":float(pr[2]["learned:q99"][r["winner"]])})
 return out
def metrics(rr):
 n=len(rr);st=sum(x["stake"] for x in rr);pay=sum(x["payout"] for x in rr);net=sum(x["profit"] for x in rr)
 day=defaultdict(float)
 for x in rr:day[x["date"]]+=x["profit"]
 c=np.r_[0,np.cumsum([day[k] for k in sorted(day)])]
 return {"races":n,"hits":sum(x["hit"] for x in rr),"hit_rate":sum(x["hit"] for x in rr)/n,
 "count":st/100/n,"stake":st,"payout":pay,"profit":net,"roi":100*(pay/st+.05) if st else None,
 "no_largest":net-max(x["payout"] for x in rr),"no_best_day":net-max(0,max(day.values())),
 "drawdown":float(np.max(np.maximum.accumulate(c)-c)),"forced_races":sum(x["forced"]>0 for x in rr),
 "forced_tickets":sum(x["forced"] for x in rr),"nll":float(np.mean([x["nll"] for x in rr]))}
def compare(rr,base):
 assert [x["rid"] for x in rr]==[x["rid"] for x in base]
 add=rem=0;an=rn=0.;new=lost=changed=0;days=defaultdict(float)
 for x,y in zip(rr,base):
  a=set(x["ids"]);b=set(y["ids"]);ad=a-b;re=b-a;w=x["winner"]
  add+=len(ad);rem+=len(re);an+=(x["winner_payout"] if w in ad else 0)-95*len(ad)
  rn+=(x["winner_payout"] if w in re else 0)-95*len(re)
  new+=x["hit"] and not y["hit"];lost+=y["hit"] and not x["hit"];changed+=a!=b
  days[x["date"]]+=x["profit"]-y["profit"]
 delta=sum(days.values());assert abs(delta-(an-rn))<1e-5
 return {"profit_delta":delta,"delta_without_best_gain_day":delta-max(0,max(days.values())),
 "added_count":add,"removed_count":rem,"added_net":an,"removed_net":rn,"new_hits":new,"lost_hits":lost,"changed_races":changed}
def bands(rr,base):
 # Descriptive cohorts based ONLY on baseline count. Not selection rules.
 out={}
 for lo,hi in ((2,4),(5,7),(8,10),(11,15),(16,999)):
  ii=[i for i,x in enumerate(base) if lo<=x["k"]<=hi]
  if ii:
   x=[rr[i] for i in ii];y=[base[i] for i in ii]
   out[f"{lo}-{hi}"]={"baseline":metrics(y),"variant":metrics(x),"paired":compare(x,y)}
 return out
def baseline_failures(rr):
 d=defaultdict(lambda:{"races":0,"hits":0,"missed_factor":0,"missed_direct":0,"missed_both":0,"missed_both_positive":0,"forced":0})
 for x in rr:
  k=x["k"];key="2-4" if k<=4 else "5-7" if k<=7 else "8-10" if k<=10 else "11-15" if k<=15 else "16+"
  z=d[key];z["races"]+=1;z["hits"]+=x["hit"];z["forced"]+=x["forced"]>0
  if not x["hit"]:
   f=x["winner_factor"]>v17.NET_COST;g=x["winner_direct"]>v17.NET_COST
   z["missed_factor"]+=not f and g;z["missed_direct"]+=f and not g;z["missed_both"]+=not f and not g;z["missed_both_positive"]+=f and g
 return dict(d)
def audit(name):
 c0,c1,c2,h,manifest,meta=joblib.load("ablation_prepared/folds.joblib")
 mm,info=fit_baseline(c0,c1,c2,h)
 folds=[c1,c2,h];pp=[v18.infer(r,m) for r,m in zip(folds,mm)]
 base=[rows_for(r,p,m,"original") for r,p,m in zip(folds,pp,mm)]
 # Check original holdout against exact original stored ticket sets.
 expected=json.loads(Path("v18/holdout_policy196.json").read_text())
 assert len(base[2])==len(expected)==324
 assert all(x["rid"]==y["rid"] and set(map(tuple,x["tickets"]))==set(map(tuple,y["tickets"])) for x,y in zip(base[2],expected))
 assert metrics(base[2])["stake"]==258300 and metrics(base[2])["hits"]==41
 out={"name":name,"manifest":manifest,"v18_hash":v18.sha(Path("v18/model.joblib")),"baseline":[metrics(r) for r in base],
  "baseline_failures":[baseline_failures(r) for r in base],"baseline_fits":info,"results":{}}
 if name=="components":
  variants={x:[rows_for(r,p,m,x) for r,p,m in zip(folds,pp,mm)] for x in VARIANTS}
 else:
  assert name in BLOCKS
  del pp,mm
  a,b,c,t=[mask(r,name) for r in (c0,c1,c2,h)]
  x0,i0=v18.fit(a);x1,i1=v18.fit(a+b);x2,i2=v18.fit(a+b+c)
  out["feature_columns_removed"]=BLOCKS[name];out["refits"]=[i0,i1,i2]
  q=[b,c,t];models=[x0,x1,x2];pred=[v18.infer(r,m) for r,m in zip(q,models)]
  variants={name:[rows_for(r,p,m,"original") for r,p,m in zip(q,pred,models)]}
 for key,rs in variants.items():
  m=[metrics(r) for r in rs];d=[compare(r,b) for r,b in zip(rs,base)]
  # Positive paired profit on both development periods, and not dependent
  # on the best single improvement day. Not a new purchase threshold.
  evidence=all(x["profit_delta"]>0 and x["delta_without_best_gain_day"]>=0 for x in d[:2])
  q={"metrics":m,"paired":d,"development_support":evidence,"holdout_cohorts":bands(rs[2],base[2])}
  out["results"][key]=q
  print("ABLATION",key,v17.json_text({"metrics":m,"paired":d,"development_support":evidence}),flush=True)
  safe_key=key.replace(":","_")
  dump(OUT/f"{name}_{safe_key}_rows.json",rs[2])
 dump(OUT/f"{name}.json",out)
 print("BASELINE_FAILURES",v17.json_text(out["baseline_failures"]),flush=True)
 print("DONE",name,len(variants),flush=True)
def combine():
 root=Path("all_ablation");reports={}
 for name in ["components",*BLOCKS]:
  p=list(root.rglob(name+".json"));assert len(p)==1,(name,p)
  reports[name]=json.loads(p[0].read_text())
 result={}
 for name,x in reports.items():
  for key,y in x["results"].items():
   result[key]={k:y[k] for k in ("metrics","paired","development_support")}
 # No holdout champion, no production decision. Development support and
 # holdout outcomes remain separate. Diagnostic forced-min removal ineligible.
 eligible=[k for k,x in result.items() if k!="no_minimum_DIAGNOSTIC" and k!="original" and x["development_support"]]
 dump(OUT/"summary.json",{"baseline":reports["components"]["baseline"],"baseline_failures":reports["components"]["baseline_failures"],
  "development_supported_removals":eligible,"results":result,
  "limitations":["Feature blocks are removed only at V18 meta layer; upstream use of related information remains. This is not proof a variable is globally useless.",
  "Individual component omissions change ensemble medians and may change selections, not necessarily causal effects of data.",
  "No minimum diagnostic is not an eligible policy. Other variants retain >=2/all finals.",
  "324 historical holdout reused, no new independent period; no deployment or model adoption."]})
 print("SUMMARY",v17.json_text({"development_supported_removals":eligible,"results":result}),flush=True)
def selftest():
 a={"rid":"x","date":"2026-01-01","group":"test","k":2,"hit":False,"stake":200,"payout":0.,"profit":-190.,"forced":0,"ids":[0,1],"winner":2,"winner_payout":1000.,"nll":2.,"winner_factor":.5,"winner_direct":1.2}
 b={**a,"ids":[1,2],"hit":True,"payout":1000.,"profit":810.}
 assert compare([b],[a])["profit_delta"]==1000
 assert compare([b],[a])["added_net"]==905 and compare([b],[a])["removed_net"]==-95
 assert baseline_failures([a])["2-4"]["missed_factor"]==1
 assert sum(hi-lo for lo,hi in BLOCKS.values())==265
 assert len(set(VARIANTS))==len(VARIANTS)
 print("V19 PAIRED DIAGNOSTIC SELFTEST PASSED",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--prepare",action="store_true");p.add_argument("--audit");p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.prepare:prepare()
 elif a.combine:combine()
 else:audit(a.audit)
