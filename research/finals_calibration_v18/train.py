"""V18: out-of-time second-layer calibration of V17 marginal values.
No count grid, hit/ROI target, point cap, or change to V11/V17.
Research only. Actual payout labels never passed to inference.
Calibrate using cross-fitted V17 predictions; independently evaluate
flat/conditional probability, conditional payout, direct gross and
nonlinear alternatives. The 95-yen net cost is inherited, not tuned.
"""
import argparse,itertools,math,time,warnings,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
import importlib.util
P=Path(__file__).resolve().parents[1]/"finals_marginal_v17/train.py"
sp=importlib.util.spec_from_file_location("marginal_v17",P)
v17=importlib.util.module_from_spec(sp);sp.loader.exec_module(v17)
OUT=Path("calibration_output")
SEED=1812
REGS=v17.REGS
CAPS=v17.CAPS
COST=v17.NET_COST
def dump(p,x):v17.dump(p,x)
def norm(p):return v17.norm(p)
def log(p):return v17.log(p)
def soft(p):return v17.soft(p)
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def finite(x):return v17.finite(x)
def group_features(X,p,groups):
 gx=[];gp=[]
 with warnings.catch_warnings():
  warnings.simplefilter("ignore",RuntimeWarning)
  for ix in groups:
   w=p[ix]/p[ix].sum();a=X[ix];ok=np.isfinite(a);den=(w[:,None]*ok).sum(axis=0)
   mean=np.divide((w[:,None]*np.where(ok,a,0.)).sum(axis=0),den,out=np.full(X.shape[1],np.nan),where=den>0)
   gx.append(np.r_[len(ix),mean,np.nanmax(a,axis=0)]);gp.append(p[ix].sum())
 return finite(gx),norm(gp)
def calibration_input(r,pred):
 # Model ensemble is specified without looking at V17's chosen policy
 # or final performance. All component forecasts enter the meta features.
 pp,gg,dd=pred
 ps=np.stack(list(pp.values()));gs=np.stack(list(gg.values()));ds=np.stack(list(dd.values()))
 p=norm(ps.mean(axis=0));g=np.maximum(np.median(gs,axis=0),1.);d=np.maximum(np.median(ds,axis=0),1e-12)
 ev=p*g
 # Probability, conditional payout and direct value disagreement.
 # Cross-fitted predicted value bins are not purchase thresholds.
 blocks=[r["X"],log(ps.T),log(gs.T),log(ds.T),
  log(p),log(g),log(d),log(ev),log(ev/d),ps.std(axis=0)/np.maximum(p,1e-14),
  gs.std(axis=0)/g,ds.std(axis=0)/d,log(np.max(ps,axis=0)/np.maximum(np.min(ps,axis=0),1e-14)),
  log(np.max(gs,axis=0)/np.maximum(np.min(gs,axis=0),1e-14)),
  log(np.maximum(np.max(ds,axis=0),1e-14)/np.maximum(np.min(ds,axis=0),1e-14)),
  v17.ranks(p),v17.ranks(g),v17.ranks(d),v17.ranks(ev)]
 # Overconfidence may depend on crowded high-value candidates and
 # branch concentration. Compare the whole field and each ordered prefix.
 for key in ("head","pair","reverse","line"):
  ids=r[key];mass=np.bincount(ids,weights=p);value=np.bincount(ids,weights=ev);dv=np.bincount(ids,weights=d)
  num=np.bincount(ids);avg=value/np.maximum(num,1)
  blocks.extend([log(mass[ids]),log(value[ids]),log(dv[ids]),log(avg[ids]),log(p/mass[ids]),
   log(ev/np.maximum(value[ids],1e-14)),log(d/np.maximum(dv[ids],1e-14))])
 ctx=np.array([np.sum(ev),np.sum(d),np.max(ev),np.max(d),np.sum(p*p),-np.dot(p,log(p)),
  np.sum(ev>COST)/r["n"],np.sum(d>COST)/r["n"],np.std(np.sum(ps[:,None,:]*gs[None,:,:],axis=2))])
 X=finite(np.column_stack([*blocks,np.repeat(ctx[None,:],r["n"],axis=0)]))
 GX,GP=group_features(X,p,r["groups"])
 return {**r,"X":X,"GX":GX,"GP":GP,"p":p,"gbase":g,"direct":d,"base_ev":ev,
   "frozen_p":r["p"],"component_p":pp,"component_g":gg,"component_d":dd}
def cross_predict(rows,m):
 out=[]
 for r in rows:
  inp={k:x for k,x in r.items() if k not in ("winner","payout")}
  pred=v17.predict(inp,m);q=calibration_input(inp,pred)
  assert "winner" not in q and "payout" not in q
  out.append({**q,"winner":r["winner"],"payout":r["payout"]})
 return out
def chronological_chunks(rows,n):
 days=sorted({r["date"] for r in rows})
 parts=np.array_split(days,n);chunks=[]
 for a in parts:
  ds=set(a);chunks.append([r for r in rows if r["date"] in ds])
 assert all(chunks) and all(max(r["date"] for r in a)<min(r["date"] for r in b) for a,b in zip(chunks,chunks[1:]))
 return chunks
def prepare():
 f1,f2,h,manifest=v17.v11.prepare(v17.B)
 pol=json.loads((Path("v10")/v17.B/"frozen.json").read_text())["selected"]["policy"]
 a,b,t=[v17.convert(rr,pol) for rr in (f1,f2,h)];del f1,f2,h
 # OOF V17 inputs are generated before each predicted block.
 # f1 thirds: seed, calibration seed, first validation. f2 is second
 # validation; final V17 artifact already fit on f1+f2.
 seed,mid,late=chronological_chunks(a,3)
 m0,i0=v17.fit(seed);c0=cross_predict(mid,m0);del m0
 m1,i1=v17.fit(seed+mid);c1=cross_predict(late,m1);del m1
 m2,i2=v17.fit(a);c2=cross_predict(b,m2);del m2
 path=Path("v17/model.joblib")
 z=joblib.load(path);assert z["original_policy"]==pol
 c3=cross_predict(t,z["model"])
 print("OOF BLOCKS",json.dumps({"seed":len(seed),"calibration_seed":len(c0),"validation1":len(c1),
  "validation2":len(c2),"holdout":len(c3),"v17_sha256":sha(path)}),flush=True)
 return c0,c1,c2,c3,manifest,{"v17_sha256":sha(path),"v17_upstream_fits":[i0,i1,i2],"original_policy":pol,"v17_selected":z["selected"]}
def tree_reg(loss,leaves,iters):
 return HistGradientBoostingRegressor(loss=loss,max_iter=iters,max_leaf_nodes=leaves,min_samples_leaf=40 if leaves<=7 else 80,
  learning_rate=.04,l2_regularization=20.,early_stopping=False,max_bins=64,random_state=SEED)
def fit(rows):
 start=time.monotonic();choice={};info={}
 # Probability correction preserves one complete distribution.
 for k in ("flat","prefix","third"):
  choice[k],info[k]=v17.fit_choice(rows,k)
 X=np.concatenate([r["X"] for r in rows]);lens=np.asarray([r["n"] for r in rows])
 st=np.r_[0,np.cumsum(lens)[:-1]];yidx=st+np.array([r["winner"] for r in rows])
 y=np.zeros(len(X),int);y[yidx]=1
 gross=np.zeros(len(X));pay=np.asarray([r["payout"] for r in rows]);gross[yidx]=pay
 w=np.repeat(1/lens,lens);w/=w.mean()
 bg=np.concatenate([r["gbase"] for r in rows]);bd=np.concatenate([r["direct"] for r in rows]);be=np.concatenate([r["base_ev"] for r in rows])
 # No fabricated payoff for misses in conditional payout regression.
 # Direct gross includes misses with zero gross as genuine labels.
 hurdle={};direct={};tree={};hit_tree={}
 for leaves in (7,15):
  clf=HistGradientBoostingClassifier(max_iter=220,max_leaf_nodes=leaves,min_samples_leaf=80,learning_rate=.04,
    l2_regularization=20.,early_stopping=False,max_bins=64,random_state=SEED)
  clf.fit(X,y,sample_weight=w);hit_tree[str(leaves)]=clf
 for cap in CAPS:
  lim=v17.cap_value(rows,cap);target=np.minimum(gross,lim)
  hurdle[cap],info["hurdle_"+cap]=v17.fit_offset(X[yidx],target[yidx],bg[yidx],np.ones(len(rows)),REGS)
  # Two offsets: V17 direct value and factorized probability times
  # conditional payout. Calibrate both instead of hand-cutting tickets.
  for name,base in (("direct",bd),("factor",be)):
   direct[name,cap],info[name+"_"+cap]=v17.fit_offset(X,target,base,w.copy(),REGS)
  for leaves in (7,15):
   m=tree_reg("poisson",leaves,220);m.fit(X,target,sample_weight=w);tree["gross",cap,str(leaves)]=m
   m=tree_reg("poisson",leaves,180);m.fit(X[yidx],target[yidx]);tree["payout",cap,str(leaves)]=m
  print("META RETURN FIT",cap,"races",len(rows),"candidates",len(X),flush=True)
 report={"races":len(rows),"candidate_rows":len(X),"features":X.shape[1],"models":37,"linear":info,
  "seconds":time.monotonic()-start}
 print("META FIT COMPLETE",v17.json_text(report),flush=True)
 return {"choice":choice,"hurdle":hurdle,"direct":direct,"tree":tree,"hit_tree":hit_tree},report
def predict(r,m):
 p={"ensemble_base":r["p"],"v17_frozen":r["frozen_p"]}
 for reg in REGS:
  name=str(reg)
  p["flat:"+name]=soft(log(r["p"])+v17.choice_delta(m["choice"]["flat"],r["X"],reg))
  prefix=soft(log(r["GP"])+v17.choice_delta(m["choice"]["prefix"],r["GX"],reg))
  z=log(r["p"])+v17.choice_delta(m["choice"]["third"],r["X"],reg);q=np.zeros(r["n"])
  for mass,ix in zip(prefix,r["groups"]):q[ix]=mass*soft(z[ix])
  p["conditional:"+name]=norm(q)
 for key,model in m["hit_tree"].items():
  q=np.clip(model.predict_proba(r["X"])[:,1],1e-12,1-1e-12)
  p["tree:"+key]=norm(q)
 # Blend probability estimators, not an arbitrary number of tickets.
 p["learned_ensemble"]=norm(np.mean([x for k,x in p.items() if k.startswith(("flat:","conditional:","tree:"))],axis=0))
 g={"ensemble_base":r["gbase"]};d={"ensemble_base":r["direct"],"factor_base":r["base_ev"]}
 for cap in CAPS:
  for reg in REGS:
   name=f"{cap}:{reg}"
   g[name]=v17.offset_predict(m["hurdle"][cap],r["X"],r["gbase"],reg)
   for key,base in (("direct",r["direct"]),("factor",r["base_ev"])):
    d[key+":"+name]=v17.offset_predict(m["direct"][key,cap],r["X"],base,reg)
  for leaves in ("7","15"):
   g[f"tree:{cap}:{leaves}"]=np.maximum(m["tree"]["payout",cap,leaves].predict(r["X"]),0.)
   d[f"tree:{cap}:{leaves}"]=np.maximum(m["tree"]["gross",cap,leaves].predict(r["X"]),0.)
  g["learned:"+cap]=np.median(np.stack([x for k,x in g.items() if k.startswith(cap+":") or k.startswith("tree:"+cap+":")]),axis=0)
  d["learned:"+cap]=np.median(np.stack([x for k,x in d.items() if (":"+cap+":") in k]),axis=0)
 assert all(np.isfinite(x).all() for x in [*p.values(),*g.values(),*d.values()])
 return p,g,d
def infer(rows,m):
 return [predict({k:x for k,x in r.items() if k not in ("winner","payout")},m) for r in rows]
def specs():
 p=["ensemble_base","v17_frozen"]+[f"{k}:{r}" for k in ("flat","conditional") for r in REGS]+["tree:7","tree:15","learned_ensemble"]
 g=["ensemble_base"]+[f"{c}:{r}" for c in CAPS for r in REGS]+[f"tree:{c}:{l}" for c in CAPS for l in ("7","15")]+["learned:raw","learned:q99"]
 d=["ensemble_base","factor_base"]+[f"{k}:{c}:{r}" for k in ("direct","factor") for c in CAPS for r in REGS]+[f"tree:{c}:{l}" for c in CAPS for l in ("7","15")]+["learned:raw","learned:q99"]
 a=[("hurdle",pk,gk) for pk in p for gk in g]
 a += [("direct",None,k) for k in d]
 a += [("blend",pk,c) for pk in p for c in CAPS]
 # Conservative consensus uses disagreements between independent
 # estimators, not a fixed count or externally chosen EV hurdle.
 a += [("consensus",pk,c) for pk in p for c in CAPS]
 return a
def value(pred,s):
 p,g,d=pred;kind,pk,gk=s
 if kind=="hurdle":return p[pk]*g[gk],p[pk]
 if kind=="direct":return d[gk],p["learned_ensemble"]
 x=p[pk]*g["learned:"+gk];y=d["learned:"+gk]
 if kind=="blend":return (x+y)/2,p[pk]
 if kind=="consensus":return np.minimum(x,y),p[pk]
 raise ValueError(kind)
def eval_one(rows,pred,s,details=False):
 rr=[];same=[];nll=[];errors=[]
 for r,z in zip(rows,pred):
  gross,p=value(z,s);ids,forced=v17.select(gross)
  rr.append(v17.make_row(r,ids,forced,p,gross))
  nll.append(-math.log(max(float(p[r["winner"]]),1e-14)))
  errors.append(float(gross.sum()-r["payout"]))
  if details:same.append(v17.make_row(r,v17.order(r["frozen_p"])[:len(ids)]))
 m=v17.metric(rr,details);m["podium_nll"]=float(np.mean(nll));m["gross_error"]=float(np.mean(errors))
 return m,rr,same
def screen(rows,pred):
 out={}
 for i,s in enumerate(specs()):
  out[str(i)]=eval_one(rows,pred,s)[0]
 return out
def freeze(a,b):
 # No numerical targets or prescribed count preferences. Pareto frontier
 # on realized out-of-time profit, hit rate, and robust profit. Count is
 # a diagnostic only. Prefer policies with repeatable positive profit,
 # not merely a spectacular return in one period.
 z=[]
 for i,s in enumerate(specs()):
  x,y=a[str(i)],b[str(i)]
  z.append({"id":i,"spec":s,"worst_profit_per_race":min(x["profit_per_race"],y["profit_per_race"]),
   "worst_roi":min(x["roi"],y["roi"]),"worst_hit":min(x["hit_rate"],y["hit_rate"]),
   "worst_robust_profit_per_race":min(x["profit_without_best_day"]/x["races"],y["profit_without_best_day"]/y["races"],
    x["profit_without_max_payout"]/x["races"],y["profit_without_max_payout"]/y["races"]),
   "mean_count":[x["mean_count"],y["mean_count"]]})
 def dom(x,y):
  keys=("worst_profit_per_race","worst_roi","worst_hit","worst_robust_profit_per_race")
  return all(x[k]>=y[k] for k in keys) and any(x[k]>y[k] for k in keys)
 front=[x for x in z if not any(dom(y,x) for y in z)]
 robust=[x for x in z if x["worst_robust_profit_per_race"]>0]
 positive=[x for x in z if x["worst_profit_per_race"]>0]
 def best(q,k):return max(q,key=lambda x:(x[k],x["worst_robust_profit_per_race"],x["worst_profit_per_race"],x["worst_hit"])) if q else None
 chosen={"robust_profit":best(robust,"worst_profit_per_race"),"robust_hit":best(robust,"worst_hit"),
 "positive_profit":best(positive,"worst_profit_per_race"),"positive_hit":best(positive,"worst_hit"),
 "profit_diagnostic":best(z,"worst_profit_per_race"),"roi_diagnostic":best(z,"worst_roi"),"hit_diagnostic":best(z,"worst_hit")}
 return chosen,front,z
def old_v17(rows,meta):
 rec=meta["v17_selected"]["positive_profit"] or meta["v17_selected"]["profit_diagnostic"]
 rr=[]
 for r in rows:
  g,p=v17.value((r["component_p"],r["component_g"],r["component_d"]),rec["spec"])
  ids,forced=v17.select(g)
  rr.append(v17.make_row(r,ids,forced,p,g))
 return rec,v17.metric(rr,True),rr
def study():
 c0,c1,c2,h,manifest,meta=prepare()
 m0,i0=fit(c0);p1=infer(c1,m0);del m0
 m1,i1=fit(c0+c1);p2=infer(c2,m1);del m1
 a,b=screen(c1,p1),screen(c2,p2)
 chosen,front,grid=freeze(a,b);dump(OUT/"frozen.json",{"selected":chosen,"frontier":front,"grid":grid});dump(OUT/"development.json",{"validation1":a,"validation2":b})
 print("FROZEN",v17.json_text(chosen),flush=True)
 m2,i2=fit(c0+c1+c2);joblib.dump({"model":m2,"selected":chosen,"frontier":front,"meta":meta,"manifest":manifest},OUT/"model.joblib",compress=3)
 ph=infer(h,m2);rec,base,old=old_v17(h,meta);dump(OUT/"v17_holdout.json",old)
 print("V17 BASELINE",v17.json_text({"policy":rec,"metrics":base}),flush=True)
 results={}
 for rec in [*front,*[x for x in chosen.values() if x is not None]]:
  k=str(rec["id"])
  if k in results:continue
  mm,rr,same=eval_one(h,ph,rec["spec"],True)
  # Audit removed and added relative to V17, not just V11.
  removed=added=0;removed_net=added_net=0.;new_hits=lost_hits=0
  for r,x,y in zip(h,rr,old):
   s=set(map(tuple,x["tickets"]));t=set(map(tuple,y["tickets"]));win=tuple(r["cs"][r["winner"]])
   ad=s-t;re=t-s;added+=len(ad);removed+=len(re)
   added_net+=(r["payout"]*100 if win in ad else 0)-100*COST*len(ad)
   removed_net+=(r["payout"]*100 if win in re else 0)-100*COST*len(re)
   new_hits+=x["hit"] and not y["hit"];lost_hits+=y["hit"] and not x["hit"]
  assert abs(added_net-removed_net-(mm["profit"]-base["profit"]))<1e-5
  mm.update(added_vs_v17=added,removed_vs_v17=removed,added_net_vs_v17=added_net,removed_net_vs_v17=removed_net,new_hits_vs_v17=new_hits,lost_hits_vs_v17=lost_hits)
  res={"frozen":rec,"holdout":mm,"same_count_probability":v17.metric(same,True),"development1":a[k],"development2":b[k]}
  results[k]=res;dump(OUT/f"holdout_policy{k}.json",rr)
  print("RESULT",k,v17.json_text(res),flush=True)
 dump(OUT/"report.json",{"manifest":manifest,"meta":meta,"fits":[i0,i1,i2],"selected":chosen,"frontier":front,"results":results,"v17_baseline":base,
  "limits":["No new numerical target, count cap or fixed formation. Existing >=2/all-finals requirement retained and forced additions counted.",
  "No actual odds input. Historical final payouts are targets only; value is an estimate, not real market EV.",
  "V17 cross-fitted forecasts use earlier data for each block; V11/V9/V10 upstream assets unchanged. V17 final artifact loaded frozen.",
  "Probability and payout ensembles chosen on two development periods only. Prior holdout reused; not an independent November test.",
  "Equal 100-yen units, 5% rebate assumption, no stake allocation change or production change. No profitability guarantee."]})
 print("COMPLETE V18",len(h),len(specs()),flush=True)
def selftest():
 v17.selftest()
 p=np.array([.4,.3,.2,.1]);g=np.array([4.,2.,1.,1.]);d=np.array([1.4,1.,.3,.2])
 q={"learned_ensemble":p};a={"learned:raw":g};b={"learned:raw":d}
 x,_=value((q,a,b),("consensus","learned_ensemble","raw"))
 assert np.allclose(x,np.minimum(p*g,d))
 assert len(set(specs()))==len(specs())
 r={"roi":101.,"hit_rate":.2,"profit_per_race":3.,"profit_without_best_day":1.,"profit_without_max_payout":1.,"races":3,"mean_count":4.}
 zz={str(i):r for i in range(len(specs()))};sel,front,grid=freeze(zz,zz)
 assert len(grid)==len(specs()) and sel["robust_hit"] is not None
 assert json.loads(v17.json_text(sel))["robust_hit"] is not None
 print("V18 META CALIBRATION SELFTEST PASSED",len(specs()),flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 else:study()
