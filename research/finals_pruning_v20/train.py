"""V20: incremental pruning after V19, no new purchase rules or production changes.
Use only earlier-period scores for selection. Compare every change with both
frozen V18-196 and its V19 factor-offset removal. Reused holdout is diagnostic.
"""
import argparse,itertools,json,time
from pathlib import Path
import importlib.util
from collections import defaultdict
import numpy as np
import joblib
P=Path(__file__).resolve().parents[1]/"finals_ablation_v19/audit.py"
sp=importlib.util.spec_from_file_location("v19",P)
v19=importlib.util.module_from_spec(sp);sp.loader.exec_module(v19)
v18=v19.v18;v17=v19.v17
OUT=Path("pruning_output")
GK=tuple(v19.GK)
DK=tuple(k for k in v19.DK if not k.startswith("factor:"))
assert len(GK)==5 and len(DK)==5
# Additional blocks after V19 race_context (256:265) removal.
# Index ranges derived from the original feature construction, not test ROI.
BLOCKS={
 "v17_disagreement_rank":(113,136),
 "v17_position_groups":(136,163),
 "v17_pair_line_groups":(163,190),
 "v17_probability_forecasts":(190,197),
 "v17_payout_forecasts":(197,204),
 "v17_direct_forecasts":(204,213),
 "v18_forecast_summary":(213,228),
 "v18_head_context":(228,235),
 "v18_ordered_pair_context":(235,242),
 "v18_reverse_pair_context":(242,249),
 "v18_line_context":(249,256)}
def dump(p,x):v19.dump(p,x)
def data():
 return joblib.load("ablation_prepared/folds.joblib")
def subsets(keys):
 return [s for k in range(1,len(keys)+1) for s in itertools.combinations(keys,k)]
def probability(r,p,m,mode):
 if mode=="both":return p["conditional:0.03"]
 pref=r["GP"] if mode in ("no_prefix","none") else v17.soft(v17.log(r["GP"])+v17.choice_delta(m["choice"]["prefix"],r["GX"],.03))
 z=v17.log(r["p"])
 if mode in ("both","no_prefix"):z=z+v17.choice_delta(m["choice"]["third"],r["X"],.03)
 q=np.zeros(r["n"])
 for mass,ix in zip(pref,r["groups"]):q[ix]=mass*v17.soft(z[ix])
 return v17.norm(q)
def prepare_arrays(rows,preds,m):
 # Pad candidate dimensions only; invalid entries never selected.
 N=len(rows);n=max(r["n"] for r in rows)
 mask=np.zeros((N,n),bool);y=np.zeros((N,n),bool);pay=np.array([r["payout"]*100 for r in rows])
 gs=np.zeros((len(GK),N,n));ds=np.zeros((len(DK),N,n))
 ps=np.zeros((4,N,n));modes=("both","no_prefix","no_third","none")
 for i,(r,(p,g,d)) in enumerate(zip(rows,preds)):
  k=r["n"];mask[i,:k]=True;y[i,r["winner"]]=True
  gs[:,i,:k]=np.stack([g[x] for x in GK]);ds[:,i,:k]=np.stack([d[x] for x in DK])
  ps[:,i,:k]=np.stack([probability(r,p,m,t) for t in modes])
 dates=sorted({r["date"] for r in rows});di={d:i for i,d in enumerate(dates)}
 days=np.array([di[r["date"]] for r in rows])
 return {"rows":rows,"mask":mask,"y":y,"pay":pay,"gs":gs,"ds":ds,"ps":ps,"days":days,"ndays":len(dates)}
def select_matrix(g,a):
 # Exact V17 select rule: strict marginal value > .95; stable top-ups
 # only where fewer than two. No upper bound and no target point count.
 g=np.where(a["mask"],g,-np.inf);s=g>v17.NET_COST
 small=np.flatnonzero(s.sum(axis=1)<2)
 if len(small):
  idx=np.argsort(-g[small],axis=1,kind="stable")[:,:2]
  s[small[:,None],idx]=True
 assert np.all(s.sum(axis=1)>=2) and not np.any(s&~a["mask"])
 return s
def calc(s,a,base=None):
 k=s.sum(axis=1);hit=(s&a["y"]).any(axis=1);p=hit*a["pay"];net=p-95*k
 days=np.bincount(a["days"],weights=net,minlength=a["ndays"]);cum=np.r_[0,np.cumsum(days)]
 out={"races":len(k),"count":float(k.mean()),"hits":int(hit.sum()),"hit_rate":float(hit.mean()),
 "stake":int(100*k.sum()),"payout":float(p.sum()),"profit":float(net.sum()),
 "roi":float(100*(p.sum()/(100*k.sum())+.05)),"no_largest":float(net.sum()-p.max()),
 "no_best_day":float(net.sum()-max(0,days.max())),"drawdown":float((np.maximum.accumulate(cum)-cum).max())}
 if base is not None:
  bk=base.sum(axis=1);bh=(base&a["y"]).any(axis=1);diff=net-(bh*a["pay"]-95*bk)
  dday=np.bincount(a["days"],weights=diff,minlength=a["ndays"])
  add=s&~base;rem=base&~s
  an=float(((add&a["y"]).any(axis=1)*a["pay"]-95*add.sum(axis=1)).sum())
  rn=float(((rem&a["y"]).any(axis=1)*a["pay"]-95*rem.sum(axis=1)).sum())
  assert abs(diff.sum()-(an-rn))<1e-5
  out["paired"]={"profit_delta":float(diff.sum()),"delta_without_best_gain_day":float(diff.sum()-max(0,dday.max())),
  "added_count":int(add.sum()),"removed_count":int(rem.sum()),"added_net":an,"removed_net":rn,
  "new_hits":int((hit&~bh).sum()),"lost_hits":int((bh&~hit).sum())}
 return out
def support(ms):
 return all(x["paired"]["profit_delta"]>0 and x["paired"]["delta_without_best_gain_day"]>=0 for x in ms)
def mask_from_rows(rows,rr,n):
 s=np.zeros((len(rows),n),bool)
 for i,(a,b) in enumerate(zip(rows,rr)):
  assert a["rid"]==b["rid"];s[i,b["ids"]]=True
 return s
def subset_cache(a):
 # Reuse exact medians across all cross-products; no stochastic search.
 gs=subsets(GK);ds=subsets(DK)
 gm=[np.median(a["gs"][[GK.index(k) for k in sub]],axis=0) for sub in gs]
 dm=[np.median(a["ds"][[DK.index(k) for k in sub]],axis=0) for sub in ds]
 return gs,ds,gm,dm
def subset_run():
 c0,c1,c2,h,manifest,meta=data()
 mm,info=v19.fit_baseline(c0,c1,c2,h)
 folds=[c1,c2,h]
 preds=[v18.infer(r,m) for r,m in zip(folds,mm)]
 aa=[prepare_arrays(r,p,m) for r,p,m in zip(folds,preds,mm)]
 base_orig=[v19.rows_for(r,p,m,"original") for r,p,m in zip(folds,preds,mm)]
 base_pruned=[v19.rows_for(r,p,m,"without_factor_offset") for r,p,m in zip(folds,preds,mm)]
 expected=json.loads(Path("v18/holdout_policy196.json").read_text())
 assert all(x["rid"]==y["rid"] and set(map(tuple,x["tickets"]))==set(map(tuple,y["tickets"])) for x,y in zip(base_orig[2],expected))
 orig=[mask_from_rows(r,b,a["mask"].shape[1]) for r,b,a in zip(folds,base_orig,aa)]
 pruned=[mask_from_rows(r,b,a["mask"].shape[1]) for r,b,a in zip(folds,base_pruned,aa)]
 # Verify vectorized reproduction of V19 pruned baseline in every fold.
 for a,b in zip(aa,pruned):
  assert np.array_equal(select_matrix(np.minimum(a["ps"][0]*np.median(a["gs"],axis=0),np.median(a["ds"],axis=0)),a),b)
 cache=[subset_cache(a) for a in aa[:2]]
 gs,ds=cache[0][:2]
 modes=("both","no_prefix","no_third","none")
 records=[];start=time.monotonic()
 for pi,mode in enumerate(modes):
  for gi,g in enumerate(gs):
   for di,d in enumerate(ds):
    ms=[]
    for a,b,o,ca in zip(aa[:2],pruned[:2],orig[:2],cache):
     s=select_matrix(np.minimum(a["ps"][pi]*ca[2][gi],ca[3][di]),a)
     q=calc(s,a,b);q["vs_original"]=calc(s,a,o)["paired"];ms.append(q)
    # No performance targets; require incremental paired improvement
    # over the V19 baseline on BOTH development folds, not test.
    rec={"id":[pi,gi,di],"probability":mode,"payout_estimators":list(g),"direct_estimators":list(d),
     "remaining_components":len(g)+len(d)+(2 if pi==0 else 0 if pi==3 else 1),
     "development":ms,"supported":support(ms),
     "worst_delta":min(x["paired"]["profit_delta"]/x["races"] for x in ms),
     "worst_robust_delta":min(x["paired"]["delta_without_best_gain_day"]/x["races"] for x in ms),
     "worst_hit":min(x["hit_rate"] for x in ms),"worst_roi":min(x["roi"] for x in ms)}
    records.append(rec)
  print("SUBSET_SCREEN",mode,len(records),"seconds",time.monotonic()-start,flush=True)
 # Retain non-dominated supported policies. No selecting from holdout.
 eligible=[r for r in records if r["supported"]]
 def dom(x,y):
  keys=("worst_delta","worst_robust_delta","worst_hit","worst_roi")
  return all(x[k]>=y[k] for k in keys) and x["remaining_components"]<=y["remaining_components"] and (any(x[k]>y[k] for k in keys) or x["remaining_components"]<y["remaining_components"])
 front=[x for x in eligible if not any(dom(y,x) for y in eligible)]
 dump(OUT/"subset_development.json",{"all":records,"supported":len(eligible),"frontier":front})
 # Prespecified axes + complete frontier, locked before test.
 chosen={}
 if eligible:
  chosen["profit"]=max(eligible,key=lambda x:(x["worst_delta"],x["worst_robust_delta"],-x["remaining_components"]))
  chosen["robust"]=max(eligible,key=lambda x:(x["worst_robust_delta"],x["worst_delta"],-x["remaining_components"]))
  chosen["hit"]=max(eligible,key=lambda x:(x["worst_hit"],x["worst_delta"],-x["remaining_components"]))
  chosen["simplicity"]=min(eligible,key=lambda x:(x["remaining_components"],-x["worst_robust_delta"],-x["worst_delta"]))
 dump(OUT/"subset_frozen.json",{"selected":chosen,"frontier":front})
 print("SUBSET_FROZEN",v17.json_text({"evaluated":len(records),"supported":len(eligible),"frontier":len(front),"selected":chosen}),flush=True)
 ca=subset_cache(aa[2]);results={}
 for rec in [*front,*chosen.values()]:
  pi,gi,di=rec["id"];key=f"{pi}_{gi}_{di}"
  if key in results:continue
  s=select_matrix(np.minimum(aa[2]["ps"][pi]*ca[2][gi],ca[3][di]),aa[2])
  q=calc(s,aa[2],pruned[2]);q["vs_original"]=calc(s,aa[2],orig[2])["paired"]
  results[key]={"frozen":rec,"holdout":q}
  rows=[{"rid":r["rid"],"tickets":[list(r["cs"][i]) for i in np.flatnonzero(ss)]} for r,ss in zip(h,s)]
  dump(OUT/f"subset_{key}_tickets.json",rows)
  print("SUBSET_RESULT",key,v17.json_text(results[key]),flush=True)
 dump(OUT/"subset_report.json",{"selected":chosen,"frontier_count":len(front),"supported":len(eligible),"evaluated":len(records),
 "original":[calc(s,a) for s,a in zip(orig,aa)],"v19_pruned":[calc(s,a) for s,a in zip(pruned,aa)],"results":results,
 "limits":["Subset search uses the same development folds repeatedly; multiple testing and reused holdout prevent independent confirmation.",
 "No adoption based on test. Full original consensus and cost rule preserved; only component removal tested."]})
def masked(rows,extra=None):
 drop=set(range(256,265))
 if extra is not None:
  lo,hi=BLOCKS[extra];drop.update(range(lo,hi))
 keep=[i for i in range(265) if i not in drop]
 out=[]
 for r in rows:
  X=r["X"][:,keep];GX,GP=v18.group_features(X,r["p"],r["groups"])
  assert np.allclose(GP,r["GP"])
  out.append({**r,"X":X,"GX":GX,"GP":GP})
 return out,keep
def refit_mask(c0,c1,c2,h,name):
 folds=[];keep=None
 for rr in (c0,c1,c2,h):
  r,keep=masked(rr,None if name=="combined_base" else name);folds.append(r)
 a,b,c,t=folds
 # Fit all original V18 model families, with the exact same hyperparams.
 # The actual condition196 consumes a subset of these fitted models.
 m0,i0=v18.fit(a);m1,i1=v18.fit(a+b);m2,i2=v18.fit(a+b+c)
 rr=[]
 for r,m in zip((b,c,t),(m0,m1,m2)):
  pp=v18.infer(r,m);rr.append(v19.rows_for(r,pp,m,"without_factor_offset"))
 return rr,keep,[i0,i1,i2]
def refit_base():
 c0,c1,c2,h,manifest,meta=data()
 mm,_=v19.fit_baseline(c0,c1,c2,h)
 folds=[c1,c2,h];pp=[v18.infer(r,m) for r,m in zip(folds,mm)]
 orig=[v19.rows_for(r,p,m,"original") for r,p,m in zip(folds,pp,mm)]
 pruned=[v19.rows_for(r,p,m,"without_factor_offset") for r,p,m in zip(folds,pp,mm)]
 del mm,pp
 rr,keep,fits=refit_mask(c0,c1,c2,h,"combined_base")
 out={"name":"combined_base","keep":keep,"fits":fits,"metrics":[v19.metrics(r) for r in rr],
 "vs_original":[v19.compare(x,y) for x,y in zip(rr,orig)],"vs_factor_removed":[v19.compare(x,y) for x,y in zip(rr,pruned)],
 "rows":rr,"original_rows":orig,"factor_removed_rows":pruned}
 dump(OUT/"refit_base.json",out)
 print("COMBINED_BASE",v17.json_text({k:v for k,v in out.items() if not k.endswith("rows") and k!="fits"}),flush=True)
def refit_one(name):
 c0,c1,c2,h,manifest,meta=data();base=json.loads(Path("v20_base/refit_base.json").read_text())
 rr,keep,fits=refit_mask(c0,c1,c2,h,name)
 paired=[v19.compare(x,y) for x,y in zip(rr,base["rows"])]
 out={"name":name,"keep":keep,"fits":fits,"metrics":[v19.metrics(r) for r in rr],
 "vs_combined_base":paired,"vs_original":[v19.compare(x,y) for x,y in zip(rr,base["original_rows"])],
 "vs_factor_removed":[v19.compare(x,y) for x,y in zip(rr,base["factor_removed_rows"])],
 "development_support":all(x["profit_delta"]>0 and x["delta_without_best_gain_day"]>=0 for x in paired[:2])}
 dump(OUT/f"refit_{name}.json",out);dump(OUT/f"refit_{name}_rows.json",rr[2])
 print("REFIT_RESULT",name,v17.json_text({k:v for k,v in out.items() if k!="fits"}),flush=True)
def combine():
 root=Path("all_v20")
 def load(name):
  p=list(root.rglob(name));assert len(p)==1,(name,p);return json.loads(p[0].read_text())
 s=load("subset_report.json");b=load("refit_base.json")
 r=[load(f"refit_{k}.json") for k in BLOCKS]
 out={"subset":s,"combined_base":{k:v for k,v in b.items() if not k.endswith("rows") and k!="fits"},
 "refits":[{k:v for k,v in x.items() if k not in ("fits","keep")} for x in r],
 "development_supported_feature_removals":[x["name"] for x in r if x["development_support"]],
 "limits":["Feature removals at V18 layer only; upstream information remains.",
 "All choices assessed on the reused historical holdout. No new independent test; no forced deletion or deployment.",
 "V19 component subset search and feature refits are separate diagnostics; no automatic combination of their winners."]}
 dump(OUT/"summary.json",out)
 print("V20_COMPLETE",v17.json_text({"subset_evaluated":s["evaluated"],"subset_supported":s["supported"],
 "feature_supported":out["development_supported_feature_removals"]}),flush=True)
def selftest():
 a={"mask":np.array([[1,1,1,0],[1,1,1,1]],bool)}
 g=np.array([[.2,.95,.3,99],[.96,1.,2.,.3]])
 s=select_matrix(g,a);assert np.array_equal(s,np.array([[0,1,1,0],[1,1,1,0]],bool))
 assert len(subsets(GK))*len(subsets(DK))*4==3844
 assert all(0<=lo<hi<=256 for lo,hi in BLOCKS.values())
 print("V20 SELFTEST PASSED",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--subset",action="store_true");p.add_argument("--base",action="store_true");p.add_argument("--refit");p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.subset:subset_run()
 elif a.base:refit_base()
 elif a.combine:combine()
 else:refit_one(a.refit)
