"""V5 residual correction of V2 joint podium probabilities.
Two expanding downstream folds, fixed historical holdout, no payout in training."""
import sys,math,json,argparse,time,hashlib
from pathlib import Path
import numpy as np
import joblib
from scipy.special import logsumexp
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"finals_points_20261204"))
import learn_points as base
v=base.v
ROOT=Path("relationship_prepared")
OUT=Path("relationship_output")
BLOCKS={
 "duel":("duel",),"line":("line",),"role":("role",),"residual":("residual",),"triple":("triple",),
 "full":("duel","line","role","residual","triple"),
 "no_duel":("line","role","residual","triple"),"no_line":("duel","role","residual","triple"),
 "no_role":("duel","line","residual","triple"),"no_residual":("duel","line","role","triple"),
 "no_triple":("duel","line","role","residual")}
KINDS=("conditional","tree")
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def load():
 m=json.loads((ROOT/"manifest.json").read_text());assert sha(ROOT/"folds.joblib")==m["folds_sha256"]
 fs=joblib.load(ROOT/"folds.joblib");assert list(map(len,fs))==m["fold_sizes"]
 for f in fs:
  assert all(np.isclose(a["p"].sum(),1) and len(a["p"])==len(a["c"]) for a in f)
 for a,b in zip(fs,fs[1:]):assert max(x["r"]["date"] for x in a)<min(x["r"]["date"] for x in b)
 return fs,m
def mat(a,block):
 return np.concatenate([a["X"][k] for k in BLOCKS[block]],axis=1)
def offsets(rows):return np.concatenate([np.log(np.maximum(a["p"],1e-15)) for a in rows])
def train(rows,block,kind):
 start=time.monotonic()
 X=np.concatenate([mat(a,block) for a in rows])
 lens=np.array([len(a["c"]) for a in rows]);starts=np.r_[0,np.cumsum(lens)[:-1]]
 yy=starts+np.array([a["y"] for a in rows])
 z=offsets(rows);n=len(rows)
 if kind=="conditional":
  # Missing-value flags retained for every feature, including empty histories.
  im=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
  X=im.fit_transform(X)
  sc=StandardScaler();X=np.ascontiguousarray(sc.fit_transform(X),dtype=np.float32)
  models=[];details=[]
  for reg in (.01,.05,.2,1.):
   def fn(w):
    raw=z+X@w.astype(np.float32)
    mx=np.maximum.reduceat(raw,starts)
    ex=np.exp(raw-np.repeat(mx,lens));den=np.add.reduceat(ex,starts)
    prob=ex/np.repeat(den,lens);prob[yy]-=1
    loss=(mx+np.log(den)-raw[yy]).mean()+reg*np.dot(w,w)/2
    grad=(X.T@prob.astype(np.float32)).astype(float)/n+reg*w
    return float(loss),grad
   opt=minimize(fn,np.zeros(X.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":150,"ftol":1e-8,"gtol":1e-5})
   if not np.isfinite(opt.fun):raise RuntimeError("nonfinite optimization")
   models.append((im,sc,opt.x))
   details.append({"regularization":reg,"iterations":int(opt.nit),"converged":bool(opt.success),"objective":float(opt.fun),"message":str(opt.message)})
  info={"races":n,"candidate_rows":len(z),"features_after_missing_flags":X.shape[1],"fits":details,"seconds":time.monotonic()-start}
 else:
  # Nonlinear alternate: use base log probability and relationship features;
  # no fixed winner, no payout, no final odds. Normalize each race to sum one.
  X=np.column_stack((X,z.astype(np.float32)))
  y=np.zeros(len(z),dtype=np.int8);y[yy]=1
  w=np.repeat(1/lens,lens);w=w/w.mean()
  models=[];details=[]
  for leaves,iters,reg in ((7,220,10),(15,220,10)):
   m=HistGradientBoostingClassifier(max_iter=iters,max_leaf_nodes=leaves,min_samples_leaf=100,learning_rate=.04,l2_regularization=reg,early_stopping=False,random_state=1205)
   m.fit(X,y,sample_weight=w);models.append(m)
   details.append({"leaves":leaves,"iterations":int(m.n_iter_),"l2":reg})
  info={"races":n,"candidate_rows":len(z),"features":X.shape[1],"fits":details,"seconds":time.monotonic()-start}
 print("FIT",block,kind,info,flush=True)
 return models,info
def predict(rows,block,kind,models):
 out=[]
 for model in models:
  raw=[]
  for a in rows:
   x=mat(a,block);z=np.log(np.maximum(a["p"],1e-15))
   if kind=="conditional":
    im,sc,w=model;raw.append(z+sc.transform(im.transform(x))@w.astype(np.float32))
   else:raw.append(model.decision_function(np.column_stack((x,z.astype(np.float32)))))
  out.append(raw)
 return out
def combine_probs(rows,raw,kind,strength):
 out=[]
 for a,z in zip(rows,raw):
  p=a["p"]
  if kind=="conditional":
   score=np.log(np.maximum(p,1e-15))+strength*(z-np.log(np.maximum(p,1e-15)))
   q=v.softmax(score)
  else:
   q=(1-strength)*p+strength*v.softmax(z)
  assert np.all(np.isfinite(q)) and np.all(q>=0) and np.isclose(q.sum(),1)
  out.append(q)
 return out
def metric(rows,p):return v.metrics(rows,p)
def paired(rows,p):
 d=np.array([-math.log(max(q[a["y"]],1e-15))+math.log(max(a["p"][a["y"]],1e-15)) for a,q in zip(rows,p)])
 # Day-block paired bootstrap accounts for multiple finals on the same day.
 days=sorted({a["r"]["date"] for a in rows});by={k:i for i,k in enumerate(days)}
 s=np.zeros(len(days));n=np.zeros(len(days))
 for a,z in zip(rows,d):i=by[a["r"]["date"]];s[i]+=z;n[i]+=1
 rng=np.random.default_rng(1205);ix=rng.integers(0,len(days),size=(2000,len(days)))
 boot=s[ix].sum(axis=1)/n[ix].sum(axis=1)
 return {"delta_nll":float(d.mean()),"day_bootstrap_95pct":list(map(float,np.quantile(boot,[.025,.975])))}
def concentration(rows,probs):
 report={}
 for b in v.BETS:
  report[b]={}
  for k in (1,2,3,5,8,10):
   hit=0;common=[];win_common=[];miss_main=0;miss_main_hit=0
   for a,p in zip(rows,probs):
    m=v.marginals(a,p,b);cs=sorted(m,key=lambda c:(-m[c],c))[:k]
    inter=set.intersection(*(set(c) for c in cs));common.append(len(inter))
    if b in ("2shatan","3rentan"):win_common.append(len({c[0] for c in cs})==1)
    first={}
    for c,q in zip(a["c"],p):first[c[0]]=first.get(c[0],0.)+float(q)
    favorite=max(first,key=first.get)
    r=a["r"];pod=r["podium"];n,o,_=v.BETS[b]
    actual={tuple(sorted(x)) for x in __import__("itertools").combinations(pod,2)} if b=="wide" else {v.src.key(pod[:n],o)}
    won=bool(set(cs)&actual);hit+=won
    if favorite!=pod[0]:miss_main+=1;miss_main_hit+=won
   report[b][str(k)]={"races":len(rows),"hit_rate":hit/len(rows),"common_rider_count_mean":float(np.mean(common)),
    "all_tickets_share_at_least_one_rider":float(np.mean(np.asarray(common)>0)),
    "same_first_rider_fraction":float(np.mean(win_common)) if win_common else None,
    "favorite_lost_races":miss_main,"hit_rate_when_favorite_lost":miss_main_hit/miss_main if miss_main else None}
 return report
def group_metric(rows,p):
 out={}
 for g in sorted({a["r"]["group"] for a in rows}):
  aa,pp=zip(*[(a,q) for a,q in zip(rows,p) if a["r"]["group"]==g]);out[g]={"model":metric(aa,pp),"baseline":metric(aa,[a["p"] for a in aa]),"paired":paired(aa,pp)}
 return out
def search(block,kind):
 fs,m=load();f0,f1,f2,hold=fs
 folds=[(f0,f1),(f0+f1,f2)]
 raw_folds=[];fits=[]
 for j,(tr,va) in enumerate(folds):
  models,info=train(tr,block,kind)
  raw=predict(va,block,kind,models);raw_folds.append(raw);fits.append(info)
  print("FOLD DONE",j,block,kind,info["races"],len(va),flush=True)
 rows=f1+f2;records=[]
 strengths=(.25,.5,.75,1.)
 for idx in range(len(raw_folds[0])):
  for strength in strengths:
   p=combine_probs(rows,raw_folds[0][idx]+raw_folds[1][idx],kind,strength)
   rec={"idx":idx,"strength":strength,"validation":metric(rows,p),"paired":paired(rows,p),
        "folds":[metric(f1,p[:len(f1)]),metric(f2,p[len(f1):])]}
   records.append(rec)
 best=min(records,key=lambda x:x["validation"]["podium_nll"])
 # No historical holdout prediction until all search jobs are complete.
 path=OUT/f"{block}-{kind}";path.mkdir(parents=True,exist_ok=True)
 p=combine_probs(rows,raw_folds[0][best["idx"]]+raw_folds[1][best["idx"]],kind,best["strength"])
 joblib.dump({"ids":[a["r"]["rid"] for a in rows],"probabilities":p},path/"validation.joblib",compress=3)
 dump(path/"result.json",{"block":block,"kind":kind,"prepared_sha256":m["folds_sha256"],"fits":fits,"best":best,"records":records,"baseline":metric(rows,[a["p"] for a in rows]),"validation_sha256":sha(path/"validation.joblib")})
 print("SEARCH COMPLETE",block,kind,best,flush=True)
def finish():
 fs,m=load();f0,f1,f2,hold=fs;rows=f1+f2
 results=[]
 for block in BLOCKS:
  for kind in KINDS:
   path=Path("all_search")/f"relationship-{block}-{kind}"/f"{block}-{kind}"
   rec=json.loads((path/"result.json").read_text())
   assert rec["block"]==block and rec["kind"]==kind and rec["prepared_sha256"]==m["folds_sha256"] and len(rec["fits"])==2
   pfile=path/"validation.joblib";assert sha(pfile)==rec["validation_sha256"]
   p=joblib.load(pfile);assert p["ids"]==[a["r"]["rid"] for a in rows]
   assert abs(metric(rows,p["probabilities"])["podium_nll"]-rec["best"]["validation"]["podium_nll"])<1e-9
   results.append(rec)
 assert len(results)==22
 baseline=metric(rows,[a["p"] for a in rows])
 # Baseline is an actual competing candidate, not forced to lose.
 best=min(results,key=lambda r:r["best"]["validation"]["podium_nll"])
 candidate_wins=best["best"]["validation"]["podium_nll"]<baseline["podium_nll"]
 # Require improvement in both chronological validation folds for acceptance.
 fold_deltas=[best["best"]["folds"][j]["podium_nll"]-metric(fs[j+1],[a["p"] for a in fs[j+1]])["podium_nll"] for j in range(2)]
 accepted=candidate_wins and max(fold_deltas)<0
 frozen={"selected_candidate":best,"baseline":baseline,"fold_deltas":fold_deltas,"accepted_on_validation":accepted,"selection":"lowest pooled validation podium NLL; baseline retained unless both folds improve"}
 OUT.mkdir(exist_ok=True);dump(OUT/"frozen.json",frozen);dump(OUT/"search.json",results)
 print("FROZEN",best["block"],best["kind"],best["best"],"accepted",accepted,flush=True)
 models,info=train(f0+f1+f2,best["block"],best["kind"])
 raw=predict(hold,best["block"],best["kind"],models)
 p=combine_probs(hold,raw[best["best"]["idx"]],best["kind"],best["best"]["strength"])
 bp=[a["p"] for a in hold]
 result={"prepared":m,"selection":frozen,"final_fit":info,"historical_holdout":{"baseline":metric(hold,bp),"candidate":metric(hold,p),"paired":paired(hold,p),"groups":group_metric(hold,p),
   "baseline_structure":v.distributions(hold,bp),"candidate_structure":v.distributions(hold,p),
   "baseline_concentration":concentration(hold,bp),"candidate_concentration":concentration(hold,p),
   "baseline_cash":v.cash_report(hold,bp),"candidate_cash":v.cash_report(hold,p)},
   "limits":["Previously inspected 2026H2 holdout, not fresh independent test.","V2 configuration selected on its rolling folds; downstream comparison is not a fully nested outer evaluation.",
   "Residual models use chronological out-of-fold V2 predictions; context baselines are earlier-half-year only.",
   "Historical source identity composite and entry timestamps not independently certified; no new collection.",
   "No automatic purchase decision, count optimization, final odds or payout learning. Cash is fixed-point retrospective comparison only."]}
 dump(OUT/"report.json",result)
 joblib.dump({"candidate":models[best["best"]["idx"]],"frozen":frozen,"prepared":m},OUT/"candidate_model.joblib",compress=3)
 joblib.dump({"ids":[a["r"]["rid"] for a in hold],"baseline":bp,"candidate":p},OUT/"holdout_predictions.joblib",compress=3)
 print("COMPLETE",result["historical_holdout"]["baseline"],result["historical_holdout"]["candidate"],result["historical_holdout"]["paired"],flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("stage",choices=("search","finish"));p.add_argument("--block",choices=BLOCKS);p.add_argument("--kind",choices=KINDS);a=p.parse_args()
 if a.stage=="search":
  if not a.block or not a.kind:p.error("block and kind required")
  search(a.block,a.kind)
 else:finish()
