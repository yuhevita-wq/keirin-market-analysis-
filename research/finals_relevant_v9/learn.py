"""V9: relevant complementary candidates, before pruning.
Protected V5 core, learned conditional residual ranking of alternatives.
No forced winner/line quota, no fixed final point count, no payout-based fitting.
Every added candidate has model evidence. Same-size controls expose dilution.
"""
import argparse,math,time,sys,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import joblib
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import importlib.util
P=Path(__file__).resolve().parents[1]/"finals_joint_v6"/"train.py"
spec=importlib.util.spec_from_file_location("joint_v6",P)
j=importlib.util.module_from_spec(spec);spec.loader.exec_module(j)
v=j.v
OUT=Path("relevant_output")
BETS=("wide","2shatan","2shafuku","3renpuku","3rentan")
# Diagnostic probability-mass levels only; neither final sizes nor acceptance goals.
CORES=(.25,.40,.55,.70,.85)
ADDITIONS=(.25,.50,.75,.90)
REGS=(.03,.12,.5)
MODES=("full","tail","joint")
SEED=1209
def dump(p,x):j.write(p,x)
def normal(q):return q/max(float(q.sum()),1e-30)
def order(q):return np.argsort(-q,kind="stable")
def mass_prefix(q,m):
 q=normal(q);o=order(q);k=min(len(o),int(np.searchsorted(np.cumsum(q[o]),m,side="left"))+1)
 return o[:k]
def soft(z):
 return np.exp(z-logsumexp(z))
def ticket_moments(hits,q,x,n):
 # Probability-weighted history descriptors over all compatible podiums.
 # Missing histories remain missing, never treated as actual losses.
 x=np.asarray(x,np.float32);g=np.isfinite(x);z=np.where(g,x,0.)
 num=np.zeros((n,x.shape[1]),np.float64);den=np.zeros_like(num)
 for t in range(hits.shape[1]):
  np.add.at(num,hits[:,t],q[:,None]*z)
  np.add.at(den,hits[:,t],q[:,None]*g)
 return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0).astype(np.float32)
def build(a,b):
 r=j.build(a,b);n=r["n"];q=normal(np.maximum(r["p5"],1e-14));p=normal(np.maximum(r["p0"],1e-14))
 # Features capture prior uncertainty, marginal support, rank disagreement,
 # line and role support and all existing strictly pre-race pair-history blocks.
 rank=np.empty(n);rank[order(q)]=np.arange(n)/max(n-1,1)
 rank0=np.empty(n);rank0[order(p)]=np.arange(n)/max(n-1,1)
 def group_features(g):
  g=np.asarray(g,int);g=g-g.min()
  m=np.bincount(g,weights=q);mp=np.bincount(g,weights=p)
  cnt=np.bincount(g)
  return np.column_stack((m[g],mp[g],q/np.maximum(m[g],1e-15),p/np.maximum(mp[g],1e-15),cnt[g]))
 hist=[ticket_moments(r["hits"],a["q"],a["X"][z],n) for z in ("duel","line","residual","triple")]
 # Support of each candidate's first rider, line signature and role pattern;
 # unordered bets use rider membership, not an invented head.
 rr=a["r"];cars=sorted(rr["es"]);lm=rr["lm"]
 rider=np.eye(len(cars))[r["car_ix"]].sum(axis=1)
 rider_mass=rider.T@q
 member=rider_mass[r["car_ix"]]
 role_keys=[tuple(lm[t][1] for t in c) for c in r["cs"]]
 lut={z:i for i,z in enumerate(sorted(set(role_keys)))}
 role_group=np.asarray([lut[z] for z in role_keys])
 x=np.column_stack((r["X"],np.log(q),np.log(p),rank,rank0,rank-rank0,
  group_features(r["line_keys"]),group_features(role_group),member,*hist)).astype(np.float32)
 y=np.asarray(r["y"],float)
 assert y.sum()==(3 if b=="wide" else 1)
 r.update(bet=b,q_ticket=q,p_ticket=p,feat=x,target=normal(y),
          favorite_lost=bool(a["c"][a["y"]][0]!=max(cars,key=lambda c:sum(z for t,z in zip(a["c"],a["q"]) if t[0]==c))))
 # Each core is protected. Tail rows never include core tickets.
 r["cores"]=[mass_prefix(q,m) for m in CORES]
 r["tails"]=[np.setdiff1d(np.arange(n),c) for c in r["cores"]]
 return r
def fit(rows):
 start=time.monotonic();lens=np.array([r["n"] for r in rows]);starts=np.r_[0,np.cumsum(lens)[:-1]];ends=np.cumsum(lens)
 raw=np.concatenate([r["feat"] for r in rows]);raw=np.where(np.isfinite(raw),raw,np.nan)
 im=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
 sc=StandardScaler();X=np.ascontiguousarray(sc.fit_transform(im.fit_transform(raw)),np.float32);del raw
 base=np.log(np.concatenate([r["q_ticket"] for r in rows]));y=np.concatenate([r["target"] for r in rows])
 N=len(rows);full_weight=np.ones(N)
 # Conditional tail objective: learn only among candidates outside the core
 # when there really is a correct ticket there. Wide retains multiple positives.
 tail_sets=[]
 for ci in range(len(CORES)):
  indices=[];ls=[];ys=[];ws=[]
  for offset,r in zip(starts,rows):
   tail=r["tails"][ci]
   if not len(tail):continue
   yt=r["target"][tail];mass=float(yt.sum())
   if mass<=0:continue
   indices.append(offset+tail);ls.append(len(tail));ys.append(yt/mass);ws.append(mass)
  if not indices:continue
  idx=np.concatenate(indices);ls=np.asarray(ls);st=np.r_[0,np.cumsum(ls)[:-1]]
  tail_sets.append((idx,ls,st,np.concatenate(ys),np.asarray(ws,float)))
 assert tail_sets,"No missed correct candidates for tail training"
 def terms(z,ls,st,target,w):
  mx=np.maximum.reduceat(z,st);ex=np.exp(z-np.repeat(mx,ls));den=np.add.reduceat(ex,st)
  logz=mx+np.log(den);p=ex/np.repeat(den,ls)
  weight=np.repeat(w,ls)
  loss=float((np.dot(w,logz)-np.dot(weight*target,z))/max(w.sum(),1e-15))
  return loss,weight*(p-target)/max(w.sum(),1e-15)
 models={};details={}
 for mode in MODES:
  for reg in REGS:
   def fn(w):
    z=base+X@w.astype(np.float32);grad=np.zeros(len(z));loss=0.
    if mode in ("full","joint"):
     a,g=terms(z,lens,starts,y,full_weight);factor=1. if mode=="full" else .5
     loss+=factor*a;grad+=factor*g
    if mode in ("tail","joint"):
     factor=(1. if mode=="tail" else .5)/len(tail_sets)
     for idx,ls,st,yt,weight in tail_sets:
      a,g=terms(z[idx],ls,st,yt,weight);loss+=factor*a;np.add.at(grad,idx,factor*g)
    loss+=reg*np.dot(w,w)/2
    return float(loss),(X.T@grad.astype(np.float32)).astype(float)+reg*w
   opt=minimize(fn,np.zeros(X.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":180,"ftol":1e-8,"gtol":1e-5})
   assert np.isfinite(opt.fun) and np.isfinite(opt.x).all()
   name=f"{mode}-{reg}"
   models[name]=opt.x
   details[name]={"loss":float(opt.fun),"iterations":int(opt.nit),"converged":bool(opt.success),"message":str(opt.message)}
   print("FIT",rows[0]["bet"] if "bet" in rows[0] else "",name,details[name],flush=True)
 info={"races":N,"ticket_rows":len(base),"features":X.shape[1],"tail_training_races":[int(len(z[1])) for z in tail_sets],"fits":details,"seconds":time.monotonic()-start}
 print("FIT COMPLETE",info,flush=True)
 return (im,sc,models),info
def predict(rows,model):
 im,sc,ws=model;out={name:[] for name in ws}
 for r in rows:
  x=sc.transform(im.transform(np.where(np.isfinite(r["feat"]),r["feat"],np.nan))).astype(np.float32)
  logq=np.log(r["q_ticket"])
  for name,w in ws.items():out[name].append(soft(logq+x@w.astype(np.float32)))
 return out
def merge_prob(r,z,alpha):
 p=(1-alpha)*r["q_ticket"]+alpha*z
 assert np.isclose(p.sum(),1) and np.all(p>=0)
 return p
def quality(rows,probs):
 # Proper log score on true tickets. Wide is normalized to three true tickets
 # each with weight 1/3; not a claim of independent ticket events.
 full=[];tail=[];added=[];baseline=[];pair_add=[];pair_base=[]
 for r,q in zip(rows,probs):
  y=r["target"];full.append(float(-np.dot(y,np.log(np.maximum(q,1e-15)))))
  for c,t in zip(r["cores"],r["tails"]):
   if not len(t):continue
   yt=y[t];mass=float(yt.sum())
   if mass>0:tail.append(float(-np.dot(yt/mass,np.log(np.maximum(normal(q[t]),1e-15)))))
   # Evaluate complementary ranking over a range of diagnostic expansion
   # masses, matched against baseline with exactly the same additional size.
   for a in ADDITIONS:
    chosen=t[mass_prefix(q[t],a)]
    base=t[order(r["q_ticket"][t])[:len(chosen)]]
    hc=bool(y[c].sum()>0)
    added.append(float(not hc and y[chosen].sum()>0))
    baseline.append(float(not hc and y[base].sum()>0))
    pair_add.append(float(y[chosen].sum()));pair_base.append(float(y[base].sum()))
 return {"full_nll":float(np.mean(full)),"tail_nll":float(np.mean(tail)) if tail else None,
  "additional_capture":float(np.mean(added)),"baseline_additional_capture":float(np.mean(baseline)),
  "capture_delta":float(np.mean(np.asarray(added)-baseline)),
  "true_ticket_mass_delta":float(np.mean(np.asarray(pair_add)-pair_base))}
def freeze(f1,f2,p1,p2):
 b1=quality(f1,[r["q_ticket"] for r in f1]);b2=quality(f2,[r["q_ticket"] for r in f2])
 records=[]
 for name in p1:
  for alpha in (.25,.5,.75,1.):
   x=quality(f1,[merge_prob(r,z,alpha) for r,z in zip(f1,p1[name])])
   y=quality(f2,[merge_prob(r,z,alpha) for r,z in zip(f2,p2[name])])
   records.append({"model":name,"alpha":alpha,"fold1":x,"fold2":y})
 # No user-defined numerical success threshold. Paired benchmark comparison:
 # don't choose a model that worsens conditional log score in either period.
 # Retain every diagnostic, including models not selected.
 eligible=[a for a in records if a["fold1"]["tail_nll"]<=b1["tail_nll"] and a["fold2"]["tail_nll"]<=b2["tail_nll"] and
  a["fold1"]["capture_delta"]>=0 and a["fold2"]["capture_delta"]>=0]
 def score(a):return (min(a["fold1"]["capture_delta"],a["fold2"]["capture_delta"]),a["fold1"]["capture_delta"]+a["fold2"]["capture_delta"],
  a["fold1"]["true_ticket_mass_delta"]+a["fold2"]["true_ticket_mass_delta"],-a["fold1"]["tail_nll"]-a["fold2"]["tail_nll"])
 best=max(records,key=score)
 selected=max(eligible,key=score) if eligible else {"model":"baseline","alpha":0.,"fold1":b1,"fold2":b2}
 return selected,best,records,{"fold1":b1,"fold2":b2}
def pack(r,q,c,tail,add):
 chosen=tail[mass_prefix(q[tail],add)] if len(tail) else np.asarray([],int)
 base=tail[order(r["q_ticket"][tail])[:len(chosen)]]
 union=np.r_[c,chosen];bu=np.r_[c,base];y=r["target"]
 assert len(set(union))==len(union) and set(c)<=set(union) and len(union)==len(bu)
 # Save all alternatives as ranked hypotheses, plus diagnostic pool membership.
 # Not a purchase recommendation or a selected final count.
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"n":r["n"],"core_n":len(c),"added_n":len(chosen),"pool_n":len(union),
  "core_hit":bool(y[c].sum()>0),"hit":bool(y[union].sum()>0),"base_hit":bool(y[bu].sum()>0),
  "core_true_fraction":float(y[c].sum()),"true_fraction":float(y[union].sum()),"base_true_fraction":float(y[bu].sum()),
  "favorite_lost":r["favorite_lost"],"newly_captured":bool(y[union].sum()>0 and y[bu].sum()==0),
  "lost_vs_same_size":bool(y[union].sum()==0 and y[bu].sum()>0),
  "core":[list(r["cs"][i]) for i in c],"added":[list(r["cs"][i]) for i in chosen],
  "baseline_additions":[list(r["cs"][i]) for i in base],
  "addition_evidence":[{"ticket":list(r["cs"][i]),"prior":float(r["q_ticket"][i]),"learned":float(q[i]),
     "probability_ratio":float(q[i]/r["q_ticket"][i])} for i in chosen]}
def summary(rows):
 n=len(rows);fav=[r for r in rows if r["favorite_lost"]];miss=[r for r in rows if not r["core_hit"]]
 d=np.asarray([int(r["hit"])-int(r["base_hit"]) for r in rows]);days=sorted({r["date"] for r in rows});idx={k:i for i,k in enumerate(days)}
 ds=np.zeros(len(days));dn=np.zeros(len(days))
 for r,x in zip(rows,d):i=idx[r["date"]];ds[i]+=x;dn[i]+=1
 g=np.random.default_rng(SEED);ix=g.integers(0,len(days),(2000,len(days)));boot=ds[ix].sum(axis=1)/dn[ix].sum(axis=1)
 return {"races":n,"core_capture":float(np.mean([r["core_hit"] for r in rows])),"capture":float(np.mean([r["hit"] for r in rows])),
  "same_size_baseline_capture":float(np.mean([r["base_hit"] for r in rows])),"mean_core_size":float(np.mean([r["core_n"] for r in rows])),
  "mean_additional_size":float(np.mean([r["added_n"] for r in rows])),"mean_pool_size":float(np.mean([r["pool_n"] for r in rows])),
  "mean_fraction_of_universe":float(np.mean([r["pool_n"]/r["n"] for r in rows])),
  "newly_captured_vs_core":sum(r["hit"] and not r["core_hit"] for r in rows),"lost_vs_core":sum(r["core_hit"] and not r["hit"] for r in rows),
  "newly_captured_vs_same_size":sum(r["newly_captured"] for r in rows),"lost_vs_same_size":sum(r["lost_vs_same_size"] for r in rows),
  "capture_delta_day_bootstrap95":list(map(float,np.quantile(boot,[.025,.975]))),
  "mean_true_ticket_fraction":float(np.mean([r["true_fraction"] for r in rows])),"same_size_true_ticket_fraction":float(np.mean([r["base_true_fraction"] for r in rows])),
  "favorite_lost_races":len(fav),"favorite_lost_capture":float(np.mean([r["hit"] for r in fav])) if fav else None,
  "favorite_lost_same_size_capture":float(np.mean([r["base_hit"] for r in fav])) if fav else None,
  "core_missed_races":len(miss),"rescue_fraction":float(np.mean([r["hit"] for r in miss])) if miss else None,
  "same_size_rescue_fraction":float(np.mean([r["base_hit"] for r in miss])) if miss else None}
def evaluate(rows,probs,folder,save):
 result={}
 for ci,cm in enumerate(CORES):
  for am in ADDITIONS:
   name=f"core{cm}-add{am}";data=[pack(r,q,r["cores"][ci],r["tails"][ci],am) for r,q in zip(rows,probs)]
   m=summary(data);assert m["lost_vs_core"]==0
   result[name]=m
   if save:dump(folder/f"{name}.json",data)
 return result
def study(b):
 fs,manifest=j.load();fs=[[build(a,b) for a in f] for f in fs];f0,f1,f2,hold=fs
 print("DATA",b,manifest,"candidate rows",[sum(r["n"] for r in f) for f in fs],flush=True)
 m0,i0=fit(f0);p1=predict(f1,m0);del m0
 m1,i1=fit(f0+f1);p2=predict(f2,m1);del m1
 selected,best,records,base=freeze(f1,f2,p1,p2)
 folder=OUT/b;dump(folder/"frozen.json",{"selected":selected,"best_diagnostic":best,"grid":records,"baseline":base,"manifest":manifest,"fits":[i0,i1]})
 print("FROZEN",b,selected,"best diagnostic",best,flush=True)
 m2,i2=fit(f0+f1+f2);ph=predict(hold,m2)
 def selected_probs(rows,preds,record):
  return [r["q_ticket"] for r in rows] if record["model"]=="baseline" else [merge_prob(r,z,record["alpha"]) for r,z in zip(rows,preds[record["model"]])]
 qh=selected_probs(hold,ph,selected);qb=selected_probs(hold,ph,best)
 results={"selected":selected,"best_diagnostic":best,"fit":i2,"manifest":manifest,"quality_holdout":quality(hold,qh),"quality_baseline":quality(hold,[r["q_ticket"] for r in hold]),
  "validation1":evaluate(f1,selected_probs(f1,p1,selected),folder/"val1",True),
  "validation2":evaluate(f2,selected_probs(f2,p2,selected),folder/"val2",True),
  "holdout":evaluate(hold,qh,folder/"candidate_pools",True),
  "best_diagnostic_holdout":evaluate(hold,qb,folder/"diagnostic_pools",False),
  "limits":["No final ticket count, purchase decision, odds or return-based fitting.",
   "Mass profiles are research diagnostics, not acceptance thresholds or final sizes.",
   "Core is protected by construction; equal-size comparison is essential, no claim of improved capture merely from adding tickets.",
   "Historical holdout reused; earliest training seed uses V2 as V5 OOF unavailable.",
   "Direct ticket distributions; for wide normalized marginals represent expected share of true pairs, not independent event probabilities.",
   "If no learned model beats the earlier benchmark, baseline is retained and experimental candidates reported separately."]}
 # All candidates, scores and ranks are preserved separately for downstream learning.
 for name,rr,pp in (("validation1",f1,selected_probs(f1,p1,selected)),("validation2",f2,selected_probs(f2,p2,selected)),("holdout",hold,qh)):
  rankrows=[]
  for r,q in zip(rr,pp):
   prior_rank=np.empty(r["n"],int);prior_rank[order(r["q_ticket"])]=np.arange(r["n"])+1
   rankrows.append({"rid":r["rid"],"date":r["date"],"group":r["group"],"candidates":[{"ticket":list(r["cs"][i]),"prior":float(r["q_ticket"][i]),"learned":float(q[i]),"prior_rank":int(prior_rank[i]),"learned_rank":rank+1} for rank,i in enumerate(order(q))]})
  dump(folder/f"ranked_hypotheses_{name}.json",rankrows)
 dump(folder/"report.json",results);joblib.dump({"preprocessor":m2[:2],"coefficients":m2[2],"selected":selected},folder/"models.joblib",compress=3)
 print("COMPLETE",b,json.dumps({"selected":selected,"quality_holdout":results["quality_holdout"],"quality_baseline":results["quality_baseline"],"holdout":results["holdout"]},ensure_ascii=False),flush=True)
def selftest():
 q=np.array([.4,.3,.2,.1]);assert list(mass_prefix(q,.5))==[0,1]
 r={"rid":"a","date":"2026-01-01","group":"x","n":4,"q_ticket":q,"target":np.array([0,0,0,1.]),"favorite_lost":True,"cs":[(1,2),(1,3),(2,3),(3,4)]}
 c=mass_prefix(q,.5);t=np.setdiff1d(np.arange(4),c)
 a=pack(r,np.array([.3,.2,.1,.4]),c,t,.5)
 assert a["core_n"]==2 and a["added_n"]==1 and a["hit"] and not a["base_hit"] and set(map(tuple,a["core"]))=={(1,2),(1,3)}
 r["target"]=np.array([1.,0,0,0]);a=pack(r,np.array([.3,.2,.1,.4]),c,t,.5)
 assert a["core_hit"] and a["hit"] and a["base_hit"] and not a["lost_vs_same_size"]
 r["target"]=np.array([1/3,0,1/3,1/3]);a=pack(r,np.array([.3,.2,.1,.4]),c,t,.5)
 assert np.isclose(a["true_fraction"],2/3) and np.isclose(a["core_true_fraction"],1/3)
 print("V9 PROTECTED CORE SELFTEST PASSED",flush=True)
def combine():
 report={}
 for b in BETS:
  r=json.loads((Path("all_relevant")/f"relevant-{b}"/b/"report.json").read_text())
  assert all(x["lost_vs_core"]==0 and x["races"]==r["manifest"]["sizes"][-1] for x in r["holdout"].values())
  report[b]=r
  print("SUMMARY",b,r["selected"],"holdout",json.dumps(r["holdout"],ensure_ascii=False),flush=True)
 assert len({r["manifest"]["prepared_sha256"] for r in report.values()})==1
 dump(OUT/"summary.json",report);print("ALL V9 COMPLETE",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--bet",choices=BETS);p.add_argument("--self-test",action="store_true");p.add_argument("--combine",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.combine:combine()
 elif a.bet:study(a.bet)
 else:p.error("specify bet or combine")
