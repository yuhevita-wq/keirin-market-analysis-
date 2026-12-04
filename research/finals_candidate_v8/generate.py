"""V8: diverse proposal generation BEFORE pruning.
Learn conditional outcome distributions and complementary proposal experts.
No fixed final ticket count, no purchase decision, no payout training.
Evaluate entire candidate pools, with equal-size probability prefixes ONLY
as retrospective controls (never as generated candidate pools).
"""
import argparse, itertools, json, math, sys, time, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import joblib
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import importlib.util
P=Path(__file__).resolve().parents[1]/"finals_joint_v6"/"train.py"
spec=importlib.util.spec_from_file_location("joint_v6",P)
j=importlib.util.module_from_spec(spec);spec.loader.exec_module(j)
v=j.v
OUT=Path("proposal_output")
BETS=("wide","2shatan","2shafuku","3renpuku","3rentan")
SEED=1208
FAMILIES=("global","winner","pattern","winner_pattern","line","role","favorite_loses")
def dump(p,x):j.write(p,x)
def normalized(z):
 z=np.asarray(z,dtype=float);return z/max(float(z.sum()),1e-30)
def softmax(z):return np.exp(z-logsumexp(z))
def safe(z):return np.where(np.isfinite(z),z,0.)
def describe(a,feature_family=None):
 r=a["r"];es=r["es"];lm=r["lm"];cars=sorted(es);ix={c:i for i,c in enumerate(cars)}
 q=np.asarray(a["q"],float);p=np.asarray(a["p"],float);cs=np.asarray(a["c"],int)
 assert len(cs)==len(q)==len(p) and np.isclose(q.sum(),1)
 # All feasible podiums; no fixed axis, no score gate. A conditional group
 # describes a possible outcome, not a fact known about the target race.
 winner=np.asarray([ix[c] for c in cs[:,0]])
 pat=np.asarray(a["pat"],int)
 roles=np.asarray([[lm[c][1] for c in row] for row in cs],int)
 lines=np.asarray([[lm[c][0] for c in row] for row in cs],int)
 first=np.bincount(winner,weights=q,minlength=len(cars))
 fav=int(np.argmax(first))
 # Family group IDs use race-local category indices, never rider identity.
 group={
 "global":np.zeros(len(cs),int),
 "winner":winner,
 "pattern":pat,
 "winner_pattern":winner*5+pat,
 "line":lines[:,0],
 "role":roles[:,0]-1,
 "favorite_loses":(winner!=fav).astype(int)}
 # pre-race features available for each feasible podium.
 feats=[]
 score=np.array([v.num(es[c].get("score")) for c in cars]);avg=v.safe_mean(score)
 for i,c in enumerate(cs):
  row=[len(cars),len(set(lm[t][0] for t in cars)),math.log(max(p[i],1e-15)),math.log(max(q[i],1e-15)),q[i]-p[i],first[winner[i]],float(winner[i]==fav),*np.eye(5)[pat[i]],*roles[i],*lines[i]]
  for t in c:
   e=es[int(t)]
   row.extend([v.num(e.get("score"))-avg,*[v.num(e.get(f)) for f in ("age","term","b_count","s_count","win_rate","top2_rate","top3_rate")],lm[int(t)][1],lm[int(t)][2]])
  feats.append(row)
 x=np.column_stack((np.asarray(feats,np.float32),*[a["X"][k] for k in ("duel","line","role","residual","triple")])).astype(np.float32)
 # Add relative probabilities and context for each group. A row's label
 # is its actual outcome, never used in construction of these features.
 xx={};mass={}
 for f,g in group.items():
  m=np.bincount(g,weights=q);m0=np.bincount(g,weights=p,minlength=len(m))
  mass[f]=m
  if f!=feature_family:continue
  cond=q/np.maximum(m[g],1e-15);cond0=p/np.maximum(m0[g],1e-15)
  count=np.bincount(g,minlength=len(m))[g]
  xx[f]=np.column_stack((x,m[g],m0[g],np.log(np.maximum(cond,1e-15)),np.log(np.maximum(cond0,1e-15)),count,
     np.repeat(np.max(m),len(g)),np.repeat(-np.sum(m[m>0]*np.log(m[m>0])),len(g)))).astype(np.float32)
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"a":a,"cs":cs,"q":q,"p":p,"y":int(a["y"]),"g":group,"X":xx,"mass":mass,"favorite":fav}
def fit_family(rows,f,kind):
 # Conditional outcomes: learn within the realized group, where label is
 # one feasible podium; other groups are not falsely labeled impossible.
 # At inference every feasible group is evaluated.
 X=[];Y=[];W=[];counts=Counter()
 for r in rows:
  g=r["g"][f];mask=g==g[r["y"]];inds=np.flatnonzero(mask)
  x=r["X"][f][inds]
  y=(inds==r["y"]).astype(np.int8)
  if len(y)<2:counts["singleton"]+=1;continue
  X.append(x);Y.append(y);W.append(np.full(len(y),1/len(y)))
  counts["races"]+=1;counts["rows"]+=len(y);counts["positive"]+=1
 X=np.concatenate(X);Y=np.concatenate(Y);W=np.concatenate(W);W/=W.mean()
 if kind=="linear":
  model=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
    StandardScaler(),LogisticRegression(C=.04,max_iter=400))
  model.fit(X,Y,logisticregression__sample_weight=W)
  steps=int(model[-1].n_iter_[0])
 elif kind=="tree":
  model=HistGradientBoostingClassifier(max_iter=220,max_leaf_nodes=15,min_samples_leaf=90,
    learning_rate=.045,l2_regularization=12,early_stopping=False,max_bins=64,random_state=SEED)
  model.fit(X,Y,sample_weight=W);steps=int(model.n_iter_)
 else:raise ValueError(kind)
 print("FIT FAMILY",f,kind,dict(counts),"features",X.shape[1],"iterations",steps,flush=True)
 return model,{**counts,"features":X.shape[1],"iterations":steps}
def raw_scores(rows,f,model):
 out=[]
 for r in rows:
  z=model.decision_function(r["X"][f]);g=r["g"][f];q=r["q"]
  prob=np.zeros(len(q))
  for k in np.unique(g):
   m=g==k;prob[m]=softmax(z[m])
  out.append(prob)
 return out
def conditional_base(r,f):
 g=r["g"][f];q=r["q"];return q/np.maximum(r["mass"][f][g],1e-15)
def blend(r,f,z,alpha):
 p=(1-alpha)*conditional_base(r,f)+alpha*z
 for k in np.unique(r["g"][f]):assert np.isclose(p[r["g"][f]==k].sum(),1)
 return p
def nll(rows,f,p):
 return float(np.mean([-math.log(max(z[r["y"]],1e-15)) for r,z in zip(rows,p)]))
def choose_alpha(rows,f,z):
 opts=[]
 for alpha in (0.,.25,.5,.75,1.):
  pp=[blend(r,f,p,alpha) for r,p in zip(rows,z)]
  opts.append({"alpha":alpha,"nll":nll(rows,f,pp)})
 return min(opts,key=lambda a:a["nll"]),opts
def model_study(f,kind,fs,manifest):
 f0,f1,f2,hold=fs
 m0,i0=fit_family(f0,f,kind);z1=raw_scores(f1,f,m0)
 sel1,opts1=choose_alpha(f1,f,z1)
 m1,i1=fit_family(f0+f1,f,kind);z2=raw_scores(f2,f,m1)
 # freeze alpha using pooled earlier validation; no holdout result used.
 alphas=[]
 for alpha in (0.,.25,.5,.75,1.):
  p1=[blend(r,f,z,alpha) for r,z in zip(f1,z1)]
  p2=[blend(r,f,z,alpha) for r,z in zip(f2,z2)]
  alphas.append({"alpha":alpha,"nll":nll(f1+f2,f,p1+p2),"fold1":nll(f1,f,p1),"fold2":nll(f2,f,p2)})
 base=alphas[0];eligible=[x for x in alphas if x["fold1"]<=base["fold1"] and x["fold2"]<=base["fold2"]]
 chosen=min(eligible,key=lambda x:x["nll"])
 m2,i2=fit_family(f0+f1+f2,f,kind);zh=raw_scores(hold,f,m2)
 folder=OUT/f"{f}-{kind}";folder.mkdir(parents=True,exist_ok=True)
 # Save raw chronological predictions for proposal construction, not outcomes.
 joblib.dump({"ids":[[r["rid"] for r in z] for z in (f1,f2,hold)],"scores":[z1,z2,zh],"family":f,"kind":kind,"alpha":chosen["alpha"]},folder/"predictions.joblib",compress=3)
 joblib.dump({"model":m2,"family":f,"kind":kind,"alpha":chosen["alpha"]},folder/"model.joblib",compress=3)
 report={"family":f,"kind":kind,"fit":[i0,i1,i2],"validation":alphas,"selected":chosen,"baseline":base,
 "holdout_nll":nll(hold,f,[blend(r,f,z,chosen["alpha"]) for r,z in zip(hold,zh)]),
 "holdout_baseline_nll":nll(hold,f,[conditional_base(r,f) for r in hold]),"manifest":manifest}
 dump(folder/"report.json",report)
 print("EXPERT COMPLETE",f,kind,chosen,report["holdout_nll"],report["holdout_baseline_nll"],flush=True)
def ticket_maps(r):
 a=r["a"];maps={}
 for b in BETS:
  k,ordered,_=v.BETS[b]
  if b=="wide":lst=[tuple(sorted(t)) for c in r["cs"] for t in itertools.combinations(map(int,c),2)];width=3
  else:lst=[v.src.key(tuple(map(int,c[:k])),ordered) for c in r["cs"]];width=1
  tickets=sorted(set(lst));index={t:i for i,t in enumerate(tickets)}
  inc=np.asarray([index[t] for t in lst],int).reshape(-1,width)
  maps[b]=(tickets,inc)
 return maps
# These mass levels are candidate-generation settings, not fixed ticket counts.
# Every branch contributes according to its own conditional distribution.
PROFILES={
 "broad":(.50,.45,.025),
 "expanded":(.70,.60,.012),
 "very_broad":(.85,.75,.006)}
def credible(p,mass):
 order=np.argsort(-p,kind="stable");c=np.cumsum(p[order]);k=int(np.searchsorted(c,mass,side="left"))+1
 return order[:min(k,len(order))]
def generate(r,experts,profile):
 global_mass,conditional_mass,min_group_mass=PROFILES[profile]
 provenance=defaultdict(set)
 # Baseline global hypothesis plus learned conditional branches. No fixed
 # number of candidate tickets or final points. Do not discard a branch
 # because another branch supplied the same outcome.
 def add(idx,reason):
  for i in idx:provenance[int(i)].add(reason)
 add(credible(r["p"],global_mass),"V2:global")
 add(credible(r["q"],global_mass),"V5:global")
 for f in FAMILIES:
  g=r["g"][f];m=r["mass"][f];p0=conditional_base(r,f)
  branches=np.unique(g)
  # Every nontrivial winner/pattern/line/role branch with reasonable
  # probability. Preserve all global and favorite-loses branches.
  # Group-mass thresholds varied across profiles; no hard favorite rule.
  for group in branches:
   if f not in ("global","favorite_loses") and m[group]<min_group_mass:continue
   idx=np.flatnonzero(g==group)
   if not len(idx):continue
   add(idx[credible(p0[idx],conditional_mass)],f"base:{f}:{group}")
   for kind in ("linear","tree"):
    p=experts[f,kind]
    add(idx[credible(p[idx],conditional_mass)],f"learned:{f}:{kind}:{group}")
 return provenance
def pool_metrics(rows):
 n=len(rows);h=np.asarray([x["hit"] for x in rows],float);c=np.asarray([x["pool_size"] for x in rows],float)
 frac=np.asarray([x["pool_fraction"] for x in rows],float);base=np.asarray([x["equal_size_top_probability_hit"] for x in rows],float)
 fav=np.asarray([x["favorite_lost"] for x in rows],bool)
 return {"races":n,"hit_count":int(h.sum()),"capture_rate":float(h.mean()),"mean_pool_size":float(c.mean()),"median_pool_size":float(np.median(c)),
  "pool_size_p10_p90":list(map(float,np.quantile(c,[.1,.9]))),"mean_fraction_of_universe":float(frac.mean()),
  "equal_size_probability_capture":float(base.mean()),"equal_size_capture_delta":float((h-base).mean()),
  "mean_winner_branches":float(np.mean([x["winner_branches"] for x in rows])),
  "mean_patterns":float(np.mean([x["patterns"] for x in rows])),
  "favorite_lost_races":int(fav.sum()),"favorite_lost_capture":float(h[fav].mean()) if fav.any() else None,
  "favorite_lost_equal_size_baseline":float(base[fav].mean()) if fav.any() else None,
  "newly_captured_vs_equal_size":int(((h==1)&(base==0)).sum()),"lost_vs_equal_size":int(((h==0)&(base==1)).sum()),
  "mean_learned_only_tickets":float(np.mean([x["learned_only_ticket_count"] for x in rows])),
  "learned_only_capture_count":sum(x["learned_only_true_ticket"] for x in rows)}
def summarize_bet(r,prov,b,maps):
 tickets,inc=maps[b];chosen=np.unique(inc[list(prov)].ravel());assert len(chosen)>0
 hit=bool(np.isin(inc[r["y"]],chosen).any())
 marginal=np.bincount(inc.ravel(),weights=np.repeat(r["q"],inc.shape[1]),minlength=len(tickets))
 top=np.argsort(-marginal,kind="stable")[:len(chosen)]
 base=bool(np.isin(inc[r["y"]],top).any())
 selected_scenarios=np.flatnonzero(np.isin(inc,chosen).any(axis=1))
 # Provenance identifies originating podium hypotheses for each ticket.
 reasons=defaultdict(set)
 for i,why in prov.items():
  for t in inc[i]:reasons[int(t)].update(why)
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"pool_size":len(chosen),"universe":len(tickets),
  "pool_fraction":len(chosen)/len(tickets),"hit":int(hit),"equal_size_top_probability_hit":int(base),
  "favorite_lost":bool(r["g"]["winner"][r["y"]]!=r["favorite"]),"winner_branches":len(np.unique(r["g"]["winner"][selected_scenarios])),
  "patterns":len(np.unique(r["g"]["pattern"][selected_scenarios])),
  "candidate_tickets":[{"ticket":list(tickets[t]),"sources":sorted(reasons[int(t)])} for t in chosen],
  "true_ticket_present":bool(hit),"podium_pool_size":len(prov),"podium_universe":len(r["q"]),
  "learned_only_ticket_count":sum(all(w.startswith("learned:") for w in why) for why in reasons.values()),
  "learned_only_true_ticket":bool(any(int(t) in reasons and all(w.startswith("learned:") for w in reasons[int(t)]) for t in inc[r["y"]]) and not any(int(t) in reasons and any(not w.startswith("learned:") for w in reasons[int(t)]) for t in inc[r["y"]]))}
def combine(fs,manifest):
 f0,f1,f2,hold=fs
 rows=[f1,f2,hold];experts={};reports={}
 for f in FAMILIES:
  for kind in ("linear","tree"):
   path=Path("all_experts")/f"expert-{f}-{kind}"/f"{f}-{kind}"
   z=joblib.load(path/"predictions.joblib");report=json.loads((path/"report.json").read_text())
   assert z["ids"]==[[r["rid"] for r in rr] for rr in rows] and report["manifest"]==manifest
   experts[f,kind]=z;reports[f"{f}-{kind}"]=report
 dump(OUT/"expert_reports.json",reports)
 # Evaluate all profiles, no optimization of candidate-pool width. Record
 # the complete pool and provenance for downstream pruning experiments.
 summary={}
 for profile in PROFILES:
  allrows={b:[] for b in BETS};sums={}
  for fold,rr in enumerate(rows):
   result={b:[] for b in BETS}
   for i,r in enumerate(rr):
    ex={(f,k):blend(r,f,z["scores"][fold][i],z["alpha"]) for (f,k),z in experts.items()}
    prov=generate(r,ex,profile);maps=ticket_maps(r)
    for b in BETS:result[b].append(summarize_bet(r,prov,b,maps))
   name=("validation1","validation2","historical_holdout")[fold]
   for b in BETS:
    allrows[b].extend(result[b])
    dump(OUT/profile/name/f"{b}_candidate_pools.json",result[b])
   sums[name]={b:pool_metrics(result[b]) for b in BETS}
   print("POOL",profile,name,json.dumps(sums[name],ensure_ascii=False),flush=True)
  summary[profile]=sums
 dump(OUT/"summary.json",{"manifest":manifest,"profiles":summary,"expert_reports":reports,
 "limits":["Candidate pools only, not final purchase tickets, no return or count optimization.",
 "Conditional experts use race-local scenario groups; group mass comes from V5 and is not a newly learned group-probability model.",
 "Historical holdout has been previously inspected; earliest seed uses V2 probabilities.",
 "Equal-size probability prefix is a diagnostic comparator, never a candidate-pool sizing rule.",
 "Group mass floors and conditional mass profiles are explicit research design settings, not learned thresholds.",
 "No payout or odds inputs. Candidate recall is not profit; broad pools may approach the full universe."]})
 print("ALL PROPOSAL STUDIES COMPLETE",flush=True)
def selftest():
 p=np.array([.4,.3,.2,.1]);assert list(credible(p,.5))==[0,1];assert len(credible(p,.99))==4
 g=np.array([0,0,1,1]);q=np.array([.4,.1,.2,.3]);r={"g":{"winner":g},"q":q,"mass":{"winner":np.array([.5,.5])}}
 assert np.allclose(conditional_base(r,"winner"),[.8,.2,.4,.6])
 assert np.allclose(blend(r,"winner",np.array([.4,.6,.2,.8]),.5),[.6,.4,.3,.7])
 print("PROPOSAL SELFTEST PASSED",flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument("--family",choices=FAMILIES);p.add_argument("--kind",choices=("linear","tree"));p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest();return
 fs,manifest=j.load();fs=[[describe(r,a.family if not a.combine else None) for r in f] for f in fs]
 print("DATA",manifest,"podium_rows",[sum(len(r["q"]) for r in f) for f in fs],flush=True)
 if a.combine:combine(fs,manifest)
 elif a.family and a.kind:model_study(a.family,a.kind,fs,manifest)
 else:p.error("specify family/kind or combine")
if __name__=="__main__":main()
