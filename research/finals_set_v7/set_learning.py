"""V7 fixed-cardinality set learning. No point selection, skipping, or payout labels.
Train whole-set binary outcome models and within-race pairwise preferences.
Search non-prefix sets by joint-event coverage, diverse proposals and exchanges.
All evaluation uses matched races and exactly the same number of distinct tickets."""
import argparse,sys,math,time,json,itertools,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.special import expit
import importlib.util
P=Path(__file__).resolve().parents[1]/"finals_joint_v6"/"train.py"
spec=importlib.util.spec_from_file_location("joint_v6",P)
j=importlib.util.module_from_spec(spec);spec.loader.exec_module(j)
v=j.v
OUT=Path("set_output")
BETS=("wide","2shatan","2shafuku","3renpuku","3rentan")
# Research grid, NOT final count choice. Each k has independent models.
COUNTS={"wide":list(range(2,9)),"2shatan":list(range(2,11)),
 "2shafuku":list(range(2,9)),"3renpuku":list(range(2,13)),
 "3rentan":list(range(2,13))+[15,18,20]}
SEED=1207
N_RANDOM=48
def dump(p,x):j.write(p,x)
def rng_for(r,k,phase):
 return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{SEED}|{r['rid']}|{k}|{phase}".encode()).digest()[:8],"little"))
def normalize(p):return np.asarray(p,float)/max(float(np.sum(p)),1e-30)
def key(s):return tuple(sorted(map(int,s)))
def enrich(a,b):
 r=j.build(a,b);n=r["n"];scenarios=len(r["q"])
 r["bet"]=b
 r["inc"]=np.zeros((n,scenarios),bool)
 for t in range(r["hits"].shape[1]):r["inc"][r["hits"][:,t],np.arange(scenarios)]=True
 assert np.all(r["inc"].sum(axis=0)==r["hits"].shape[1])
 # Event projection includes actual line pattern and first rider of every
 # possible podium, not the observed winner. Only pre-race features below.
 cars=sorted(a["r"]["es"]);caridx={c:i for i,c in enumerate(cars)}
 pat=np.asarray(a["pat"],int);win=np.asarray([caridx[c[0]] for c in a["c"]])
 r["event"]=np.column_stack((r["p"],r["q"],r["q"][:,None]*np.eye(5)[pat],
                              r["q"][:,None]*np.eye(9)[win])).astype(np.float32)
 r["event_mass"]=r["inc"].astype(np.float32)@r["event"]
 r["rider"]=np.eye(9,dtype=np.float32)[r["car_ix"]].sum(axis=1)
 r["heads"]=np.eye(9,dtype=np.float32)[r["car_ix"][:,0]] if v.BETS[b][1] else np.zeros((n,9),np.float32)
 line=np.eye(int(r["line_keys"].max())+1,dtype=np.float32)[r["line_keys"]]
 r["linehot"]=line
 r["pair_overlap"]=r["rider"]@r["rider"].T
 # Use all V6 ticket descriptors (which include V5 role-history summaries).
 # Stable missing-value flags preserve unavailable history instead of imputing wins.
 x=r["X"];good=np.isfinite(x)
 # Compress extreme raw values without fitting on future observations.
 xx=np.sign(np.where(good,x,0))*np.log1p(np.abs(np.where(good,x,0)))
 r["ticket_features"]=np.column_stack((xx,good.astype(np.float32))).astype(np.float32)
 r["base_orders"]={
  "v2":j.simple(r["p0"]),"v5":j.simple(r["p5"]),
  "consensus":j.simple(np.sqrt(np.maximum(r["p0"]*r["p5"],0))),
  "rider025":j.spread(r,r["p5"],.25,"rider"),"rider1":j.spread(r,r["p5"],1.,"rider"),
  "line025":j.spread(r,r["p5"],.25,"line"),"line1":j.spread(r,r["p5"],1.,"line")}
 if b=="wide":
  r["base_orders"].update(union_v2=j.union(r,r["p"]),union_v5=j.union(r,r["q"]))
 return r
def coverage(r,sets):
 # For exclusive ticket events (four bet types), probabilities add exactly.
 # For wide, union of covered podiums avoids counting the same event twice.
 if r["bet"]!="wide":return r["event_mass"][sets].sum(axis=1)
 union=r["inc"][sets].any(axis=1)
 return union.astype(np.float32)@r["event"]
def describe(r,sets):
 sets=np.asarray(sets,np.int32)
 if sets.ndim==1:sets=sets[None,:]
 k=sets.shape[1];assert k>=2
 ev=coverage(r,sets);assert np.all(ev[:,:2]<=1.0001)
 # Per-ticket descriptor aggregates, not just total predicted probability.
 tx=r["ticket_features"][sets]
 p0=r["p0"][sets];p5=r["p5"][sets]
 rcount=r["rider"][sets].sum(axis=1);heads=r["heads"][sets].sum(axis=1)
 line=r["linehot"][sets].sum(axis=1)
 ii,jj=np.triu_indices(k,1)
 ov=r["pair_overlap"][sets[:,ii],sets[:,jj]]
 same_line=(r["line_keys"][sets[:,ii]]==r["line_keys"][sets[:,jj]])
 def shape(z):
  z=z/k
  return np.column_stack((z.max(axis=1),(z>0).sum(axis=1),np.square(z).sum(axis=1),
                          np.sort(z,axis=1)[:,-min(3,z.shape[1]):].sum(axis=1)))
 def probshape(p):
  return np.column_stack((p.sum(axis=1),p.mean(axis=1),p.min(axis=1),p.max(axis=1),p.std(axis=1),
                          np.square(p).sum(axis=1)))
 feats=np.column_stack((np.repeat(r["ctx"][None,:],len(sets),axis=0),ev,
   probshape(p0),probshape(p5),p0.sum(axis=1)-ev[:,0],p5.sum(axis=1)-ev[:,1],
   shape(rcount),shape(heads),shape(line),ov.mean(axis=1),ov.max(axis=1),ov.min(axis=1),
   (ov==0).mean(axis=1),(ov>=2).mean(axis=1),same_line.mean(axis=1),
   tx.mean(axis=1),tx.std(axis=1),tx.max(axis=1),tx.min(axis=1)))
 assert np.isfinite(feats).all()
 return feats.astype(np.float32),np.clip(ev[:,1],0,1)
def labels(r,sets):
 # Sole training target: at least one ticket covers actual podium.
 return r["inc"][np.asarray(sets),r["true"]].any(axis=1).astype(np.int8)
def proposals(r,k,phase):
 n=r["n"];assert 2<=k<=n;g=rng_for(r,k,phase)
 seen={}
 def add(s):
  t=key(s)
  if len(t)==k and len(set(t))==k:seen[t]=None
 for order in r["base_orders"].values():add(order[:k])
 # Include alternatives across entire feasible candidate universe, not top-N prefixes.
 # Ticket draws differ by temperature and by distributional family.
 for p in (r["p0"],r["p5"],np.sqrt(np.maximum(r["p0"]*r["p5"],0))):
  for temp in (.5,1.,2.,4.):
   weight=normalize(np.maximum(p,1e-12)**(1/temp))
   for _ in range(N_RANDOM//12):add(g.choice(n,k,replace=False,p=weight))
 # Structured perturbations of top sets: choose 1 to k exchanges.
 for order in r["base_orders"].values():
  s=order[:k];rest=np.setdiff1d(np.arange(n),s)
  for cnt in (1,min(2,k),max(1,k//2)):
   cnt=min(cnt,len(rest));keep=np.delete(s,g.choice(k,cnt,replace=False))
   if cnt:
    for p in (r["p5"],np.ones(n)):
     add(np.r_[keep,g.choice(rest,cnt,replace=False,p=normalize(np.maximum(p[rest],1e-12)))])
 # Non-prefix proposals using random head / line group quotas. No quota imposed on final choice.
 for _ in range(8):
  bias=g.lognormal(0,1.1,size=r["linehot"].shape[1]);weights=np.maximum(r["p5"],1e-12)*bias[r["line_keys"]]
  add(g.choice(n,k,replace=False,p=normalize(weights)))
 return np.asarray(list(seen),np.int32)
def fit(rows,k):
 xs=[];ys=[];ws=[];groups=[];sample_counts=[];covs=[];start=time.monotonic()
 for r in rows:
  S=proposals(r,k,"train");X,p=describe(r,S);y=labels(r,S)
  groups.append((X,y,p));xs.append(X);ys.append(y);ws.append(np.full(len(y),1/len(y)))
  sample_counts.append(len(y));covs.append(float(y.mean()))
 X=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws);w/=w.mean()
 if len(np.unique(y))<2:raise RuntimeError("no positive or negative sets")
 # Independent binary whole-set models, same k throughout.
 log=make_pipeline(StandardScaler(),LogisticRegression(C=.03,max_iter=500))
 log.fit(X,y,logisticregression__sample_weight=w)
 tree=HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=15,min_samples_leaf=120,
      l2_regularization=15,learning_rate=.045,early_stopping=False,max_bins=64,random_state=SEED)
 tree.fit(X,y,sample_weight=w)
 # Direct same-race same-k comparison. A hit-set beats a miss-set. Hard
 # negatives are matched on base coverage to learn deviations from probability order.
 D=[];Y=[];W=[];usable=0
 for ix,(xx,yy,pp) in enumerate(groups):
  pos=np.flatnonzero(yy==1);neg=np.flatnonzero(yy==0)
  if not len(pos) or not len(neg):continue
  usable+=1;g=np.random.default_rng(SEED+ix);delta=[]
  for _ in range(20):
   u=int(g.choice(pos));nearest=neg[np.argsort(np.abs(pp[neg]-pp[u]))[:min(8,len(neg))]]
   z=int(g.choice(nearest if _%2==0 else neg));delta.append(xx[u]-xx[z])
  d=np.asarray(delta,np.float32);D.extend([d,-d]);Y.extend([np.ones(len(d),np.int8),np.zeros(len(d),np.int8)]);W.extend([np.full(len(d),1/(2*len(d)))]*2)
 if usable<20:raise RuntimeError(f"insufficient comparable races {usable}")
 pair=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=.03,max_iter=500,fit_intercept=False))
 dx=np.concatenate(D);dy=np.concatenate(Y);dw=np.concatenate(W);dw/=dw.mean()
 pair.fit(dx,dy,logisticregression__sample_weight=dw)
 info={"races":len(rows),"set_examples":len(y),"positive_sets":int(y.sum()),"features":X.shape[1],"mean_sets_per_race":float(np.mean(sample_counts)),
  "races_with_hit_and_miss_sets":usable,"pairwise_examples":len(dy),"logistic_iterations":int(log[-1].n_iter_[0]),"tree_iterations":int(tree.n_iter_),"pairwise_iterations":int(pair[-1].n_iter_[0]),"seconds":time.monotonic()-start}
 print("SET FIT",rows[0]["bet"],k,info,flush=True)
 return {"log":log,"tree":tree,"pair":pair},info
METHODS=("v2","v5","coverage","proposal_log","proposal_tree","proposal_pair","exchange_log","exchange_tree","exchange_pair","exchange_blend")
LEARNED=METHODS[3:]
def scores(model,X,p):
 z=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
 l=model["log"].decision_function(X);t=model["tree"].decision_function(X)
 rank=model["pair"].decision_function(X)
 # Pairwise objective has arbitrary location, but ranking is valid within race.
 # Blends use centered/scaled scores within the candidate set; stable exchange
 # uses absolute logit offsets from calibrated binary models.
 return {"coverage":p,"log":l,"tree":t,"pair":rank,"blend":.5*z+.25*l+.25*t}
def score_one(model,X,p,mode):
 if mode=="log":return model["log"].decision_function(X)
 if mode=="tree":return model["tree"].decision_function(X)
 if mode=="pair":return model["pair"].decision_function(X)
 z=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
 return .5*z+.25*model["log"].decision_function(X)+.25*model["tree"].decision_function(X)
def exchange(r,k,S,model,mode,phase):
 # Budgeted beam search, not just a prefix or a single greedy path.
 # At every round every position can be replaced by any unselected ticket.
 # High-probability and random replacements plus occasional double exchanges.
 # Large spaces are sampled rather than falsely claimed exhaustive.
 g=rng_for(r,k,phase+mode)
 X,p=describe(r,S);sc=score_one(model,X,p,mode)
 order=np.argsort(-sc,kind="stable")
 beam=[key(S[i]) for i in order[:3]]
 best=beam[0];bestscore=float(sc[order[0]]);visited=set(map(key,S));evaluated=len(S)
 n=r["n"];universe=np.arange(n)
 for round_i in range(3):
  cand={}
  for a in beam:
   rest=np.setdiff1d(universe,a)
   if not len(rest):continue
   high=rest[np.argsort(-r["p5"][rest],kind="stable")[:min(12,len(rest))]]
   # Reserve slots for every position of every beam member.
   for i in range(k):
    prefix=a[:i]+a[i+1:]
    choices=np.unique(np.r_[g.choice(high,min(2,len(high)),replace=False),
                          g.choice(rest,min(3,len(rest)),replace=False)])
    for z in choices:
     t=key(prefix+(int(z),))
     if t not in visited:cand[t]=None
   # Multi-position moves can cross local maxima; no forced diversity.
   for _ in range(12):
    cnt=min(2,len(rest),k)
    keep=np.delete(np.asarray(a),g.choice(k,cnt,replace=False))
    t=key(np.r_[keep,g.choice(rest,cnt,replace=False,p=normalize(np.maximum(r["p5"][rest],1e-12)))])
    if t not in visited:cand[t]=None
  if not cand:break
  cc=list(cand)
  # Fixed computational budget; all tickets remain eligible through random
  # draws. Record actual evaluated sets, not a theoretical search count.
  if len(cc)>224:cc=[cc[i] for i in sorted(g.choice(len(cc),224,replace=False))]
  vals=[]
  for start in range(0,len(cc),64):
   A=np.asarray(cc[start:start+64],np.int32);xx,pp=describe(r,A)
   vals.extend(score_one(model,xx,pp,mode).tolist())
  evaluated+=len(cc);visited.update(cc)
  order=np.argsort(-np.asarray(vals),kind="stable")
  new=[cc[i] for i in order[:3]]
  if vals[order[0]]>bestscore+1e-8:best=new[0];bestscore=float(vals[order[0]])
  # Continue exploring alternate beams even if a round has no improvement.
  beam=[best]+[a for a in new if a!=best][:2]
 return best,evaluated
def predict(rows,k,models,phase):
 records={m:[] for m in METHODS};audit=Counter();start=time.monotonic()
 for i,r in enumerate(rows):
  S=proposals(r,k,phase);X,p=describe(r,S);sc=scores(models,X,p)
  ss={"v2":key(r["base_orders"]["v2"][:k]),"v5":key(r["base_orders"]["v5"][:k]),
      "coverage":key(S[int(np.argmax(sc["coverage"]))])}
  # Exclusive ticket events: v5 top-k is exact maximum predicted coverage.
  if r["bet"]!="wide":
   assert float(coverage(r,np.asarray([ss["coverage"]]))[0,1])<=float(coverage(r,np.asarray([ss["v5"]]))[0,1])+1e-5
  for name in ("log","tree","pair"):ss["proposal_"+name]=key(S[int(np.argmax(sc[name]))])
  for name in ("log","tree","pair","blend"):
   s,n=exchange(r,k,S,models,name,phase);ss["exchange_"+name]=s;audit["evaluated_"+name]+=n
  audit["proposal_sets"]+=len(S)
  for m,s in ss.items():
   assert len(s)==k and len(set(s))==k and min(s)>=0 and max(s)<r["n"]
   aa=np.asarray(s);h=int(labels(r,aa[None,:])[0]);xx,pp=describe(r,aa[None,:])
   # Actual payout read only here, after selection. No payout enters a feature.
   pay=float(r["pay"][aa].sum()) if np.isfinite(r["pay"]).all() else None
   records[m].append({"rid":r["rid"],"date":r["date"],"group":r["group"],"k":k,"hit":h,"payout":pay,
       "predicted_coverage":float(pp[0]),"set_probability_log":float(models["log"].predict_proba(xx)[0,1]),
       "set_probability_tree":float(models["tree"].predict_proba(xx)[0,1]),"tickets":[list(r["cs"][t]) for t in s]})
  if (i+1)%100==0:print("PREDICT PROGRESS",r["bet"],k,phase,i+1,len(rows),dict(audit),flush=True)
 print("PREDICT COMPLETE",rows[0]["bet"],k,phase,len(rows),dict(audit),"seconds",time.monotonic()-start,flush=True)
 return records,dict(audit)
def metrics(rows,b):
 n=len(rows);k=rows[0]["k"];assert all(r["k"]==k for r in rows)
 h=np.array([r["hit"] for r in rows],float);valid=[r for r in rows if r["payout"] is not None]
 stake=100*k*len(valid);pay=sum(r["payout"] for r in valid);rebate=0 if b=="wide" else .05
 result={"races":n,"cash_races":len(valid),"k":k,"hit_count":int(h.sum()),"hit_rate":float(h.mean()),"mean_predicted_coverage":float(np.mean([r["predicted_coverage"] for r in rows])),
  "stake":stake,"payout":pay,"points":rebate*stake,"profit":pay-(1-rebate)*stake,
  "roi_with_points":100*(pay+rebate*stake)/stake if stake else None,
  "roi_without_largest_payout":100*(pay-max(r["payout"] for r in valid)+rebate*stake)/stake if stake else None}
 for cal in ("set_probability_log","set_probability_tree","predicted_coverage"):
  p=np.clip(np.asarray([r[cal] for r in rows]),1e-7,1-1e-7);result[cal+"_brier"]=float(np.mean((p-h)**2));result[cal+"_nll"]=float(np.mean(-h*np.log(p)-(1-h)*np.log1p(-p)))
 return result
def compare(rows,base,b):
 assert [(r["rid"],r["k"]) for r in rows]==[(r["rid"],r["k"]) for r in base]
 days=sorted({r["date"] for r in rows});idx={d:i for i,d in enumerate(days)}
 diff=np.zeros(len(days));cash=np.zeros(len(days));n=np.zeros(len(days));nc=np.zeros(len(days))
 gains=losses=0
 for a,z in zip(rows,base):
  i=idx[a["date"]];h=a["hit"]-z["hit"];diff[i]+=h;n[i]+=1
  gains+=h==1;losses+=h==-1
  if a["payout"] is not None and z["payout"] is not None:cash[i]+=a["payout"]-z["payout"];nc[i]+=1
 g=np.random.default_rng(SEED);sample=g.integers(0,len(days),(2000,len(days)))
 dh=diff[sample].sum(axis=1)/n[sample].sum(axis=1)
 denom=nc[sample].sum(axis=1);dc=cash[sample].sum(axis=1)/np.maximum(denom,1)
 return {"new_hits":gains,"lost_hits":losses,"hit_delta":float(diff.sum()/n.sum()),"hit_delta_day_bootstrap95":list(map(float,np.quantile(dh,[.025,.975]))),
         "profit_delta":float(cash.sum()),"profit_delta_per_race_day_bootstrap95":list(map(float,np.quantile(dc,[.025,.975])))}
def study(b,k,fs,manifest):
 t0=time.monotonic();f0,f1,f2,hold=fs
 # Fixed k across all races. Fail instead of silently reducing or excluding.
 assert min(r["n"] for f in fs for r in f)>=k
 m0,i0=fit(f0,k);p1,a1=predict(f1,k,m0,"val1")
 m1,i1=fit(f0+f1,k);p2,a2=predict(f2,k,m1,"val2")
 val={}
 for method in METHODS:
  x,y=p1[method],p2[method]
  val[method]={"fold1":metrics(x,b),"fold2":metrics(y,b),"pooled":metrics(x+y,b),
               "comparison_v5":compare(x+y,p1["v5"]+p2["v5"],b)}
 # Choose per k, no k comparison or purchase decision. Require both folds'
 # hit count not worse than V5 and a strict pooled improvement.
 def eligible(m):
  a=val[m];z=val["v5"];return a["fold1"]["hit_count"]>=z["fold1"]["hit_count"] and a["fold2"]["hit_count"]>=z["fold2"]["hit_count"] and a["pooled"]["hit_count"]>z["pooled"]["hit_count"]
 winners=[m for m in LEARNED if eligible(m)]
 # No selection by payout; purely learns decision coverage. Cash diagnostics separate.
 candidate=max(LEARNED,key=lambda m:(min(val[m]["fold1"]["hit_rate"]-val["v5"]["fold1"]["hit_rate"],val[m]["fold2"]["hit_rate"]-val["v5"]["fold2"]["hit_rate"]),val[m]["pooled"]["hit_rate"]))
 chosen=max(winners,key=lambda m:val[m]["pooled"]["hit_rate"]) if winners else "v5"
 frozen={"bet":b,"k":k,"method":chosen,"best_learned_candidate":candidate,"validation_passed_methods":winners,"validation":val,
  "selection":"same-k hit rate; require no degradation in either time fold and pooled improvement; payout never used in model or selection",
  "fit":[i0,i1],"search":[a1,a2],"manifest":manifest}
 folder=OUT/b/str(k);dump(folder/"frozen.json",frozen)
 print("FROZEN",b,k,chosen,candidate,"validation",val[chosen]["pooled"]["hit_rate"],val["v5"]["pooled"]["hit_rate"],flush=True)
 # After freezing, one final fit. Report all methods as diagnostics; no holdout reselection.
 m2,i2=fit(f0+f1+f2,k);ph,ah=predict(hold,k,m2,"hold")
 report={m:{"metrics":metrics(ph[m],b),"comparison_v5":compare(ph[m],ph["v5"],b),
   "groups":{g:metrics([r for r in ph[m] if r["group"]==g],b) for g in sorted({r["group"] for r in ph[m]})}} for m in METHODS}
 primary=report[chosen];base=report["v5"];learn=report[candidate]
 result={"frozen":frozen,"final_fit":i2,"final_search":ah,"holdout":report,"chosen_method":chosen,
  "chosen_improves_holdout_hit":primary["metrics"]["hit_count"]>base["metrics"]["hit_count"],
  "chosen_improves_holdout_profit":primary["metrics"]["profit"]>base["metrics"]["profit"],
  "seconds":time.monotonic()-t0,
  "limits":["Fixed k research only. All usable finals, all five separate bets. No selection between k or race skipping.",
   "All feasible tickets eligible; finite proposal and local exchange search is not exhaustive global subset enumeration.",
   "Prior calibrated probability is optimal for exclusive events if correct; deviations must beat same-k benchmark out of sample.",
   "Historical 2026H2 holdout has been inspected before; not a new untouched test. Earliest seed uses V2 not V5 corrected OOF.",
   "No pre-deadline odds input or payout learning. Profit is a retrospective diagnostic, not optimized or guaranteed.",
   "Set-hit model calibration is diagnostic; no independent confidence deployment or final point policy."]}
 dump(folder/"report.json",result);dump(folder/"holdout_sets.json",ph)
 joblib.dump({"models":m2,"frozen":frozen},folder/"models.joblib",compress=3)
 print("COMPLETE",b,k,chosen,"baseline",base["metrics"],"chosen",primary["metrics"],"best_learned",candidate,learn["metrics"],flush=True)
def selftest():
 # Hand-built overlapping wide events and disjoint exclusive events:
 # union 0.7, not 1.0, and exactly two distinct tickets.
 r={"bet":"wide","inc":np.array([[1,1,0],[0,1,0],[0,0,1]],bool),"event":np.array([[.4,.4],[.3,.3],[.3,.3]],np.float32),"true":1}
 S=np.array([[0,1],[0,2],[1,2]])
 assert np.allclose(coverage(r,S)[:,1],[.7,1.,.6])
 assert np.array_equal(labels(r,S),[1,1,1])
 r["bet"]="2shatan";r["inc"]=np.eye(3,dtype=bool);r["event_mass"]=r["event"].copy()
 assert np.allclose(coverage(r,S)[:,1],[.7,.7,.6])
 assert np.array_equal(labels(r,S),[1,0,1])
 print("SET SELFTEST PASSED",flush=True)
def main(b,k):
 fs,manifest=j.load();rows=[[enrich(a,b) for a in f] for f in fs]
 print("DATA",b,k,manifest,"feasible tickets",[(min(r["n"] for r in f),max(r["n"] for r in f)) for f in rows],flush=True)
 study(b,k,rows,manifest)
def combine():
 output={}
 for b,ks in COUNTS.items():
  output[b]={}
  for k in ks:
   r=json.loads((Path("all_sets")/f"set-{b}-{k}"/b/str(k)/"report.json").read_text())
   f=r["frozen"];assert f["bet"]==b and f["k"]==k
   z=r["holdout"];assert all(x["metrics"]["races"]==324 and x["metrics"]["k"]==k for x in z.values())
   output[b][str(k)]={"chosen":r["chosen_method"],"best_learned":f["best_learned_candidate"],"validation_passed":f["validation_passed_methods"],
    "baseline":z["v5"],"selected":z[r["chosen_method"]],"candidate":z[f["best_learned_candidate"]],
    "fit_examples":sum(x["set_examples"] for x in f["fit"]+[r["final_fit"]]),"pairwise_examples":sum(x["pairwise_examples"] for x in f["fit"]+[r["final_fit"]]),
    "search":f["search"]+[r["final_search"]],"validation":f["validation"],"all_holdout_methods":z}
   print("SUMMARY",b,k,r["chosen_method"],z["v5"]["metrics"]["hit_rate"],z[r["chosen_method"]]["metrics"]["hit_rate"],z["v5"]["metrics"]["roi_with_points"],z[r["chosen_method"]]["metrics"]["roi_with_points"],flush=True)
 dump(OUT/"summary.json",output)
 print("ALL FIXED COUNT STUDIES COMPLETE",sum(map(len,output.values())),flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--bet",choices=BETS);p.add_argument("--k",type=int);p.add_argument("--self-test",action="store_true");p.add_argument("--combine",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.combine:combine()
 elif a.bet and a.k in COUNTS[a.bet]:main(a.bet,a.k)
 else:p.error("valid bet and fixed k required")
