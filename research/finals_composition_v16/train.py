"""V16: additional 3rentan composition and adaptive size learning.
Frozen V2/V5/V9/V10 forecasts. V11 equal 100-yen allocation for comparison.
No V12-V15 fallback routes, no change to production, no skip or one ticket.
Learn set-level hit/return from diverse structural proposals and choose
composition + count jointly. Final holdout previously used, not fresh.
"""
import argparse,hashlib,itertools,json,math,time,warnings
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import importlib.util
P=Path(__file__).resolve().parents[1]/"finals_allocation_v11/train.py"
spec=importlib.util.spec_from_file_location("allocation_v11",P)
v11=importlib.util.module_from_spec(spec);spec.loader.exec_module(v11)
v=v11.v
OUT=Path("composition_output")
B="3rentan";SEED=1612
COUNTS=(2,3,4,5,6,7,8,9,10,12,15,18,20)
# Reward is measured in 100-yen units, with 5% rebate assumed.
# Hit bonus is a diagnostic tradeoff, not a user-imposed fixed target.
BONUSES=(0.,1.,2.,4.,8.,16.,32.)
COSTS=(.95,1.15,1.5)
MODES=("direct95","direct99","factor","blend","additive")
def dump(p,x):v.dump(p,x)
def norm(p):
 p=np.maximum(np.asarray(p,float),1e-14);return p/p.sum()
def rank(p):return np.argsort(-p,kind="stable")
def keyhash(rid,k):
 return int.from_bytes(hashlib.sha256(f"{SEED}:{rid}:{k}".encode()).digest()[:8],"little")
def encode(keys):
 d={k:i for i,k in enumerate(sorted(set(keys)))}
 return np.asarray([d[k] for k in keys],int)
def onehot(ids):return np.eye(int(ids.max())+1,dtype=np.float32)[ids]
def prepare_input(r,policy):
 # Read only pre-race forecasts and structural descriptors. No outcome fields
 # are accessed; input can be constructed with no actual podium/payout.
 p=norm(r["q9"]);p5=norm(r["p5"]);n=len(p);cs=r["cs"]
 probs=np.stack([norm(r["prob"][k]) for k in ("v9","log0.03_blend","log0.15_blend","tree_blend")])
 ps=probs.mean(axis=0)
 g=np.stack([r["payout_est"][k] for k in ("poisson0.95","poisson0.99","gamma","ensemble")])
 ev=ps*g.mean(axis=0)
 d=np.stack([r["values"]["v9",k] for k in ("direct0.95","direct0.99")])
 car=r["car_ix"];heads=car[:,0];pairs=encode([tuple(t[:2]) for t in cs])
 unordered=encode([tuple(sorted(t[:2])) for t in cs])
 lk=r["line_keys"];members=np.eye(int(car.max())+1,dtype=np.float32)[car].sum(axis=1)
 maps=[onehot(k) for k in (heads,car[:,1],car[:,2],pairs,unordered,lk)]+[members]
 profile,sp,k=policy;pn,gn,mode=sp
 seq=v.sequence(r,r["pools"][profile],pn,gn,mode)
 old=seq[:v.count_for(r,seq,pn,gn,k)]
 assert len(old)>=2
 # Use the frozen V9 entire ranked universe, not only the original final
 # two tickets. Retain all available V9 pools for structured proposals.
 # Original model remains untouched.
 pool=r["pools"]["core0.85-add0.9"]
 T=np.column_stack((np.log(p),np.log(p5),np.log(ps),np.log(np.maximum(ev,1e-14)),
   np.log(np.maximum(d.T,1e-14)),np.log(np.maximum(g.T,1e-14)),
   probs.std(axis=0),p-p5,np.arange(n)[np.argsort(rank(p))]/max(n-1,1)))
 # Include score differences, role, line and raw relationship features
 # through original V6 X; use a small summary slice of pre-race columns.
 T=np.column_stack((T,r["X"][:,:min(70,r["X"].shape[1])])).astype(np.float32)
 T[~np.isfinite(T)]=np.nan
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"cs":cs,"p":p,"p5":p5,"ps":ps,
 "ev":ev,"direct":d.mean(axis=0),"T":T,"ctx":r["ctx"],"maps":maps,"heads":heads,
 "pairs":pairs,"unordered":unordered,"lk":lk,"pool":pool,"old":old,"n":n}
def proposals(r):
 n=r["n"];p=r["p"];ps=r["ps"];ev=r["ev"];d=r["direct"];pool=r["pool"];old=r["old"]
 # Families are proposal mechanisms, not decision rules. No forced
 # head count / forced outsider / fixed number of purchased tickets.
 base_orders=[rank(p),rank(ps),rank(ev),rank(d),
  rank(np.sqrt(p*np.maximum(ev,1e-14))),pool[rank(p[pool])],pool[rank(ev[pool])]]
 result={}
 def add(s,f,k):
  s=tuple(sorted(map(int,s)))
  if len(s)==k and len(set(s))==k and all(0<=j<n for j in s):result.setdefault(s,set()).add(f)
 add(old,"original",len(old))
 for k in COUNTS:
  rng=np.random.default_rng(keyhash(r["rid"],k))
  for j,o in enumerate(base_orders):add(o[:k],f"rank{j}",k)
  # Expand original selection; alternatives can be wholly non-nested.
  if len(old)<=k:
   for o in base_orders[:5]:
    other=[j for j in o if j not in old];add(np.r_[old,other[:k-len(old)]],"extend_original",k)
  # For each structural grouping, explore strongest branches by
  # probability, expected gross, and within-branch coverage.
  for nm,ids in (("head",r["heads"]),("first_two",r["pairs"]),("reversed_pair",r["unordered"]),("line",r["lk"])):
   g=np.bincount(ids,weights=p);h=np.bincount(ids,weights=ev)
   topg=set(rank(g)[:3])|set(rank(h)[:2])
   for z in sorted(topg):
    ix=np.flatnonzero(ids==z);outside=np.flatnonzero(ids!=z)
    for score in (p,ev):
     a=ix[rank(score[ix])][:k];b=outside[rank(score[outside])][:k-len(a)]
     add(np.r_[a,b],nm,k)
    # Partial branch coverage plus alternate branches. No mandatory
    # quotas in selected output; only proposal variation.
    for score in (p,np.sqrt(p*np.maximum(ev,1e-14))):
     a=ix[rank(score[ix])][:min(len(ix),max(1,k//2))]
     b=outside[rank(score[outside])][:k-len(a)]
     add(np.r_[a,b],nm+"_mixed",k)
  # Independent non-prefix proposals over all legal combinations.
  for score in (p,ps,np.maximum(ev,1e-14),np.sqrt(p*np.maximum(ev,1e-14))):
   for t in (.5,1.,1.7):
    add(rank(np.log(np.maximum(score,1e-14))/t+rng.gumbel(size=n))[:k],"stochastic",k)
  # Local replacement of probability/value/old-expansion structures.
  for o in base_orders[:5]:
   if len(o)<k:continue
   a=o[:k].copy()
   for _ in range(3):
    j=int(rng.integers(k));left=np.setdiff1d(np.arange(n),a);s=a.copy()
    s[j]=rng.choice(left,p=norm(np.sqrt(p[left])));add(s,"exchange",k)
 return result
def features(r,S):
 S=np.asarray(S,int);m,k=S.shape;P=r["p"][S];V=r["ev"][S];D=r["direct"][S];Q=r["ps"][S]
 X=r["T"][S]
 with warnings.catch_warnings():
  warnings.simplefilter("ignore",RuntimeWarning)
  ag=[np.nanmean(X,axis=1),np.nanstd(X,axis=1)]
 stats=[]
 for A in r["maps"]:
  a=A[S];cnt=a.sum(axis=1);q=np.einsum("mk,mkd->md",P,a)
  stats.append(np.column_stack(((cnt>0).sum(axis=1),cnt.max(axis=1)/k,(cnt**2).sum(axis=1)/k**2,q.max(axis=1),(q*q).sum(axis=1))))
 # Mutually exclusive winning tickets. Set probability is a sum,
 # not an independence formula. Model learns calibration/return residuals.
 core=np.column_stack((np.full(m,k),P.sum(axis=1),P.max(axis=1),P.min(axis=1),Q.sum(axis=1),
  V.sum(axis=1),D.sum(axis=1),V.max(axis=1),V.min(axis=1),np.std(V,axis=1),
  np.isin(S,r["old"]).sum(axis=1),np.isin(S,r["pool"]).sum(axis=1)))
 z=np.column_stack((np.repeat(r["ctx"][None,:],m,axis=0),core,*ag,*stats)).astype(np.float32);z[~np.isfinite(z)]=np.nan
 return z
def make_actions(r,policy):
 inp=prepare_input(r,policy);prop=proposals(inp);ss=[];xx=[];ff=[]
 for k in sorted({len(s) for s in prop}):
  a=sorted(s for s in prop if len(s)==k)
  ss.extend(a);ff.extend([sorted(prop[s]) for s in a]);xx.append(features(inp,np.asarray(a,int)))
 X=np.concatenate(xx);k=np.asarray(list(map(len,ss)),int)
 old=tuple(sorted(map(int,inp["old"])));assert old in ss
 base=np.asarray([inp["p"][list(s)].sum() for s in ss])
 ev=np.asarray([inp["ev"][list(s)].sum() for s in ss])
 # Actual outcomes are attached AFTER input/proposal generation.
 yidx=int(np.flatnonzero(r["y"])[0]);assert int(np.sum(r["y"]))==1
 hit=np.asarray([yidx in s for s in ss],int);pay=float(r["pay"][yidx])/100.
 assert pay>0
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"cs":r["cs"],"sets":ss,"families":ff,"X":X,
 "k":k,"base":base,"ev":ev,"old":ss.index(old),"hit":hit,"pay":pay}
def make_actions_all(rows,policy):
 out=[]
 for i,r in enumerate(rows):
  out.append(make_actions(r,policy))
  if (i+1)%100==0:print("PROPOSALS",i+1,sum(len(x["sets"]) for x in out),flush=True)
 return out
def reg(loss,leaves=15,iters=160):
 return HistGradientBoostingRegressor(loss=loss,max_iter=iters,max_leaf_nodes=leaves,min_samples_leaf=120,
 learning_rate=.045,l2_regularization=20.,max_bins=64,early_stopping=False,random_state=SEED)
def fit(rows):
 start=time.monotonic();X=np.concatenate([r["X"] for r in rows]);k=np.concatenate([r["k"] for r in rows])
 h=np.concatenate([r["hit"] for r in rows]);gross=np.concatenate([r["hit"]*r["pay"] for r in rows])
 # Equal weight per race AND per tested count, avoid over-weighting
 # repeated jackpots merely because many proposed sets contain them.
 w=np.concatenate([np.array([1/np.sum(r["k"]==j) for j in r["k"]]) for r in rows]);w/=w.mean()
 c=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,min_samples_leaf=120,learning_rate=.045,l2_regularization=20.,max_bins=64,early_stopping=False,random_state=SEED)
 c.fit(X,h,sample_weight=w)
 caps={str(q):float(np.quantile([r["pay"] for r in rows],q)) for q in (.95,.99)}
 direct={}
 for name,cap in caps.items():
  m=reg("poisson");m.fit(X,np.minimum(gross,cap),sample_weight=w);direct[name]=m
 # Factorized conditional payoff fit uses equal weight among hit sets
 # per race/count, so one actual payout doesn't become thousands of
 # independent observations.
 ww=np.concatenate([np.array([1/max(1,np.sum((r["k"]==j)&(r["hit"]>0))) for j in r["k"]]) for r in rows]);ok=h>0
 m=reg("poisson",7);m.fit(X[ok],np.minimum(gross[ok],caps["0.99"]),sample_weight=ww[ok]/ww[ok].mean())
 info={"races":len(rows),"action_rows":len(h),"features":X.shape[1],"hit_rows":int(h.sum()),"caps":caps,"seconds":time.monotonic()-start,"models":4}
 print("FIT",json.dumps(info),flush=True)
 return {"hit":c,"direct":direct,"conditional":m},info
def predict(r,m):
 X=r["X"];h=m["hit"].predict_proba(X)[:,1]
 a=m["direct"]["0.95"].predict(X);b=m["direct"]["0.99"].predict(X);c=h*m["conditional"].predict(X)
 # Blend with frozen mass to discourage arbitrary set calibration.
 return .5*h+.5*r["base"],{"direct95":a,"direct99":b,"factor":c,"blend":(a+b+c)/3,"additive":r["ev"]}
def specs():
 # Freeze a frontier, not a single best jackpot. Diagnostic preferences
 # over net return, hit probability and stake. Count itself is learned
 # through competing actions; no one hard-coded final size.
 return [(m,b,c) for m in MODES for b in BONUSES for c in COSTS]
def infer(rows,model):
 out=[]
 for r in rows:
  z={k:v for k,v in r.items() if k not in ("hit","pay")}
  h,g=predict(z,model);assert np.isfinite(h).all() and all(np.isfinite(q).all() for q in g.values())
  out.append((h,g))
 return out
def choice(r,pred,spec):
 h,g=pred;m,bonus,cost=spec
 return int(np.argmax(g[m]+bonus*h-cost*r["k"]))
def row(r,j):
 k=int(r["k"][j]);hit=bool(r["hit"][j]);pay=r["pay"]*100 if hit else 0.
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"k":k,"hit":hit,"stake":100*k,"payout":pay,
 "profit":pay-95*k,"coverage":float(r["base"][j]),"families":r["families"][j],"tickets":[list(r["cs"][i]) for i in r["sets"][j]]}
def metric(rr,boot=False):
 st=sum(r["stake"] for r in rr);pa=sum(r["payout"] for r in rr);net=sum(r["profit"] for r in rr)
 days=defaultdict(lambda:[0.,0.])
 for r in rr:days[r["date"]][0]+=r["profit"];days[r["date"]][1]+=r["stake"]
 a=np.asarray([days[d] for d in sorted(days)]);cum=np.r_[0,np.cumsum(a[:,0])]
 x={"races":len(rr),"hits":sum(r["hit"] for r in rr),"hit_rate":float(np.mean([r["hit"] for r in rr])),"mean_count":st/(100*len(rr)),
 "stake":st,"payout":pa,"profit":net,"roi":100*(1+net/st),"roi_no_rebate":100*pa/st,"profit_without_largest":net-max(r["payout"] for r in rr),
 "roi_without_best_day":100*(1+(net-max(0.,max(a[:,0])))/st),"max_daily_drawdown":float((np.maximum.accumulate(cum)-cum).max()),"count_distribution":dict(Counter(str(r["k"]) for r in rr))}
 if boot:
  rng=np.random.default_rng(SEED);ix=rng.integers(0,len(a),(3000,len(a)));z=a[ix].sum(axis=1)
  x["roi_day_bootstrap95"]=np.quantile(100*(1+z[:,0]/z[:,1]),[.025,.975]).tolist()
 return x
def all_eval(rows,preds):
 return {str(i):metric([row(r,choice(r,p,s)) for r,p in zip(rows,preds)]) for i,s in enumerate(specs())}
def freeze(a,b):
 # Absolute profitability/hit tradeoff, not beating an old two-ticket
 # model at any cost. Keep the Pareto frontier of worst-period metrics.
 z=[]
 for i,s in enumerate(specs()):
  aa=a[str(i)];bb=b[str(i)]
  z.append({"id":i,"spec":s,"worst_roi":min(aa["roi"],bb["roi"]),"worst_hit":min(aa["hit_rate"],bb["hit_rate"]),
   "worst_robust_roi":min(aa["roi_without_best_day"],bb["roi_without_best_day"]),
   "worst_net_per_race":min(aa["profit"]/aa["races"],bb["profit"]/bb["races"]),
   "max_mean_count":max(aa["mean_count"],bb["mean_count"])})
 def dom(a,b):
  keys=("worst_roi","worst_hit","worst_robust_roi")
  return all(a[k]>=b[k] for k in keys) and any(a[k]>b[k] for k in keys)
 front=[x for x in z if not any(dom(y,x) for y in z)]
 # Choose a few prespecified diagnostic axes only on development.
 # "balanced" maximizes hit among robust black candidates, otherwise
 # none; don't silently call least-loss a success.
 eligible=[x for x in z if x["worst_robust_roi"]>100.]
 selected={"robust_hit":max(eligible,key=lambda x:(x["worst_hit"],x["worst_roi"])) if eligible else None,
  "roi":max(z,key=lambda x:(x["worst_roi"],x["worst_hit"])),
  "hit":max(z,key=lambda x:(x["worst_hit"],x["worst_roi"])),
  "profit":max(z,key=lambda x:(x["worst_net_per_race"],x["worst_hit"]))}
 # Diagnostic hit-rate targets, not mandatory user-defined targets.
 for h in (.15,.20,.25,.30):
  q=[x for x in z if x["worst_hit"]>=h]
  selected[f"hit_at_least_{h}"]=max(q,key=lambda x:(x["worst_robust_roi"],x["worst_roi"])) if q else None
 return selected,front,z
def study():
 f1,f2,h,manifest=v11.prepare(B)
 z=json.loads((Path("v10")/B/"frozen.json").read_text());policy=z["selected"]["policy"]
 print("BASELINE POLICY",policy,flush=True)
 a,b,t=[make_actions_all(r,policy) for r in (f1,f2,h)]
 days=sorted({r["date"] for r in a});cut=days[int(.6*len(days))]
 tr=[r for r in a if r["date"]<cut];va=[r for r in a if r["date"]>=cut]
 assert tr and va and max(r["date"] for r in tr)<min(r["date"] for r in va)<min(r["date"] for r in b)
 m0,i0=fit(tr);p1=infer(va,m0);del m0
 m1,i1=fit(a);p2=infer(b,m1);del m1
 s1,s2=all_eval(va,p1),all_eval(b,p2)
 selected,front,grid=freeze(s1,s2)
 dump(OUT/"frozen.json",{"selected":selected,"frontier":front,"grid":grid,"policy":policy})
 print("FROZEN",json.dumps(selected),flush=True)
 m2,i2=fit(a+b);joblib.dump({"model":m2,"selected":selected,"frontier":front,"original_policy":policy,"manifest":manifest},OUT/"model.joblib",compress=3)
 ph=infer(t,m2);report={}
 orig=[row(r,r["old"]) for r in t];base=metric(orig,True)
 dump(OUT/"original_holdout.json",orig)
 # Same-size probability comparator uses best original probability mass
 # among proposals of exactly selected count (includes true top-k).
 for name,rec in selected.items():
  if rec is None:continue
  idx=[choice(r,p,rec["spec"]) for r,p in zip(t,ph)]
  rr=[row(r,j) for r,j in zip(t,idx)];same=[]
  for r,j in zip(t,idx):
   jj=np.flatnonzero(r["k"]==r["k"][j]);same.append(row(r,int(jj[np.argmax(r["base"][jj])])))
  res=metric(rr,True);match=metric(same,True)
  res["changed_vs_same_count"]=sum(x["tickets"]!=y["tickets"] for x,y in zip(rr,same))
  res["new_hits_vs_same_count"]=sum(x["hit"] and not y["hit"] for x,y in zip(rr,same))
  res["lost_hits_vs_same_count"]=sum(y["hit"] and not x["hit"] for x,y in zip(rr,same))
  report[name]={"frozen":rec,"holdout":res,"same_count_probability":match,"development1":s1[str(rec["id"])],"development2":s2[str(rec["id"])]}
  dump(OUT/f"holdout_{name}.json",rr)
  print("RESULT",name,json.dumps(report[name]),flush=True)
 # Full frozen frontier evaluation, no holdout-based selection.
 frontier=[]
 for rec in front:
  rr=[row(r,choice(r,p,rec["spec"])) for r,p in zip(t,ph)]
  frontier.append({"frozen":rec,"holdout":metric(rr)})
 dump(OUT/"report.json",{"manifest":manifest,"fits":[i0,i1,i2],"original":base,"selected":report,"frontier":frontier,
 "action_counts":[sum(len(r["sets"]) for r in a0) for a0 in (a,b,t)],
 "limits":["Only 3rentan, frozen V11 upstream model. No production change, no missing-history learning.",
 "V10 chronological forecasts reconstructed, final V10 loaded unchanged; V9 candidate probabilities unchanged.",
 "Every legal ticket eligible for proposals; finite non-exhaustive search. No mandatory diversity or forced fixed count.",
 "2-20 ticket diagnostic sizes, equal 100 yen per ticket, 5% rebate assumed; no allocation training.",
 "Payouts only labels; no historical pre-deadline odds in existing V11 model. Model return estimates not real odds.",
 "324 final holdout reused; no fresh November test. Repeated candidate sets are not independent races."]})
 print("BASELINE",json.dumps(base),flush=True);print("COMPLETE V16",len(t),flush=True)
def selftest():
 n=24;cs=list(itertools.permutations(range(4),3));p=norm(np.arange(1,n+1));heads=np.array([t[0] for t in cs]);pairs=encode([t[:2] for t in cs]);un=encode([tuple(sorted(t[:2])) for t in cs])
 r={"rid":"test","n":n,"p":p,"p5":p,"ps":p,"ev":p*2,"direct":p*3,"pool":np.arange(n),"old":np.array([22,23]),"heads":heads,"pairs":pairs,"unordered":un,"lk":heads}
 a=proposals(r);assert (22,23) in a and all(len(s) in COUNTS and len(s)==len(set(s)) for s in a)
 assert set(map(len,a))==set(COUNTS)
 print("V16 PROPOSAL SELFTEST PASSED",len(a),flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 else:study()
