"""V15: learn whole ticket-set selection, NOT candidate generation/count/stakes.
V14 probability forecasts frozen; all legal tickets remain eligible.
Fit set hit / conditional payout / unconditional reward on outcome-independent
set proposals. Compare same-size probability prefix, additive value, learned
set models, and learned set models with local replacement search.
No live odds available in these inputs. Realized payouts are labels only.
"""
import argparse,hashlib,math,json,time,itertools,warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
OUT=Path("set_output")
MODES=("entry_line","meeting","raw_pair")
BETS=("2shatan","3rentan")
COUNTS=(2,3,4,5,6,8,10,12) # controlled diagnostic sizes, NOT a count policy
OBJECTIVES=("p_prefix","additive","set_hit","set_direct95","set_direct99","set_factor","set_mix")
SEARCH_OBJECTIVES=OBJECTIVES[2:]
SEED=1512
REBATE=.05
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def num(x):
 try:return float(str(x).replace(",","").replace("%",""))
 except (TypeError,ValueError):return np.nan
def rng_for(rid,k,tag):
 h=hashlib.sha256(f"{SEED}:{rid}:{k}:{tag}".encode()).digest()
 return np.random.default_rng(int.from_bytes(h[:8],"little"))
def rank(p):
 o=np.argsort(-p,kind="stable");r=np.empty(len(p));r[o]=np.arange(len(p))/max(len(p)-1,1);return r
def norm(p):
 p=np.maximum(np.asarray(p,float),1e-14);return p/p.sum()
def entropy(p):
 p=norm(p);return float(-np.dot(p,np.log(p))/math.log(len(p))) if len(p)>1 else 0.
def avg(x):
 a=np.asarray(x,float);a=a[np.isfinite(a)];return float(a.mean()) if len(a) else np.nan
def pattern(t,lm):
 # Ordered equality of line membership, independent of line ID.
 lut={};return tuple(lut.setdefault(lm[c][0],len(lut)) for c in t)
def encode(keys):
 d={k:i for i,k in enumerate(sorted(set(keys)))}
 return np.asarray([d[k] for k in keys],int)
def onehot(ids):
 return np.eye(int(ids.max())+1,dtype=np.float32)[ids]
def build(r,forecast,b):
 n=2 if b=="2shatan" else 3
 es=r["es"];lm=r["lm"];cars=sorted(es);N=len(cars)
 tickets=list(itertools.permutations(cars,n));lookup={t:i for i,t in enumerate(tickets)}
 key="all_"+b
 fp={tuple(a["ticket"]):float(a["probability"]) for a in forecast[key]}
 assert set(fp)==set(tickets) and len(fp)==len(forecast[key]) and all(np.isfinite(list(fp.values())))
 p=np.asarray([fp[t] for t in tickets]);assert np.all(p>=0) and abs(p.sum()-1)<1e-6
 p=norm(p);wins=defaultdict(float);first2=defaultdict(float)
 for a in forecast["winner_branches"]:
  wins[a["car"]]=float(a["probability"])
  for z in a["second"]:first2[a["car"],z["car"]]=float(z["joint"])
 assert set(wins)==set(cars) and abs(sum(wins.values())-1)<1e-6
 ids=np.asarray([[cars.index(c) for c in t] for t in tickets])
 heads=ids[:,0];line_ids=encode([tuple(lm[c][0] for c in t) for t in tickets])
 pats=encode([pattern(t,lm) for t in tickets]);prefix_ids=encode([t[:2] for t in tickets])
 linehead=encode([lm[t[0]][0] for t in tickets])
 maps=[onehot(x) for x in (heads,ids[:,1],line_ids,pats,prefix_ids,linehead)]
 if n==3:maps.append(onehot(ids[:,2]))
 membership=np.eye(N,dtype=np.float32)[ids].sum(axis=1)
 # Raw features for set characterization: all computed from pre-race entry
 # and frozen V14 forecasts, never actual odds, winner or realized payout.
 fields=("score","age","term","b_count","s_count","win_rate","top2_rate","top3_rate",
 "nige_count","makuri_count","sashi_count","mark_count")
 raw=np.array([[num(es[c].get(f)) for f in fields] for c in cars],float)
 with warnings.catch_warnings():
  warnings.simplefilter("ignore",RuntimeWarning)
  mean=np.nanmean(raw,axis=0);sd=np.nanstd(raw,axis=0)
  rel=(raw-mean)/np.maximum(sd,1e-6)
 # Ticket features: absolute probability, rank, conditional strength,
 # finish-position roles, within-ticket field-relative differences.
 feat=[]
 for i,t in enumerate(tickets):
  u=ids[i];pa=wins[t[0]];pab=first2[t[:2]]
  f=[math.log(max(p[i],1e-14)),math.log(max(pa,1e-14)),math.log(max(pab/pa,1e-14)) if pa>0 else -32.,
     math.log(max(p[i]/pab,1e-14)) if pab>0 else -32.,
     len({lm[c][0] for c in t}),*[(lm[c][1]) for c in t],*[(lm[c][2]) for c in t],
     *rel[u,:].ravel(),*[int(lm[a][0]==lm[b][0]) for a,b in itertools.combinations(t,2)]]
  feat.append(f)
 T=np.column_stack((np.asarray(feat),rank(p))).astype(np.float32);T[~np.isfinite(T)]=np.nan
 # Pair similarities within a proposed set, not artificial independence.
 # All ordered winning tickets mutually exclusive; true set probability is
 # sum of their true probabilities. Structural features allow calibration
 # of imperfect V14 estimates and heterogeneity of conditional payout.
 sim=(membership@membership.T).astype(np.float32)
 samehead=(heads[:,None]==heads).astype(np.float32)
 sameline=(line_ids[:,None]==line_ids).astype(np.float32)
 ctx=np.asarray([N,len(set(lm[c][0] for c in cars)),entropy(p),max(p),max(wins.values()),
   *[int(r["group"]==g) for g in ("F1_A12","F1_S","F2_A12","F2_A3","G3","G2","G1","G1G2")]],np.float32)
 # Labels isolated. They are never read by proposal/feature/selection code.
 paid=r["paid"].get(b)
 actual=tuple(r["podium"][:n]);y=lookup[actual]
 if paid is None or actual not in paid:raise ValueError("Missing realized payout "+r["rid"]+" "+b)
 pay=float(paid[actual])
 assert pay>=100 and sum(float(v)>0 for v in paid.values())==1
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"bet":b,"tickets":tickets,
  "p":p,"T":T,"ctx":ctx,"maps":maps,"membership":membership,"heads":heads,"pats":pats,
  "linehead":linehead,"sim":sim,"samehead":samehead,"sameline":sameline,"winner":y,"pay":pay}
def load(mode,b):
 root=Path("strength")/mode;report=json.loads((root/"report.json").read_text())
 prep=Path("relationship_prepared/folds.joblib");manifest=json.loads(Path("relationship_prepared/manifest.json").read_text())
 assert sha(prep)==manifest["folds_sha256"]==report["manifest"]["prepared_sha256"]
 fs=joblib.load(prep);out=[]
 for fi,name in enumerate(("validation1","validation2","holdout"),start=1):
  pred=json.loads((root/f"generated_{name}.json").read_text())
  assert [r["rid"] for r in pred]==[a["r"]["rid"] for a in fs[fi]]
  rr=[build(a["r"],f,b) for a,f in zip(fs[fi],pred)]
  out.append(rr);print("DATA",mode,b,name,len(rr),"candidates",sum(len(r["p"]) for r in rr),flush=True)
 return out,{"prepared_sha256":manifest["folds_sha256"],"forecast_hashes":{n:sha(root/f"generated_{n}.json") for n in ("validation1","validation2","holdout")},"sizes":list(map(len,out))}
def canonical(a,k,n):
 a=tuple(sorted(map(int,a)));assert len(a)==k and len(set(a))==k and min(a)>=0 and max(a)<n
 return a
def top(score,k):
 return np.argsort(-score,kind="stable")[:k]
def proposals(r,k):
 # Sets constructed without looking at results. Every ticket can appear.
 p=r["p"];n=len(p);rng=rng_for(r["rid"],k,"proposal");sets=set()
 def put(a):sets.add(canonical(a,k,n))
 base=top(p,k);put(base)
 log=np.log(p)
 # Non-nested alternatives: full-field stochastic draws at several
 # temperatures, same-head/line/structure variants, and ticket exchanges.
 for t in (.35,.65,1.,1.5,2.5):
  for _ in range(12):put(top(log/t+rng.gumbel(size=n),k))
 for keys in (r["heads"],r["pats"],r["linehead"]):
  for g in np.unique(keys):
   inside=np.flatnonzero(keys==g)
   if len(inside)>=k:put(inside[top(p[inside],k)])
   else:
    outside=np.flatnonzero(keys!=g);put(np.r_[inside,outside[top(p[outside],k-len(inside))]])
   # Soft branch boost, no branch is discarded.
   for t in (.7,1.4):
    put(top(log/t+1.5*(keys==g)+rng.gumbel(size=n),k))
 for _ in range(16):
  a=base.copy();j=int(rng.integers(1,min(3,k)+1));at=rng.choice(k,j,replace=False)
  avail=np.setdiff1d(np.arange(n),a);w=norm(np.sqrt(p[avail]));a[at]=rng.choice(avail,j,replace=False,p=w);put(a)
 return np.asarray(sorted(sets),int)
def set_features(r,S):
 S=np.asarray(S,int);m,k=S.shape
 P=r["p"][S];mass=P.sum(axis=1)
 X=r["T"][S]
 with warnings.catch_warnings():
  warnings.simplefilter("ignore",RuntimeWarning)
  blocks=[np.nanmean(X,axis=1),np.nanstd(X,axis=1),np.nanmin(X,axis=1),np.nanmax(X,axis=1)]
 # Set-level concentration and coverage across winner, second, line,
 # role pattern, first-two prefixes and rider membership.
 stats=[]
 for A in r["maps"]+[r["membership"]]:
  z=A[S];counts=z.sum(axis=1);q=np.einsum("mk,mkd->md",P,z)
  stats.append(np.column_stack(((counts>0).sum(axis=1),counts.max(axis=1)/k,
   (counts**2).sum(axis=1)/k**2,q.max(axis=1),np.sum(q*q,axis=1))))
 ii,jj=np.triu_indices(k,1)
 for A in (r["sim"],r["samehead"],r["sameline"]):
  z=A[S[:,ii],S[:,jj]];stats.append(np.column_stack((z.mean(axis=1),z.max(axis=1),z.min(axis=1))))
 # Relative shape of each set, not a sum of independent hit probabilities.
 # Coverage is exact under the frozen probability distribution.
 tail=np.column_stack((np.full(m,k),mass,P.max(axis=1),P.min(axis=1),P.std(axis=1),
  -np.sum(P*np.log(np.maximum(P,1e-14)),axis=1),
  np.sum((P/np.maximum(mass[:,None],1e-14))**2,axis=1),
  np.log(np.maximum(mass,1e-14))))
 out=np.column_stack((np.repeat(r["ctx"][None,:],m,axis=0),tail,*blocks,*stats)).astype(np.float32)
 out[~np.isfinite(out)]=np.nan
 return out
def labels(r,S):
 h=(S==r["winner"]).any(axis=1);return h.astype(np.int8),h.astype(float)*r["pay"]/(100*S.shape[1])
def training_rows(rows):
 X=[];Y=[];R=[];W=[];RACE=[];ks=[]
 for j,r in enumerate(rows):
  for k in COUNTS:
   S=proposals(r,k);x=set_features(r,S);y,z=labels(r,S)
   X.append(x);Y.append(y);R.append(z);W.append(np.full(len(S),1/len(S)));RACE.append(np.full(len(S),j));ks.append(np.full(len(S),k))
 X=np.concatenate(X);y=np.concatenate(Y);z=np.concatenate(R);w=np.concatenate(W);w/=w.mean()
 return X,y,z,w,np.concatenate(RACE),np.concatenate(ks)
def tree_reg(loss,leaves=15,iters=180):
 return HistGradientBoostingRegressor(loss=loss,max_iter=iters,max_leaf_nodes=leaves,min_samples_leaf=100,
  learning_rate=.045,l2_regularization=15.,max_bins=64,early_stopping=False,random_state=SEED)
def fit(rows):
 start=time.monotonic()
 X,y,z,w,ix,ks=training_rows(rows)
 # Set-level labels correlated within race. Each race/count contributes
 # equal total weight. No random row-split validation.
 assert y.min()==0 and y.max()==1 and np.all(z>=0)
 hit=HistGradientBoostingClassifier(max_iter=220,max_leaf_nodes=15,min_samples_leaf=120,
  learning_rate=.04,l2_regularization=15.,max_bins=64,early_stopping=False,random_state=SEED)
 hit.fit(X,y,sample_weight=w)
 direct={};caps={}
 # Caps based on distinct TRAINING race payouts, not repeated hit sets.
 # Gross units / count is the payoff per 100 yen total investment.
 race_pay=np.array([r["pay"]/100 for r in rows]);cap95=float(np.quantile(race_pay,.95));cap99=float(np.quantile(race_pay,.99))
 for name,cap in (("95",cap95),("99",cap99)):
  a=tree_reg("poisson");a.fit(X,np.minimum(z,cap/ks),sample_weight=w);direct[name]=a;caps[name]=cap
 # Factorized set reward = learned set hit * conditional gross return.
 # Weight each race/count's successful sets equally, rather than rewarding
 # a race many times because the same actual winning ticket was included.
 h=y>0;weight=np.zeros(len(y),float)
 for i in np.unique(ix[h]):
  for k in COUNTS:
   q=h&(ix==i)&(ks==k)
   if q.any():weight[q]=1/q.sum()
 cond=tree_reg("poisson");cond.fit(X[h],np.minimum(z[h],cap99/ks[h]),sample_weight=weight[h]/weight[h].mean())
 # Independent additive comparator: learn winning-ticket payout from
 # entry/probability features, one genuine observation per training race.
 T=np.stack([r["T"][r["winner"]] for r in rows])
 # Poisson HGB with cap; actual payout remains target only.
 additive=tree_reg("poisson",7,160);additive.fit(T,np.minimum(race_pay,cap99))
 info={"races":len(rows),"set_rows":len(y),"winning_sets":int(y.sum()),"features":X.shape[1],
  "payout_caps":caps,"iterations":{"hit":int(hit.n_iter_),"direct95":int(direct["95"].n_iter_),"direct99":int(direct["99"].n_iter_),"conditional":int(cond.n_iter_),"additive":int(additive.n_iter_)},"seconds":time.monotonic()-start}
 print("FIT",json.dumps(info),flush=True)
 return {"hit":hit,"direct":direct,"conditional":cond,"additive":additive},info
def scores(r,S,model):
 X=set_features(r,S);p=r["p"][S].sum(axis=1)
 h=model["hit"].predict_proba(X)[:,1]
 a=np.maximum(model["direct"]["95"].predict(X),0)
 b=np.maximum(model["direct"]["99"].predict(X),0)
 c=h*np.maximum(model["conditional"].predict(X),0)
 # Equal-weight ensemble of learned return estimates, not a hand-selected
 # ticket or manually tuned rank threshold.
 return {"set_hit":h,"set_direct95":a,"set_direct99":b,"set_factor":c,
  "set_mix":(a+b+c)/3}
def choose_sets(r,k,model):
 p=r["p"];n=len(p);add=p*np.maximum(model["additive"].predict(r["T"]),0)
 base=canonical(top(p,k),k,n);ad=canonical(top(add,k),k,n)
 S=proposals(r,k);S=np.asarray(sorted(set(map(tuple,S))|{base,ad}),int)
 q=scores(r,S,model)
 chosen={"p_prefix":base,"additive":ad}
 for o in SEARCH_OBJECTIVES:chosen[o]=tuple(S[int(np.argmax(q[o]))])
 # Non-prefix local search: swap one ticket in a learned set for one
 # outside it. Candidates from full universe, including non-top tickets.
 # Search every removal against a shared replacement pool, plus
 # stochastic exploration; same-size constraints are invariant.
 rng=rng_for(r["rid"],k,"swap")
 replacements=set(map(int,top(p,min(10,n))))|set(map(int,top(add,min(10,n))))|set(map(int,rng.choice(n,min(12,n),replace=False,p=norm(np.sqrt(p)))))
 explored=set()
 for o in SEARCH_OBJECTIVES:
  cur=chosen[o]
  for u in cur:
   for v in replacements-set(cur):explored.add(canonical([x for x in cur if x!=u]+[v],k,n))
 if explored:
  S2=np.asarray(sorted(explored),int);q2=scores(r,S2,model)
  for o in SEARCH_OBJECTIVES:
   i=int(np.argmax(q2[o]))
   if q2[o][i]>float(np.max(q[o])):chosen[o]=tuple(S2[i])
 # Record pre-search choice separately to distinguish effect of swaps.
 for o in SEARCH_OBJECTIVES:chosen[o+"_noswap"]=tuple(S[int(np.argmax(q[o]))])
 assert all(len(s)==k and len(set(s))==k for s in chosen.values())
 return chosen,{"proposals":len(S),"swaps":len(explored)}
def evaluate(rows,model):
 # Explicitly isolate labels from inference: no winner/pay keys at all.
 result={str(k):defaultdict(list) for k in COUNTS};audit=defaultdict(int)
 for i,r in enumerate(rows):
  inp={k:v for k,v in r.items() if k not in ("winner","pay")}
  for k in COUNTS:
   chosen,info=choose_sets(inp,k,model)
   for a,b in info.items():audit[a]+=b
   for name,S in chosen.items():
    hit=r["winner"] in S;pay=r["pay"] if hit else 0.;stake=100*k
    result[str(k)][name].append({"rid":r["rid"],"date":r["date"],"group":r["group"],"k":k,
      "tickets":[list(r["tickets"][j]) for j in S],"hit":bool(hit),"payout":pay,"stake":stake,
      "profit":pay-stake*(1-REBATE),"coverage":float(r["p"][list(S)].sum())})
  if (i+1)%50==0:print("EVAL",len(rows),i+1,dict(audit),flush=True)
 return result,dict(audit)
def metric(rows,base=None,bootstrap=False):
 n=len(rows);stake=sum(r["stake"] for r in rows);pay=sum(r["payout"] for r in rows);net=sum(r["profit"] for r in rows)
 days=defaultdict(float)
 for r in rows:days[r["date"]]+=r["profit"]
 cum=np.r_[0,np.cumsum([days[d] for d in sorted(days)])]
 result={"races":n,"hits":sum(r["hit"] for r in rows),"hit_rate":sum(r["hit"] for r in rows)/n,
  "stake":stake,"payout":pay,"profit":net,"profit_per_race":net/n,"roi":100*(1+net/stake),"roi_without_rebate":100*pay/stake,
  "profit_without_max_payout":net-max(r["payout"] for r in rows),
  "max_daily_drawdown":float((np.maximum.accumulate(cum)-cum).max()),"mean_coverage":float(np.mean([r["coverage"] for r in rows]))}
 if base is not None:
  assert [(r["rid"],r["k"]) for r in rows]==[(r["rid"],r["k"]) for r in base]
  delta=np.array([a["profit"]-b["profit"] for a,b in zip(rows,base)]);dd=defaultdict(float)
  for r,x in zip(rows,delta):dd[r["date"]]+=x
  result.update(profit_delta=float(delta.sum()),delta_without_best_day=float(delta.sum()-max(0.,max(dd.values()))),
   new_hits=sum(a["hit"] and not b["hit"] for a,b in zip(rows,base)),
   lost_hits=sum(b["hit"] and not a["hit"] for a,b in zip(rows,base)),
   changed_sets=sum(a["tickets"]!=b["tickets"] for a,b in zip(rows,base)))
  if bootstrap:
   z=np.asarray([dd[d] for d in sorted(dd)]);rng=np.random.default_rng(SEED)
   j=rng.integers(0,len(z),size=(2000,len(z)));q=z[j].sum(axis=1)
   result["paired_profit_delta_ci95"]=list(map(float,np.quantile(q,[.025,.975])))
 return result
def summarize(result,boot=False):
 return {k:{name:metric(rr,data["p_prefix"],boot) for name,rr in data.items()} for k,data in result.items()}
def freeze(a,b):
 # Selection among algorithms within each fixed diagnostic count only.
 # Report best development-profit policy, separate robust improvement
 # eligibility, and highest-hit policy; no cross-count decision.
 out={}
 for k in a:
  names=OBJECTIVES
  def score(n):return min(a[k][n]["profit_per_race"],b[k][n]["profit_per_race"])
  selected=max(names,key=lambda n:(score(n),a[k][n]["profit_per_race"]+b[k][n]["profit_per_race"]))
  accepted=[n for n in names if n!="p_prefix" and all(z[k][n]["profit_delta"]>0 and z[k][n]["delta_without_best_day"]>=0 for z in (a,b))]
  robust=max(accepted,key=score) if accepted else None
  highest=max(names,key=lambda n:(min(a[k][n]["hit_rate"],b[k][n]["hit_rate"]),score(n)))
  out[k]={"profit_choice":selected,"positive_both_dev":all(z[k][selected]["profit"]>0 for z in (a,b)),
   "robust_relative_choice":robust,"highest_hit_choice":highest,"eligible_relative":accepted}
 return out
def study(mode,b):
 (f1,f2,h),manifest=load(mode,b)
 days=sorted({r["date"] for r in f1});cut=days[int(.6*len(days))]
 tr=[r for r in f1 if r["date"]<cut];va=[r for r in f1 if r["date"]>=cut]
 assert tr and va and max(r["date"] for r in tr)<min(r["date"] for r in va)<min(r["date"] for r in f2)
 # V14 out-of-time forecasts on f1/f2 are used unchanged. Stage-1
 # training uses only early f1, stage-2 uses f1, final uses f1+f2.
 m0,i0=fit(tr);a,aa=evaluate(va,m0);del m0
 m1,i1=fit(f1);z,za=evaluate(f2,m1);del m1
 s1,s2=summarize(a),summarize(z);frozen=freeze(s1,s2)
 folder=OUT/mode/b;dump(folder/"frozen.json",frozen);dump(folder/"development.json",{"validation1":s1,"validation2":s2})
 print("FROZEN",mode,b,json.dumps(frozen),flush=True)
 m2,i2=fit(f1+f2);joblib.dump({"mode":mode,"bet":b,"model":m2,"frozen":frozen,"counts":COUNTS,"manifest":manifest},folder/"model.joblib",compress=3)
 t,ta=evaluate(h,m2);s=summarize(t,True)
 for k,d in t.items():
  assert len(d["p_prefix"])==len(h)
  for name in d:assert len(d[name])==len(h) and all(x["k"]==int(k) for x in d[name])
  # Preserve all algorithm decisions for subsequent independent count study.
  dump(folder/f"holdout_count{k}.json",d)
  dump(folder/f"validation1_count{k}.json",a[k]);dump(folder/f"validation2_count{k}.json",z[k])
  selected=frozen[k]["profit_choice"];robust=frozen[k]["robust_relative_choice"]
  print("RESULT",mode,b,k,json.dumps({"frozen":frozen[k],"selected":s[k][selected],"robust":s[k][robust] if robust else None,
   "prefix":s[k]["p_prefix"],"additive":s[k]["additive"],"all":{name:{x:row[x] for x in ("roi","hit_rate","profit","profit_delta","changed_sets","new_hits","lost_hits","profit_without_max_payout")} for name,row in s[k].items()}}),flush=True)
 report={"mode":mode,"bet":b,"manifest":manifest,"fits":[i0,i1,i2],"frozen":frozen,
  "development":{"validation1":s1,"validation2":s2},"holdout":s,"search_audit":{"validation1":aa,"validation2":za,"holdout":ta},
  "limits":["Equal 100-yen stakes and fixed diagnostic counts; no count optimization, allocation, or skip.",
   "Payouts are historical final payouts used only as labels. No pre-deadline odds: expected payout is an estimate, not market-based EV.",
   "V14 forecasts are chronological but architecture/calibration selected using its development folds. Not fully nested evaluation; 324 historical holdout previously inspected.",
   "No hard candidate cutoff; finite proposals and local search are not exhaustive set optimization. All legal tickets eligible, nonzero sampling support.",
   "Set-level learned hit/reward approximations do not imply physical correlation among mutually exclusive winning tickets.",
   "5% points assumed; no guarantee of profitability."]}
 dump(folder/"report.json",report)
 print("COMPLETE",mode,b,len(h),dict(ta),flush=True)
def combine():
 out={}
 for mode in MODES:
  for b in BETS:
   p=Path("all_set")/f"set-{mode}-{b}"/mode/b/"report.json";r=json.loads(p.read_text())
   assert r["mode"]==mode and r["bet"]==b
   for k,d in r["holdout"].items():assert all(m["races"]==r["manifest"]["sizes"][-1] for m in d.values())
   out[f"{mode}/{b}"]=r
   print("SUMMARY",mode,b,json.dumps({k:{"frozen":r["frozen"][k],"selected":d[r["frozen"][k]["profit_choice"]],"prefix":d["p_prefix"],"robust":d[r["frozen"][k]["robust_relative_choice"]] if r["frozen"][k]["robust_relative_choice"] else None} for k,d in r["holdout"].items()}),flush=True)
 assert len({r["manifest"]["prepared_sha256"] for r in out.values()})==1
 dump(OUT/"summary.json",out);print("ALL V15 COMPLETE",flush=True)
def selftest():
 # Invariance of proposals/features to outcome and payout labels.
 n=12;p=norm(np.arange(1,n+1));ids=np.arange(n)%4
 r={"rid":"synthetic","p":p,"T":np.arange(n*3,dtype=float).reshape(n,3),"ctx":np.ones(4),
  "maps":[onehot(ids)],"membership":onehot(ids),"heads":ids,"pats":ids,"linehead":ids,
  "sim":onehot(ids)@onehot(ids).T,"samehead":(ids[:,None]==ids),"sameline":(ids[:,None]==ids),"winner":0,"pay":1230.}
 a=proposals(r,3);x=set_features(r,a);r2={**r,"winner":11,"pay":999999.}
 assert np.array_equal(a,proposals(r2,3)) and np.array_equal(x,set_features(r2,a),equal_nan=True)
 h,z=labels(r,a);assert np.all(z==h*4.1)
 assert all(len(set(t))==3 for t in a) and len({tuple(t) for t in a})==len(a)
 print("V15 SET INVARIANCE SELFTEST PASSED",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--mode",choices=MODES);p.add_argument("--bet",choices=BETS);p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.combine:combine()
 elif a.mode and a.bet:study(a.mode,a.bet)
 else:p.error("mode and bet required")
