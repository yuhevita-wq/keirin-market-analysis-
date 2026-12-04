"""V10: select actual tickets from frozen V9 candidate pools.
Chronological hurdle payout learning, multi-ticket set search, matched baselines.
No single-ticket policy, no skipped final, no fixed return target.
Realized payouts are labels/evaluation only, never inference features.
"""
import argparse,math,json,time,sys,itertools,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, GammaRegressor, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
import importlib.util
P=Path(__file__).resolve().parents[1]/"finals_joint_v6"/"train.py"
spec=importlib.util.spec_from_file_location("joint_v6",P)
j=importlib.util.module_from_spec(spec);spec.loader.exec_module(j)
OUT=Path("selection_output")
BETS=("wide","2shatan","2shafuku","3renpuku","3rentan")
PROFILES=[f"core{c}-add{a}" for c in (.25,.4,.55,.7,.85) for a in (.25,.5,.75,.9)]
FOLD_NAMES=("validation1","validation2","holdout")
FOLD_DIRS=("val1","val2","candidate_pools")
COUNTS=(2,3,4,5,6,7,8,9,10,12,15,18,20)
ADAPTIVE=("ev0.75","ev1.0","ev1.25","ev1.5")
POLICY_COUNTS=COUNTS+ADAPTIVE
SEED=1210
# No count or ROI target chosen from the holdout.
def dump(p,x):j.write(p,x)
def norm(q):return q/max(float(np.sum(q)),1e-20)
def rank(q):return np.argsort(-q,kind="stable")
def profile_path(b):return Path("v9")/b
def load(b):
 fs,m=j.load();base=[]
 for fold,rows in enumerate(fs):
  rr=[j.build(a,b) for a in rows]
  for r in rr:r["bet"]=b
  if fold==0:
   # No V9 OOF scores for this seed. Explicitly use V2/V5 seed, not
   # retrospective fitted V9 predictions. No pool policy trained on seed.
   for r in rr:r["q9"]=norm(r["p5"]);r["pools"]={}
  else:
   root=profile_path(b);name=FOLD_NAMES[fold-1]
   ranks=json.loads((root/f"ranked_hypotheses_{name}.json").read_text())
   assert [a["rid"] for a in ranks]==[r["rid"] for r in rr]
   for a,r in zip(ranks,rr):
    lut={tuple(t["ticket"]):t for t in a["candidates"]}
    assert len(lut)==r["n"] and set(lut)==set(r["cs"])
    q=np.array([lut[t]["learned"] for t in r["cs"]],float)
    p=np.array([lut[t]["prior"] for t in r["cs"]],float)
    assert np.allclose(p,norm(r["p5"]),atol=1e-7) and np.isclose(q.sum(),1)
    r["q9"]=q;r["pools"]={}
   for profile in PROFILES:
    pp=json.loads((root/FOLD_DIRS[fold-1]/f"{profile}.json").read_text())
    assert [a["rid"] for a in pp]==[r["rid"] for r in rr]
    for a,r in zip(pp,rr):
     ix={t:i for i,t in enumerate(r["cs"])}
     ss=[ix[tuple(t)] for t in a["core"]+a["added"]]
     assert len(ss)==len(set(ss))==a["pool_n"] and all(0<=t<r["n"] for t in ss)
     r["pools"][profile]=np.asarray(ss,int)
  for r in rr:features(r)
  base.append(rr)
 assert all(np.isfinite(r["pay"]).all() for f in base for r in f),"missing payouts: do not silently remove finals"
 assert all(max(r["date"] for r in x)<min(r["date"] for r in y) for x,y in zip(base,base[1:]))
 return base,m
def features(r):
 p=norm(r["p0"]);q=norm(r["p5"]);t=r["q9"];n=r["n"]
 ranks=[]
 for a in (p,q,t):
  k=np.empty(n);k[rank(a)]=np.arange(n)/max(n-1,1);ranks.append(k)
 r["F"]=np.column_stack((r["X"],np.log(np.maximum(p,1e-12)),np.log(np.maximum(q,1e-12)),np.log(np.maximum(t,1e-12)),
  np.log(np.maximum(t,1e-12)/np.maximum(q,1e-12)),*ranks,t-q,q-p)).astype(np.float32)
 # Joint event incidence is used only for predicted coverage, never outcomes.
 r["inc"]=np.zeros((n,len(r["q"])),bool)
 for k in range(r["hits"].shape[1]):r["inc"][r["hits"][:,k],np.arange(len(r["q"]))]=True
def pipeline(reg):return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),reg)
def fit(rows):
 start=time.monotonic()
 X=np.concatenate([r["F"] for r in rows]);X=np.where(np.isfinite(X),X,np.nan)
 y=np.concatenate([r["y"] for r in rows]).astype(int)
 pay=np.concatenate([r["pay"] for r in rows])/100.
 assert np.array_equal(pay>0,y>0)
 w=np.concatenate([np.full(r["n"],1/r["n"]) for r in rows]);w/=w.mean()
 # Hit probability models: race-weighted, regularized; V9 remains a baseline.
 prob={}
 for c in (.03,.15):
  m=pipeline(LogisticRegression(C=c,max_iter=400))
  m.fit(X,y,logisticregression__sample_weight=w);prob[f"log{c}"]=m
 tree=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=15,
    learning_rate=.045,early_stopping=False,max_bins=64,random_state=SEED)
 tree.fit(X,y,sample_weight=w);prob["tree"]=tree
 # Payout conditional on winning. No nonwinner is labeled with an invented
 # odds value. Three distributional estimators, robust caps estimated on
 # training labels only, not on validation/test.
 xx=X[y>0];gross=pay[y>0];z=np.log(gross)
 assert len(gross)>=len(rows) and np.all(gross>0)
 payout={}
 for a in (10.,50.):
  m=pipeline(Ridge(alpha=a));m.fit(xx,z)
  resid=z-m.predict(xx);smear=float(np.mean(np.exp(np.clip(resid,-6,6))))
  payout[f"ridge{a}"]=(m,"log",smear)
 for cap in (.95,.99,1.):
  yy=np.minimum(gross,np.quantile(gross,cap))
  m=HistGradientBoostingRegressor(loss="poisson",max_iter=160,max_leaf_nodes=7,min_samples_leaf=35,
    learning_rate=.04,l2_regularization=20,early_stopping=False,max_bins=64,random_state=SEED)
  m.fit(xx,yy);payout[f"poisson{cap}"]=(m,"raw",1.)
 gm=pipeline(GammaRegressor(alpha=2.,max_iter=400));gm.fit(xx,np.minimum(gross,np.quantile(gross,.99)))
 payout["gamma"]=(gm,"raw",1.)
 info={"races":len(rows),"candidate_rows":len(y),"winning_ticket_rows":int(y.sum()),"features":X.shape[1],
  "payout_training_quantiles":list(map(float,np.quantile(gross,[0,.5,.9,.95,.99,1]))),
  "probability_models":list(prob),"payout_models":list(payout),"seconds":time.monotonic()-start}
 print("FIT",rows[0]["bet"],info,flush=True)
 # Direct expected payout estimator trained on both hits and misses.
 direct={}
 for cap in (.95,.99):
  target=np.minimum(pay,np.quantile(gross,cap))
  m=HistGradientBoostingRegressor(loss="poisson",max_iter=160,max_leaf_nodes=15,min_samples_leaf=100,
    learning_rate=.04,l2_regularization=20,early_stopping=False,max_bins=64,random_state=SEED)
  m.fit(X,target,sample_weight=w);direct[f"direct{cap}"]=m
 info["direct_expected_value_models"]=list(direct)
 print("DIRECT VALUE FIT",rows[0]["bet"],list(direct),flush=True)
 return {"prob":prob,"payout":payout,"direct":direct,"max_gross":float(np.max(gross))},info
def predictions(rows,model):
 for r in rows:
  X=np.where(np.isfinite(r["F"]),r["F"],np.nan);b=r["bet"];mult=3 if b=="wide" else 1
  p5=np.asarray(r["p5"],float);p9=j.normalize(r["q9"],b)
  r["prob"]={"v5":p5,"v9":p9}
  for name,m in model["prob"].items():
   pp=j.normalize(m.predict_proba(X)[:,1],b)
   r["prob"][name]=pp
   r["prob"][name+"_blend"]=j.normalize(.5*p9+.5*pp,b)
  r["payout_est"]={}
  for name,(m,kind,s) in model["payout"].items():
   t=m.predict(X)
   if kind=="log":t=np.exp(np.clip(t,-5,math.log(model["max_gross"])+1))*s
   r["payout_est"][name]=np.clip(t,1,model["max_gross"]*1.5)
  r["payout_est"]["ensemble"]=np.median(np.stack(list(r["payout_est"].values())),axis=0)
  # Ex-ante gross return per 100 yen: p(hit ticket)*conditional payout.
  # A model estimate, NOT a market odds quote.
  r["values"]={(pn,gn):p*g for pn,p in r["prob"].items() for gn,g in r["payout_est"].items()}
  for name,m in model["direct"].items():
   ev=np.clip(m.predict(X),0,model["max_gross"]*1.5)
   for pn in r["prob"]:r["values"][pn,name]=ev
  assert all(np.isfinite(x).all() for x in r["values"].values())
def cover(r,ids):
 if not len(ids):return 0.
 return float(r["q"][r["inc"][ids].any(axis=0)].sum())
def sequence(r,pool,pn,gn,mode):
 p=r["prob"][pn];val=r["values"][pn,gn]
 if mode=="prob":return pool[rank(p[pool])]
 if mode=="value":return pool[rank(val[pool])]
 if mode=="balanced":return pool[rank((p[pool]/max(p[pool].max(),1e-12))*.5+(val[pool]/max(val[pool].max(),1e-12))*.5)]
 if mode=="joint":
  if r["bet"]!="wide":
   # Exclusive podium/ticket events: no overlap, so the mixed marginal
   # objective is exactly sortable. Avoid quadratic loops on large pools.
   return pool[rank(.5*val[pool]/max(val[pool].max(),1e-12)+.5*r["p5"][pool]/max(p[pool].max(),1e-12))]
  # A mixed objective uses marginal expected payout and uncovered event
  # probability. No arbitrary forced line diversity. Wide overlaps handled
  # exactly under the original joint distribution.
  left=np.ones(len(r["q"]),bool);rest=pool.copy();out=[]
  vmax=max(val[pool].max(),1e-12);pmax=max(p[pool].max(),1e-12)
  while len(rest) and len(out)<max(COUNTS):
   gain=r["inc"][rest][:,left]@r["q"][left]
   s=.5*val[rest]/vmax+.5*gain/pmax
   i=int(np.argmax(s));t=int(rest[i]);out.append(t);left &= ~r["inc"][t];rest=np.delete(rest,i)
  return np.asarray(out,int)
 raise ValueError(mode)
def rows_for(r,ids,pn,gn):
 ids=np.asarray(ids,int);assert len(ids)>=2 and len(set(ids))==len(ids)
 pay=float(r["pay"][ids].sum());stake=100*len(ids);rebate=0 if r["bet"]=="wide" else .05
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"k":len(ids),"hit":bool(r["y"][ids].any()),
  "stake":stake,"payout":pay,"profit":pay-stake*(1-rebate),"expected_profit":100*float(r["values"][pn,gn][ids].sum())-stake*(1-rebate),
  "coverage":cover(r,ids),"tickets":[list(r["cs"][i]) for i in ids]}
def metric(rows,boot=False):
 n=len(rows);stake=sum(r["stake"] for r in rows);pay=sum(r["payout"] for r in rows);net=sum(r["profit"] for r in rows)
 result={"races":n,"hit_count":sum(r["hit"] for r in rows),"hit_rate":sum(r["hit"] for r in rows)/n,
  "mean_count":sum(r["k"] for r in rows)/n,"stake":stake,"payout":pay,"profit":net,"profit_per_race":net/n,
  "roi_with_points":100*(1+net/stake),"expected_profit":sum(r["expected_profit"] for r in rows),
  "mean_predicted_coverage":sum(r["coverage"] for r in rows)/n,
  "profit_without_largest_payout":net-max(r["payout"] for r in rows),"point_distribution":dict(Counter(r["k"] for r in rows))}
 if boot:
  days=defaultdict(lambda:[0.,0.])
  for r in rows:days[r["date"]][0]+=r["profit"];days[r["date"]][1]+=r["stake"]
  a=np.asarray([days[d] for d in sorted(days)]);cum=np.r_[0,np.cumsum(a[:,0])]
  rng=np.random.default_rng(SEED);ix=rng.integers(0,len(a),(3000,len(a)));s=a[ix].sum(axis=1)
  result.update(max_daily_drawdown=float((np.maximum.accumulate(cum)-cum).max()),roi_day_bootstrap95=list(map(float,np.quantile(100*(1+s[:,0]/s[:,1]),[.025,.975]))))
 return result
def matched(rows,base):
 assert [(r["rid"],r["k"]) for r in rows]==[(r["rid"],r["k"]) for r in base]
 return {"profit_delta":sum(a["profit"]-b["profit"] for a,b in zip(rows,base)),
  "new_hits":sum(a["hit"] and not b["hit"] for a,b in zip(rows,base)),"lost_hits":sum(b["hit"] and not a["hit"] for a,b in zip(rows,base))}
# Candidate model families and risk tradeoffs; count comparison independent
# of ranking. No learned parameters selected on test.
def specs():
 for p in ("v9","log0.03_blend","log0.15_blend","tree_blend"):
  for g in ("ridge10.0","ridge50.0","poisson0.95","poisson0.99","poisson1.0","gamma","ensemble","direct0.95","direct0.99"):
   for m in ("value","balanced","joint"):yield (p,g,m)
 yield ("v9","ensemble","prob")
 yield ("v5","ensemble","prob")
def curves(rows,profile,rspec):
 # Precompute all fixed-count rows in one pass. For small pools k is capped
 # only by their actual size, never padded outside V9; report this explicitly.
 pn,gn,mode=rspec;out={k:[] for k in COUNTS};bases={k:[] for k in COUNTS}
 # Skip profiles with <2 candidates in ANY race, never silently skip a race.
 if min(len(r["pools"][profile]) for r in rows)<2:return None
 for r in rows:
  pool=r["pools"][profile];s=sequence(r,pool,pn,gn,mode);base=pool[rank(r["q9"][pool])]
  for k in COUNTS:
   n=min(k,len(s));out[k].append(rows_for(r,s[:n],pn,gn));bases[k].append(rows_for(r,base[:n],"v9","ensemble"))
 return out,bases
def count_for(r,s,pn,gn,k):
 if isinstance(k,int):return min(k,len(s))
 # Choose per-race size by learned expected net value, not realized payout.
 # Search all sizes 2..min(20,pool size); haircut/sensitivity grid only.
 # No zero or one-ticket option. Report every adaptive regime separately.
 cost=1-(0 if r["bet"]=="wide" else .05)
 haircut=float(k[2:]);n=min(max(COUNTS),len(s))
 pred=np.cumsum(r["values"][pn,gn][s[:n]])*haircut-cost*np.arange(1,n+1)
 return int(np.argmax(pred[1:])+2)
def screen(rows):
 # Efficient policy screen: use array sums, avoid storing millions of ticket
 # records. Every policy runs on every race with >=2 distinct candidates.
 result=[]
 rebate=0 if rows[0]["bet"]=="wide" else .05
 for profile in PROFILES:
  if min(len(r["pools"][profile]) for r in rows)<2:continue
  for sp in specs():
   pn,gn,mode=sp;nn=np.zeros((len(rows),len(POLICY_COUNTS)));hit=nn.copy();profit=nn.copy();basepay=nn.copy();basehit=nn.copy()
   for i,r in enumerate(rows):
    pool=r["pools"][profile];s=sequence(r,pool,pn,gn,mode);bl=pool[rank(r["q9"][pool])]
    nn[i]=[count_for(r,s,pn,gn,k) for k in POLICY_COUNTS];ix=nn[i].astype(int)-1
    hit[i]=np.maximum.accumulate(r["y"][s])[ix];basehit[i]=np.maximum.accumulate(r["y"][bl])[ix]
    profit[i]=np.cumsum(r["pay"][s])[ix]-100*nn[i]*(1-rebate)
    basepay[i]=np.cumsum(r["pay"][bl])[ix]-100*nn[i]*(1-rebate)
   for z,k in enumerate(POLICY_COUNTS):
    stake=100*nn[:,z].sum();net=profit[:,z].sum();bp=basepay[:,z].sum()
    result.append({"profile":profile,"spec":list(sp),"k":k,
     "profit":float(net),"profit_per_race":float(net/len(rows)),"roi":float(100*(1+net/stake)),
     "hit_rate":float(hit[:,z].mean()),"mean_count":float(nn[:,z].mean()),"min_count":int(nn[:,z].min()),
     "base_profit":float(bp),"base_hit_rate":float(basehit[:,z].mean()),"matched_profit_delta":float(net-bp)})
  print("SCREEN PROFILE",rows[0]["bet"],profile,"policies",len(result),flush=True)
 return result
def ident(a):return (a["profile"],tuple(a["spec"]),a["k"])
def freeze(s1,s2):
 d={ident(a):a for a in s2};allr=[{"policy":list(ident(a)),"fold1":a,"fold2":d[ident(a)]} for a in s1 if ident(a) in d]
 assert allr
 def worst(r,field):return min(r["fold1"][field],r["fold2"][field])
 def key(r):return (worst(r,"profit_per_race"),worst(r,"roi"),worst(r,"hit_rate"))
 # A profitable policy must be profitable in BOTH development folds.
 # No selection of a least-loss policy as a successful model.
 profitable=[r for r in allr if worst(r,"profit")>0]
 selected=max(profitable,key=key) if profitable else None
 highhit=max(profitable,key=lambda r:(worst(r,"hit_rate"),*key(r))) if profitable else None
 # Same-count research winners (not purchase recommendations). Preserve
 # diagnostics even if none is profitable; don't hide poor outcomes.
 per_count={}
 for k in POLICY_COUNTS:
  rr=[r for r in allr if r["fold1"]["k"]==k]
  if not rr:continue
  per_count[str(k)]=max(rr,key=lambda r:(worst(r,"matched_profit_delta"),worst(r,"hit_rate"),*key(r)))
 frontier=[];best=-math.inf
 for r in sorted(profitable,key=lambda r:(-worst(r,"hit_rate"),-worst(r,"profit_per_race"))):
  if worst(r,"profit_per_race")>best:frontier.append(r);best=worst(r,"profit_per_race")
 return {"selected":selected,"highest_hit_profitable":highhit,"profitable_count":len(profitable),"policies":len(allr),
  "diagnostic_best_by_count":per_count,"profitable_frontier":frontier},allr
def assess(rows,record):
 if record is None:return None,None
 profile,sp,k=record["policy"];pn,gn,mode=sp;out=[];base=[]
 for r in rows:
  pool=r["pools"][profile];s=sequence(r,pool,pn,gn,mode);n=count_for(r,s,pn,gn,k)
  assert n>=2
  ids=s[:n];assert set(ids)<=set(pool)
  out.append(rows_for(r,ids,pn,gn));base.append(rows_for(r,pool[rank(r["q9"][pool])][:n],"v9","ensemble"))
 return {"policy":record["policy"],"metrics":metric(out,True),"matched_baseline":metric(base,True),"matched":matched(out,base)},out
def study(b):
 fs,manifest=load(b);f0,f1,f2,h=fs;print("DATA",b,manifest,[len(f) for f in fs],flush=True)
 model0,i0=fit(f0);predictions(f1,model0);del model0;s1=screen(f1)
 model1,i1=fit(f0+f1);predictions(f2,model1);del model1;s2=screen(f2)
 frozen,grid=freeze(s1,s2);folder=OUT/b
 dump(folder/"frozen.json",frozen);dump(folder/"validation_grid.json",grid)
 print("FROZEN",b,json.dumps({"selected":frozen["selected"],"profitable_count":frozen["profitable_count"],"policies":frozen["policies"]},ensure_ascii=False),flush=True)
 model2,i2=fit(f0+f1+f2);predictions(h,model2)
 selected,rows=assess(h,frozen["selected"]);high,hr=assess(h,frozen["highest_hit_profitable"])
 diagnostics={}
 for k,rec in frozen["diagnostic_best_by_count"].items():
  val,rr=assess(h,rec);diagnostics[k]=val;dump(folder/f"diagnostic_count{k}_tickets.json",rr)
 if rows is not None:dump(folder/"selected_tickets.json",rows)
 if hr is not None:dump(folder/"highest_hit_tickets.json",hr)
 result={"bet":b,"manifest":manifest,"fits":[i0,i1,i2],"frozen":frozen,"holdout_selected":selected,"holdout_highest_hit":high,"holdout_count_diagnostics":diagnostics,
  "limits":["Historical holdout reused; V9 configuration selected using the same earlier folds, not fully nested.",
   "No pre-race market odds: conditional payout estimates learned from historical winning payouts. Not live market expected value.",
   "No one-point or skipped-race policy. Count caps and pool profiles are explicit research choices, not final settings. Adaptive sizes use predicted profit and are matched to same per-race size baselines.",
   "No claim of profitable strategy if none is profitable in both development periods. Diagnostic least-loss results are not recommendations.",
   "All five bet types studied separately; no simultaneous portfolio recommendation."]}
 dump(folder/"report.json",result);joblib.dump({"model":model2,"frozen":frozen},folder/"models.joblib",compress=3)
 print("COMPLETE",b,json.dumps({"selected":selected,"highest_hit":high,"diagnostics":diagnostics,"profitable_count":frozen["profitable_count"]},ensure_ascii=False),flush=True)
def combine():
 result={}
 for b in BETS:
  r=json.loads((Path("all_selection")/f"selection-{b}"/b/"report.json").read_text());assert r["bet"]==b
  assert all(v["metrics"]["races"]==r["manifest"]["sizes"][-1] for v in r["holdout_count_diagnostics"].values())
  result[b]=r
  print("SUMMARY",b,"profitable",r["frozen"]["profitable_count"],"selected",json.dumps(r["holdout_selected"]),flush=True)
  for k,x in r["holdout_count_diagnostics"].items():print("COUNT",b,k,json.dumps(x),flush=True)
 assert len({r["manifest"]["prepared_sha256"] for r in result.values()})==1
 dump(OUT/"summary.json",result);print("ALL V10 COMPLETE",flush=True)
def selftest():
 r={"bet":"wide","q":np.array([.4,.3,.3]),"inc":np.array([[1,1,0],[0,1,0],[0,0,1]],bool)}
 assert np.isclose(cover(r,[0,1]),.7) and np.isclose(cover(r,[0,2]),1.)
 r={"rid":"x","date":"2026-01-01","group":"x","k":2,"hit":True,"stake":200,"payout":250,"profit":60,"expected_profit":10,"coverage":.5}
 assert metric([r])["roi_with_points"]==130
 def q(k,p):return {"profile":"x","spec":["v9","ensemble","prob"],"k":k,"profit":p,"profit_per_race":p,"roi":100+p,"hit_rate":.5,"matched_profit_delta":p}
 a,_=freeze([q(2,-1),q(3,5)],[q(2,-1),q(3,6)]);assert a["selected"]["policy"][2]==3
 a,_=freeze([q(2,-1)],[q(2,-2)]);assert a["selected"] is None
 r={"bet":"wide","values":{("v9","ensemble"):np.array([2.,2.,1.5,.1])}}
 assert count_for(r,np.arange(4),"v9","ensemble","ev1.0")==3
 print("V10 SELFTEST PASSED",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--bet",choices=BETS);p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.combine:combine()
 elif a.bet:study(a.bet)
 else:p.error("specify bet or combine")
