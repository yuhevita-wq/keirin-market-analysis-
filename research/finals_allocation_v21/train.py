"""V21: allocation-only study on exact V20 head-context ablation composition.
No ticket changes, no race skip, same integer budgets, no live odds inputs.
Estimated-payout leveling is a proxy, not observed-odds dutching.
Freeze the V20 model by reproducing its saved ticket sets before allocating.
"""
import argparse,json,math,time,hashlib
from pathlib import Path
import importlib.util
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
import joblib
P=Path(__file__).resolve().parents[1]/"finals_pruning_v20/train.py"
sp=importlib.util.spec_from_file_location("v20",P)
v20=importlib.util.module_from_spec(sp);sp.loader.exec_module(v20)
v19=v20.v19;v18=v20.v18;v17=v20.v17
OUT=Path("allocation_v21")
BUDGETS=(2,3,5)
REGS=(.03,.15,.75)
CAPS=(.90,.99,1.)
OBJECTIVES=("return","log_utility")
OFFSETS=("uniform","leveling")
SHRINK=(.25,.5,.75,1.)
SEED=2112
DROP=tuple(range(228,235))+tuple(range(256,265))
GKEYS=tuple(v20.GK);DKEYS=tuple(v20.DK)
def dump(p,x):v17.dump(p,x)
def log(x):return np.log(np.maximum(x,1e-12))
def model_hash(p):
 with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def normalized(x):
 x=np.maximum(np.asarray(x,float),0);assert np.isfinite(x).all() and x.sum()>0
 return x/x.sum()
def rank(x):return v17.ranks(x)
def level_units(g,n,mult):
 # Exact max-min integer leveling with a one-unit floor. Each increment
 # goes to the currently smallest projected payout, with stable ties.
 g=np.asarray(g,float);assert len(g)==n and np.all(g>0) and np.isfinite(g).all()
 u=np.ones(n,dtype=int)
 for _ in range(n*(mult-1)):u[np.argmin(u*g)]+=1
 assert u.sum()==n*mult and u.min()>=1
 return u
def continuous_level(g,n,mult):
 # Water-fill the gross payout floor while preserving every ticket.
 # Solve sum(max(1,L/g_i))=budget; distribute extra units only.
 g=np.asarray(g,float);lo=0.;hi=float(np.max(g)*n*mult)
 for _ in range(70):
  mid=(lo+hi)/2
  if np.maximum(1.,mid/g).sum()>n*mult:hi=mid
  else:lo=mid
 u=np.maximum(1.,(lo+hi)/2/g)
 return normalized(np.maximum(u-1,0))
def integer_extra(s,n,mult):
 s=normalized(s);raw=s*n*(mult-1);flo=np.floor(raw+1e-10).astype(int)
 u=1+flo;remain=n*mult-int(u.sum())
 assert 0<=remain<=n
 if remain:u[np.argsort(-(raw-flo),kind="stable")[:remain]]+=1
 assert u.min()>=1 and u.sum()==n*mult
 return u
def clean(r):return {k:x for k,x in r.items() if k not in ("winner","payout")}
def features(r,p,g,d,ids):
 pp=p["conditional:0.03"];gg=np.maximum(g["learned:q99"],1e-9)
 dd=np.maximum(np.median(np.stack([d[k] for k in DKEYS]),axis=0),1e-12)
 factor=pp*gg;ev=np.minimum(factor,dd)
 a=pp[ids];b=gg[ids];c=dd[ids];e=ev[ids]
 gm=np.stack([g[k][ids] for k in GKEYS]);dm=np.stack([d[k][ids] for k in DKEYS])
 ps=np.stack([p[k][ids] for k in ("ensemble_base","v17_frozen","flat:0.03","conditional:0.03","tree:7","tree:15")])
 # Every input is available before the result. Ticket-relative ranks and
 # conditional context encode which branch of the frozen selection it is.
 x=[log(a),log(b),log(c),log(e),log(factor[ids]),log(factor[ids]/c),
    log(a/pp.sum()),log(a/np.sum(a)),log(b/np.median(b)),
    log(e/np.mean(e)),rank(a),rank(b),rank(c),rank(e),
    log(np.std(gm,axis=0)+1e-8)-log(b),log(np.std(dm,axis=0)+1e-8)-log(c),
    log(np.std(ps,axis=0)+1e-12)-log(a),log(np.mean(ps,axis=0)),
    log(np.max(gm,axis=0)/np.maximum(np.min(gm,axis=0),1e-9)),
    log(np.max(dm,axis=0)/np.maximum(np.min(dm,axis=0),1e-12)),
    log(r["frozen_p"][ids]),log(r["gbase"][ids]),log(r["direct"][ids]),
    log(a)*np.sum(a),log(e)*np.sum(a),log(a)*math.log(len(ids)),log(b)*math.log(len(ids)),
    log(e)*np.std(log(e)),log(b)*np.std(log(b))]
 for key in ("head","pair","reverse","line"):
  grp=r[key];z=grp[ids]
  m=np.bincount(grp,weights=pp);sel=np.bincount(z,weights=a,minlength=len(m))
  cnt=np.bincount(z,minlength=len(m))
  x.extend([log(m[z]),log(a/m[z]),log(sel[z]/m[z]),np.log1p(cnt[z])])
 X=np.column_stack(x);assert np.isfinite(X).all()
 return X,a,b,e,c
def allocation_rows(rows,m):
 out=[]
 for r in rows:
  inp=clean(r);p,g,d=v18.predict(inp,m)
  gross,prob=v19.value(inp,(p,g,d),m,"without_factor_offset")
  ids,forced=v17.select(gross)
  X,a,b,e,c=features(inp,p,g,d,ids)
  assert np.allclose(e,gross[ids]) and np.allclose(a,prob[ids])
  y=np.zeros(len(ids));hit=np.flatnonzero(ids==r["winner"])
  if len(hit):y[hit[0]]=r["payout"]
  out.append({"rid":r["rid"],"date":r["date"],"group":r["group"],
    "tickets":[list(r["cs"][i]) for i in ids],"ids":list(map(int,ids)),
    "n":len(ids),"x":X,"pay":y,"p":a,"g":b,"ev":e,"direct":c,
    "forced":int(forced)})
 return out
def prepare():
 c0,c1,c2,h,manifest,meta=v20.data()
 fs=[];keep=None
 for z in (c0,c1,c2,h):
  a,keep=v20.masked(z,"v18_head_context");fs.append(a)
 assert keep==[i for i in range(265) if i not in DROP]
 a,b,c,t=fs
 print("COMPOSITION_FIT_BEGIN",list(map(len,fs)),len(keep),flush=True)
 m0,i0=v18.fit(a);m1,i1=v18.fit(a+b);m2,i2=v18.fit(a+b+c)
 f1,f2,hh=[allocation_rows(r,m) for r,m in zip((b,c,t),(m0,m1,m2))]
 expected=json.loads(Path("v20_expected/refit_v18_head_context_rows.json").read_text())
 assert len(hh)==len(expected)==324
 for x,y in zip(hh,expected):
  assert x["rid"]==y["rid"] and x["tickets"]==y["tickets"] and x["n"]==y["k"],("V20 parity",x["rid"])
  assert np.isclose(x["pay"].sum()*100,y["payout"])
 st=sum(x["n"] for x in hh)*100;pay=sum(x["pay"].sum()*100 for x in hh);hits=sum(x["pay"].sum()>0 for x in hh)
 assert st==208500 and abs(pay-369690)<1e-5 and hits==40
 OUT.mkdir(exist_ok=True)
 joblib.dump({"model":m2,"keep":keep,"drop":DROP,"policy":v19.POLICY,
   "direct_keys":DKEYS,"payout_keys":GKEYS,"manifest":manifest,"upstream":meta,
   "source":"V20 refit_v18_head_context; exact reproduced 324/324"},
   OUT/"composition_model.joblib",compress=3)
 joblib.dump((f1,f2,hh),OUT/"allocation_rows.joblib",compress=3)
 dump(OUT/"composition_parity.json",{"matching":324,"stake":st,"payout":pay,"hits":int(hits),
   "roi":100*(pay/st+.05),"columns":len(keep),"removed_columns":list(DROP),
   "model_sha256":model_hash(OUT/"composition_model.joblib"),"fits":[i0,i1,i2]})
 print("COMPOSITION_PARITY",v17.json_text({"matching":324,"stake":st,"payout":pay,"hits":int(hits),
  "sha256":model_hash(OUT/"composition_model.joblib"),"features":f1[0]["x"].shape[1]}),flush=True)
 return f1,f2,hh
def pad(rows,scaler=None):
 X0=np.concatenate([r["x"] for r in rows])
 if scaler is None:scaler=StandardScaler().fit(X0)
 n=np.array([r["n"] for r in rows]);N=len(rows);K=int(n.max());D=X0.shape[1]
 X=np.zeros((N,K,D));mask=np.zeros((N,K),bool);Y=np.zeros((N,K));off={b:np.zeros((N,K)) for b in BUDGETS}
 for i,r in enumerate(rows):
  k=r["n"];z=np.clip(scaler.transform(r["x"]),-6,6);z-=z.mean(axis=0)
  X[i,:k]=z;mask[i,:k]=True;Y[i,:k]=r["pay"]
  for b in BUDGETS:
   # Small smoothing enables learned deviation from strict leveling.
   # Uniform offset and leveling offset compete on earlier periods.
   q=continuous_level(r["g"],k,b);off[b][i,:k]=log(.95*q+.05/k)
 return {"X":X,"mask":mask,"Y":Y,"n":n,"scaler":scaler,"off":off}
def weights(a,w,offset,b):
 z=a["X"]@w
 if offset=="leveling":z=z+a["off"][b]
 z=np.where(a["mask"],z,-np.inf)
 return softmax(z,axis=1)
def fit(rows):
 a=pad(rows);X=a["X"];Y=a["Y"];n=a["n"];win=Y[Y>0]
 assert len(win)>0
 models={};info=[];start=time.monotonic()
 for off,obj,cap,reg in __import__("itertools").product(OFFSETS,OBJECTIVES,CAPS,REGS):
  yy=np.minimum(Y,float(np.quantile(win,cap)));den=float(n.sum())
  def loss(w):
   val=0.;grad=np.zeros(X.shape[2])
   for b in BUDGETS:
    s=weights(a,w,off,b);extra=n*(b-1)
    gross=np.sum(yy*(1+extra[:,None]*s),axis=1)/(b*n)
    sc=np.ones(len(n)) if obj=="return" else 1/(1+gross)
    reward=gross if obj=="return" else np.log1p(gross)
    # Investment-weighted objective, matched budget per race.
    val-=np.dot(n,reward)/den/len(BUDGETS)
    ds=yy*extra[:,None]/(b*n[:,None])*sc[:,None]*n[:,None]/den
    dz=s*(ds-np.sum(s*ds,axis=1,keepdims=True))
    grad-=np.einsum("ij,ijk->k",dz,X)/len(BUDGETS)
   return float(val+.5*reg*np.dot(w,w)),grad+reg*w
  opt=minimize(loss,np.zeros(X.shape[2]),jac=True,method="L-BFGS-B",options={"maxiter":220,"ftol":1e-10,"gtol":1e-7})
  assert np.isfinite(opt.x).all() and np.isfinite(opt.fun)
  k=f"{off}_{obj}_cap{cap}_reg{reg}"
  models[k]={"offset":off,"coef":opt.x}
  info.append({"name":k,"iterations":int(opt.nit),"converged":bool(opt.success),"loss":float(opt.fun)})
 print("ALLOCATION_FIT",v17.json_text({"races":len(rows),"hit_races":len(win),"features":X.shape[2],"models":len(models),"seconds":time.monotonic()-start,"fits":info}),flush=True)
 return {"models":models,"scaler":a["scaler"],"info":info}
def predict(rows,model):
 # Mask target labels; only feature arrays and estimated payout enter
 # the allocator. pay zeros below are unused in weights computation.
 a=pad([{**{k:v for k,v in r.items() if k!="pay"},"pay":np.zeros(r["n"])} for r in rows],model["scaler"])
 return {(key,b):[s[i,:r["n"]] for i,r in enumerate(rows)]
  for key,z in model["models"].items() for b in BUDGETS for s in [weights(a,z["coef"],z["offset"],b)]}
def disp(g,u):
 p=np.asarray(g)*u
 return float(np.std(p)/max(np.mean(p),1e-12))
def allocations(rows,b,kind,ss=None,shrink=1.):
 out=[]
 for i,r in enumerate(rows):
  n=r["n"]
  if kind=="equal":u=np.full(n,b,int)
  elif kind=="leveling":
   lev=level_units(r["g"],n,b)
   if shrink==1:u=lev
   else:u=integer_extra((1-shrink)/n+shrink*(lev-1)/(n*(b-1)),n,b)
  else:
   s=np.asarray(ss[i]);u=integer_extra((1-shrink)/n+shrink*s,n,b)
  assert len(u)==n and u.min()>=1 and u.sum()==n*b
  st=100*n*b;paid=float(100*np.dot(u,r["pay"]));equal=float(100*b*r["pay"].sum())
  assert (paid>0)==(equal>0)
  out.append({"rid":r["rid"],"date":r["date"],"n":n,"stake":st,"payout":paid,"equal_payout":equal,
   "profit":paid-.95*st,"equal_profit":equal-.95*st,"hit":bool(paid>0),
   "delta":paid-equal,"units":u.tolist(),"tickets":r["tickets"],
   "projected_payout_cv":disp(r["g"],u),"projected_min_payout":float(100*np.min(r["g"]*u)),
   "max_share":float(u.max()/u.sum()),"changed":bool(np.any(u!=b))})
 return out
def metrics(rows,boot=False):
 n=len(rows);st=sum(r["stake"] for r in rows);p=sum(r["profit"] for r in rows);base=sum(r["equal_profit"] for r in rows)
 by=defaultdict(lambda:np.zeros(3))
 for r in rows:by[r["date"]]+=np.array([r["profit"],r["equal_profit"],r["stake"]])
 days=np.stack([by[k] for k in sorted(by)]);delta=days[:,0]-days[:,1]
 def dd(a):
  c=np.r_[0,np.cumsum(a)];return float(np.max(np.maximum.accumulate(c)-c))
 wins=[r["payout"] for r in rows if r["hit"]]
 out={"races":n,"hits":len(wins),"stake":st,"payout":sum(r["payout"] for r in rows),"profit":p,"equal_profit":base,
 "roi":100*(1+p/st),"equal_roi":100*(1+base/st),"delta":p-base,
 "delta_without_best_day":p-base-max(0.,float(delta.max())),
 "profit_without_largest":p-max(wins,default=0.),"profit_without_best_day":p-max(0.,float(days[:,0].max())),
 "drawdown":dd(days[:,0]),"equal_drawdown":dd(days[:,1]),
 "mean_projected_payout_cv":float(np.mean([r["projected_payout_cv"] for r in rows])),
 "mean_projected_min_payout":float(np.mean([r["projected_min_payout"] for r in rows])),
 "actual_hit_payout_median":float(np.median(wins)) if wins else 0.,
 "actual_hit_payout_q25":float(np.quantile(wins,.25)) if wins else 0.,
 "actual_hit_payout_q75":float(np.quantile(wins,.75)) if wins else 0.,
 "mean_max_share":float(np.mean([r["max_share"] for r in rows])),
 "changed_races":sum(r["changed"] for r in rows)}
 if boot:
  rng=np.random.default_rng(SEED);ix=rng.integers(0,len(days),(4000,len(days)));d=days[ix].sum(axis=1)
  out["paired_roi_delta_ci95"]=np.quantile(100*(d[:,0]-d[:,1])/d[:,2],[.025,.975]).tolist()
 return out
def spec_id(kind,b,name,shrink):return f"{kind}_{b}_{name}_{shrink}"
def screen(rows,model):
 pred=predict(rows,model);out={}
 for b in BUDGETS:
  for shrink in SHRINK:
   k=spec_id("leveling",b,"proxy",shrink)
   out[k]={"kind":"leveling","b":b,"name":"proxy","shrink":shrink,"m":metrics(allocations(rows,b,"leveling",shrink=shrink))}
  for name in model["models"]:
   for shrink in SHRINK:
    k=spec_id("learned",b,name,shrink)
    out[k]={"kind":"learned","b":b,"name":name,"shrink":shrink,"m":metrics(allocations(rows,b,"learned",pred[name,b],shrink))}
 return out
def freeze(a,b):
 frozen={}
 for budget in BUDGETS:
  for kind in ("leveling","learned"):
   rs=[{**{k:v for k,v in x.items() if k!="m"},"id":key,"dev":[x["m"],b[key]["m"]]}
    for key,x in a.items() if x["b"]==budget and x["kind"]==kind]
   def score(r):
    m=r["dev"];return (min(x["delta_without_best_day"]/x["stake"] for x in m),min(x["delta"]/x["stake"] for x in m),sum(x["delta"] for x in m))
   ok=[x for x in rs if all(m["delta"]>0 and m["delta_without_best_day"]>=0 for m in x["dev"])]
   # Profit and robustness primary; separate risk-oriented candidate
   # only when both development folds lower drawdown.
   risk=[x for x in rs if all(m["drawdown"]<=m["equal_drawdown"] for m in x["dev"])]
   frozen[f"{kind}_{budget}"]={"selected":max(ok,key=score) if ok else None,
    "diagnostic":max(rs,key=score),"risk_diagnostic":max(risk,key=score) if risk else None,
    "tested":len(rs),"supported":len(ok)}
 return frozen
def study():
 f1,f2,h=prepare()
 dates=sorted({r["date"] for r in f1});cut=dates[int(.60*len(dates))]
 tr=[r for r in f1 if r["date"]<cut];va=[r for r in f1 if r["date"]>=cut]
 assert max(r["date"] for r in tr)<min(r["date"] for r in va)<min(r["date"] for r in f2)<min(r["date"] for r in h)
 m0=fit(tr);m1=fit(f1)
 a,b=screen(va,m0),screen(f2,m1);frozen=freeze(a,b)
 dump(OUT/"development.json",{"val1":a,"val2":b})
 dump(OUT/"frozen.json",frozen)
 print("ALLOCATION_FROZEN",v17.json_text({"fold_sizes":[len(tr),len(va),len(f1),len(f2),len(h)],
  "supported":{k:v["supported"] for k,v in frozen.items()}}),flush=True)
 m2=fit(f1+f2);pred=predict(h,m2)
 joblib.dump({"model":m2,"frozen":frozen,"composition_hash":model_hash(OUT/"composition_model.joblib"),
  "budgets":BUDGETS,"kind":"V21 allocation only; estimated payout leveling proxy"},OUT/"allocation_model.joblib",compress=3)
 result={}
 for budget in BUDGETS:
  eq=allocations(h,budget,"equal");result[str(budget)]={"equal":metrics(eq,True)}
  dump(OUT/f"equal_{budget}.json",eq)
  for kind in ("leveling","learned"):
   z=frozen[f"{kind}_{budget}"]
   for name,spec in [("selected",z["selected"]),("diagnostic",z["diagnostic"]),("risk_diagnostic",z["risk_diagnostic"])]:
    if spec is None:continue
    rows=allocations(h,budget,kind,pred[spec["name"],budget] if kind=="learned" else None,spec["shrink"])
    assert [(r["rid"],r["tickets"],r["stake"],r["hit"]) for r in rows]==[(r["rid"],r["tickets"],r["stake"],r["hit"]) for r in eq]
    result[str(budget)][f"{kind}_{name}"]={"spec":spec,"metrics":metrics(rows,True)}
    dump(OUT/f"{kind}_{name}_{budget}.json",rows)
  strict=allocations(h,budget,"leveling",shrink=1.)
  result[str(budget)]["leveling_strict_proxy"]={"metrics":metrics(strict,True)}
  dump(OUT/f"leveling_strict_{budget}.json",strict)
  print("ALLOCATION_RESULT",budget,v17.json_text(result[str(budget)]),flush=True)
 dump(OUT/"report.json",{"composition":"V20 head-context refit, 324/324 exact reproduction",
  "fold_sizes":[len(tr),len(va),len(f1),len(f2),len(h)],"frozen":frozen,"holdout":result,
  "limitations":["No observed purchase-time odds in these prepared artifacts. Leveling uses V20 estimated conditional payout, not actual market odds; historical final odds are not treated as available before purchase.",
  "Exact V20 model regenerated with original hyperparameters and saved; all 324 ticket sets checked against V20 artifact. No composition tuning.",
  "Research budgets 2/3/5 x number of tickets, every ticket at least 100 yen; at 1 unit per ticket all methods identical. No prescribed real bankroll.",
  "Risk and return objectives use historical capped reward in training; all final results use actual unmodified payouts. 5% rebate assumed.",
  "Same historical holdout repeatedly used; not an independent November evaluation. No actual bet, deployment or promise of profits."]})
 print("V21_COMPLETE",flush=True)
def selftest():
 g=np.array([2.,5.,10.]);u=level_units(g,3,3)
 assert u.sum()==9 and min(u)>=1
 # Verify max-min optimum by enumeration for this small example.
 opts=[min(np.array([i,j,9-i-j])*g) for i in range(1,8) for j in range(1,9-i) if 9-i-j>=1]
 assert min(u*g)==max(opts)
 assert np.all(integer_extra(np.ones(3)/3,3,2)==2)
 assert len(DROP)==16 and len(GKEYS)==len(DKEYS)==5
 print("V21 SELFTEST PASSED",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 else:study()
