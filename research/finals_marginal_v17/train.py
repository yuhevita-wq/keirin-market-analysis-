"""V17: learn marginal contribution of EVERY legal ordered podium.
No point grid, count search, fixed formation, prescribed hit bonus, odds input,
or change to V11. All candidates remain available. Equal 100-yen research
stakes, actual net cost 95 yen under the existing 5% rebate assumption.
Keep the previously required at-least-two/all-finals constraint explicit.
Probabilities of exclusive winning tickets add; learn conditional calibration
and payoff, not fictitious pairwise correlations between winning tickets.
"""
import argparse,math,json,time,itertools,warnings,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import joblib
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
import importlib.util
P=Path(__file__).resolve().parents[1]/"finals_allocation_v11/train.py"
spec=importlib.util.spec_from_file_location("allocation_v11",P)
v11=importlib.util.module_from_spec(spec);spec.loader.exec_module(v11)
v=v11.v
OUT=Path("marginal_output")
B="3rentan";SEED=1712;NET_COST=.95;MIN_TICKETS=2
REGS=(.03,.15,.75)
CAPS=("raw","q99")
def json_default(x):
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,np.ndarray):return x.tolist()
 raise TypeError(f"Unsupported JSON type: {type(x).__name__}")
def json_text(x,**kwargs):return json.dumps(x,default=json_default,allow_nan=False,**kwargs)
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix(p.suffix+".tmp")
 tmp.write_text(json_text(x,ensure_ascii=False,indent=2),encoding="utf-8")
 tmp.replace(p)
def norm(p):
 p=np.maximum(np.asarray(p,float),1e-14);return p/p.sum()
def log(p):return np.log(np.maximum(p,1e-14))
def order(p):return np.argsort(-p,kind="stable")
def ranks(p):
 x=np.empty(len(p));x[order(p)]=np.arange(len(p))/max(len(p)-1,1);return x
def encode(keys):
 u={k:i for i,k in enumerate(sorted(set(keys)))}
 return np.asarray([u[k] for k in keys],int)
def finite(x):
 x=np.asarray(x,np.float32);x[~np.isfinite(x)]=np.nan;return x
def soft(z):return np.exp(z-logsumexp(z))
def make_input(r,old_policy):
 # Only pre-race features from immutable V11 pipeline. The original
 # model forecasts are not overwritten by selection-layer calibration.
 p=norm(r["q9"]);p5=norm(r["p5"]);p0=norm(r["p0"]);cs=r["cs"];n=len(cs)
 assert len(set(cs))==n and all(len(t)==3 and len(set(t))==3 for t in cs)
 probs=np.stack([norm(r["prob"][k]) for k in ("v9","log0.03_blend","log0.15_blend","tree_blend")])
 g=np.stack([r["payout_est"][k] for k in ("ridge10.0","ridge50.0","poisson0.95","poisson0.99","poisson1.0","gamma","ensemble")])
 d=np.stack([r["values"]["v9",k] for k in ("direct0.95","direct0.99")])
 pmean=probs.mean(axis=0);gbase=np.maximum(r["payout_est"]["ensemble"],1.)
 direct=np.maximum(d.mean(axis=0),1e-9)
 car=r["car_ix"];head=car[:,0];second=car[:,1];third=car[:,2]
 pair=encode([t[:2] for t in cs]);reverse=encode([tuple(sorted(t[:2])) for t in cs])
 pattern=encode([tuple({z:i for i,z in enumerate(dict.fromkeys(k))}[z] for z in k) for k in [(int(r["line_keys"][i]),) for i in range(n)]])
 # line_keys is the original ordered line signature ID. Use it directly,
 # plus actual first-two ordered/unordered rider groupings.
 lk=r["line_keys"]
 blocks=[r["F"],log(probs.T),log(g.T),log(d.T),probs.std(axis=0),g.std(axis=0)/gbase,
  pmean-p,p-p5,p5-p0,log(pmean*gbase),ranks(p),ranks(pmean),ranks(pmean*gbase),ranks(direct)]
 # Learn which actual winner branch / first-two branch / line signature
 # has support. Group summaries depend on the entire race, not on a fixed
 # top-k cutoff or on any realized winner.
 for ids in (head,second,third,pair,reverse,lk):
  count=np.bincount(ids);m=np.bincount(ids,weights=p);m5=np.bincount(ids,weights=p5);mp=np.bincount(ids,weights=pmean)
  val=np.bincount(ids,weights=pmean*gbase);dd=np.bincount(ids,weights=direct)
  peak=np.full(len(count),0.);np.maximum.at(peak,ids,p)
  blocks.extend([count[ids],log(m[ids]),log(m5[ids]),log(mp[ids]),log(p/m[ids]),
   log(pmean/mp[ids]),log(val[ids]),log(dd[ids]),p/np.maximum(peak[ids],1e-14)])
 X=finite(np.column_stack(blocks))
 profile,sp,k=old_policy;pn,gn,mode=sp
 seq=v.sequence(r,r["pools"][profile],pn,gn,mode)
 old=seq[:v.count_for(r,seq,pn,gn,k)]
 assert len(old)>=MIN_TICKETS
 # Precomputed group features for conditional first-two and third models.
 groups=[np.flatnonzero(pair==i) for i in range(int(pair.max())+1)]
 gx=[];gp=[]
 with warnings.catch_warnings():
  warnings.simplefilter("ignore",RuntimeWarning)
  for ix in groups:
   w=p[ix]/p[ix].sum();a=X[ix];ok=np.isfinite(a);den=(w[:,None]*ok).sum(axis=0)
   mean=np.divide((w[:,None]*np.where(ok,a,0.)).sum(axis=0),den,out=np.full(X.shape[1],np.nan),where=den>0)
   gx.append(np.r_[len(ix),mean,np.nanmax(a,axis=0)]);gp.append(p[ix].sum())
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"cs":cs,"n":n,"X":X,"p":p,"p5":p5,
  "pmean":pmean,"gbase":gbase,"direct":direct,"old":np.asarray(old,int),"head":head,"pair":pair,
  "reverse":reverse,"line":lk,"groups":groups,"GX":finite(gx),"GP":norm(gp)}
def attach_label(r,x):
 y=np.flatnonzero(r["y"]);assert len(y)==1 and r["pay"][y[0]]>0 and np.sum(r["pay"]>0)==1
 return {**x,"winner":int(y[0]),"payout":float(r["pay"][y[0]])/100.}
def convert(rows,policy):
 out=[]
 for r in rows:
  inp=make_input({k:x for k,x in r.items() if k not in ("y","pay","true")},policy)
  out.append(attach_label(r,inp))
 return out
def make_transform(X):
 im=SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True)
 sc=StandardScaler();z=sc.fit_transform(im.fit_transform(X))
 return (im,sc),np.ascontiguousarray(np.clip(z,-8,8),np.float32)
def transform(t,X):
 im,sc=t;return np.ascontiguousarray(np.clip(sc.transform(im.transform(X)),-8,8),np.float32)
def choice_data(rows,kind):
 XX=[];offset=[];yy=[];lens=[]
 for r in rows:
  y=r["winner"]
  if kind=="flat":x,p,k=r["X"],r["p"],y
  elif kind=="prefix":x,p,k=r["GX"],r["GP"],r["pair"][y]
  elif kind=="third":
   ix=r["groups"][r["pair"][y]];x,p,k=r["X"][ix],norm(r["p"][ix]),int(np.flatnonzero(ix==y)[0])
  else:raise ValueError(kind)
  XX.append(x);offset.append(log(p));yy.append(int(k));lens.append(len(p))
 return np.concatenate(XX),np.concatenate(offset),np.asarray(yy),np.asarray(lens)
def fit_choice(rows,kind):
 X,z,y,lens=choice_data(rows,kind);t,x=make_transform(X);del X
 st=np.r_[0,np.cumsum(lens)[:-1]];target=st+y;models={};info={}
 for reg in REGS:
  def fn(w):
   raw=z+x@w.astype(np.float32);mx=np.maximum.reduceat(raw,st);e=np.exp(raw-np.repeat(mx,lens));den=np.add.reduceat(e,st)
   p=e/np.repeat(den,lens);p[target]-=1.
   loss=float(np.mean(mx+np.log(den)-raw[target])+.5*reg*np.dot(w,w))
   return loss,(x.T@p.astype(np.float32)).astype(float)/len(rows)+reg*w
  opt=minimize(fn,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":180,"ftol":1e-8,"gtol":1e-6})
  assert np.isfinite(opt.fun) and np.isfinite(opt.x).all()
  models[str(reg)]=opt.x;info[str(reg)]={"iterations":int(opt.nit),"converged":bool(opt.success),"objective":float(opt.fun)}
 print("CHOICE FIT",kind,len(rows),len(z),x.shape[1],json_text(info),flush=True)
 return {"transform":t,"coef":models},info
def choice_delta(m,X,reg):
 return transform(m["transform"],X)@m["coef"][str(reg)].astype(np.float32)
def cap_value(rows,cap):
 return float(max(r["payout"] for r in rows)) if cap=="raw" else float(np.quantile([r["payout"] for r in rows],.99))
def fit_offset(X,y,base,weights,regs):
 # Poisson quasi-likelihood estimates conditional mean, not a claim that
 # payout follows a Poisson distribution. Offset is the original V10
 # estimate; regularized correction learns systematic prediction error.
 t,x=make_transform(X);z=log(base);weights=np.asarray(weights,float);weights/=weights.sum()
 scale=max(float(np.dot(weights,y)),1.)
 models={};infos={}
 for reg in regs:
  def fn(w):
   lin=z+x@w[1:].astype(np.float32)+w[0]
   # Numerical clipping only; penalize excursions so the derivative
   # remains consistent with the clipped exponential loss.
   clipped=np.clip(lin,-25,25);mu=np.exp(clipped)
   excess=lin-clipped
   loss=np.dot(weights,mu-y*lin+.5*excess**2)/scale+.5*reg*np.dot(w[1:],w[1:])
   d=weights*(mu*(lin==clipped)-y+excess)/scale
   grad=np.r_[d.sum(),(x.T@d.astype(np.float32)).astype(float)]+np.r_[0.,reg*w[1:]]
   return float(loss),grad
  o=minimize(fn,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",options={"maxiter":180,"ftol":1e-8,"gtol":1e-6})
  assert np.isfinite(o.fun) and np.isfinite(o.x).all()
  models[str(reg)]=o.x;infos[str(reg)]={"iterations":int(o.nit),"converged":bool(o.success),"objective":float(o.fun)}
 return {"transform":t,"coef":models},infos
def offset_predict(m,X,base,reg):
 w=m["coef"][str(reg)];return np.exp(np.clip(log(base)+w[0]+transform(m["transform"],X)@w[1:].astype(np.float32),-25,25))
def fit(rows):
 start=time.monotonic();choice={};info={}
 for k in ("flat","prefix","third"):
  choice[k],info[k]=fit_choice(rows,k)
 X=np.concatenate([r["X"] for r in rows]);lens=[r["n"] for r in rows]
 st=np.r_[0,np.cumsum(lens)[:-1]];yidx=st+np.array([r["winner"] for r in rows])
 base_g=np.concatenate([r["gbase"] for r in rows]);base_d=np.concatenate([r["direct"] for r in rows])
 w=np.repeat(1/np.asarray(lens),lens);w/=w.mean()
 payout=np.asarray([r["payout"] for r in rows]);gross=np.zeros(len(X));gross[yidx]=payout
 hurdle={};direct={};tree={}
 for cap in CAPS:
  lim=cap_value(rows,cap);target=np.minimum(gross,lim)
  hurdle[cap],info[f"payout_{cap}"]=fit_offset(X[yidx],target[yidx],base_g[yidx],np.ones(len(rows)),REGS)
  direct[cap],info[f"direct_{cap}"]=fit_offset(X,target,base_d,w.copy(),REGS)
  # Nonlinear direct mean model, trained on all legal candidates.
  m=HistGradientBoostingRegressor(loss="poisson",max_iter=200,max_leaf_nodes=15,min_samples_leaf=100,
    learning_rate=.04,l2_regularization=20.,early_stopping=False,max_bins=64,random_state=SEED)
  m.fit(X,target,sample_weight=w);tree[cap]=m
  info[f"tree_{cap}"]={"iterations":int(m.n_iter_),"cap":lim}
  print("RETURN FIT",cap,"races",len(rows),"candidate_rows",len(X),"cap",lim,flush=True)
 report={"races":len(rows),"candidates":len(X),"features":X.shape[1],"fits":info,"seconds":time.monotonic()-start,"models":23}
 print("FIT COMPLETE",json_text(report),flush=True)
 return {"choice":choice,"hurdle":hurdle,"direct":direct,"tree":tree},report
def predict(r,m):
 # Complete probability distribution with optional learned correction.
 # The underlying V9 vector is retained unchanged, not overwritten.
 p={"frozen":r["p"]}
 for reg in REGS:
  name=str(reg)
  p[f"flat:{name}"]=soft(log(r["p"])+choice_delta(m["choice"]["flat"],r["X"],reg))
  prefix=soft(log(r["GP"])+choice_delta(m["choice"]["prefix"],r["GX"],reg))
  z=log(r["p"])+choice_delta(m["choice"]["third"],r["X"],reg);q=np.zeros(r["n"])
  for mass,ix in zip(prefix,r["groups"]):q[ix]=mass*soft(z[ix])
  assert np.isclose(q.sum(),1.);p[f"conditional:{name}"]=q
 g={"frozen":r["gbase"]};d={"frozen":r["direct"]}
 for cap in CAPS:
  for reg in REGS:
   name=f"{cap}:{reg}"
   g[name]=offset_predict(m["hurdle"][cap],r["X"],r["gbase"],reg)
   d[name]=offset_predict(m["direct"][cap],r["X"],r["direct"],reg)
  d[f"tree:{cap}"]=np.maximum(m["tree"][cap].predict(r["X"]),0.)
 assert all(np.isfinite(x).all() for x in [*p.values(),*g.values(),*d.values()])
 return p,g,d
def infer(rows,m):
 return [predict({k:x for k,x in r.items() if k not in ("winner","payout")},m) for r in rows]
def specs():
 probs=["frozen"]+[f"{k}:{r}" for k in ("flat","conditional") for r in REGS]
 gains=["frozen"]+[f"{c}:{r}" for c in CAPS for r in REGS]
 a=[("hurdle",p,g) for p in probs for g in gains]
 a += [("direct",None,g) for g in gains+[f"tree:{c}" for c in CAPS]]
 # Ensembles use equal means of explicitly matched learned models.
 # No tuning of hit bonuses or point penalties.
 a += [("ensemble",f"{k}:{r}",f"{c}:{r}") for k in ("flat","conditional") for c in CAPS for r in REGS]
 return a
def value(pred,s):
 p,g,d=pred;kind,pk,gk=s
 if kind=="hurdle":return p[pk]*g[gk],p[pk]
 if kind=="direct":return d[gk],p["frozen"]
 return .5*(p[pk]*g[gk]+d[gk]),p[pk]
def select(gross):
 # A 3rentan ticket adds one mutually exclusive event. Expected net
 # contribution is E[gross payout] - actual net ticket cost.
 # All positive marginal contributions included; no count cutoff.
 # The user's existing requirement of >=2 every final is explicit.
 ids=np.flatnonzero(gross>NET_COST)
 forced=max(0,MIN_TICKETS-len(ids))
 if forced:
  ids=np.asarray([*ids,*[i for i in order(gross) if i not in ids][:forced]],int)
 return np.sort(ids),forced
def make_row(r,ids,forced=0,p=None,gross=None):
 k=len(ids);assert k>=MIN_TICKETS and len(set(ids))==k
 hit=r["winner"] in ids;pay=r["payout"]*100 if hit else 0.
 old=set(map(int,r["old"]));new=set(map(int,ids));added=new-old;removed=old-new
 y=r["winner"];add_pay=r["payout"]*100 if y in added else 0.;rem_pay=r["payout"]*100 if y in removed else 0.
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"k":k,"hit":bool(hit),"stake":100*k,"payout":pay,
 "profit":pay-100*NET_COST*k,"forced":forced,"tickets":[list(r["cs"][i]) for i in ids],
 "coverage":float((r["p"] if p is None else p)[ids].sum()),
 "added_count":len(added),"removed_count":len(removed),"added_net":add_pay-100*NET_COST*len(added),
 "removed_net":rem_pay-100*NET_COST*len(removed),
 "estimated_net":float(100*np.sum(gross[ids]-NET_COST)) if gross is not None else None}
def metric(rows,boot=False):
 n=len(rows);st=sum(r["stake"] for r in rows);pa=sum(r["payout"] for r in rows);net=sum(r["profit"] for r in rows)
 days=defaultdict(lambda:[0.,0.])
 for r in rows:days[r["date"]][0]+=r["profit"];days[r["date"]][1]+=r["stake"]
 a=np.asarray([days[d] for d in sorted(days)]);cum=np.r_[0,np.cumsum(a[:,0])]
 m={"races":n,"hits":sum(r["hit"] for r in rows),"hit_rate":float(np.mean([r["hit"] for r in rows])),
 "mean_count":st/(100*n),"min_count":min(r["k"] for r in rows),"max_count":max(r["k"] for r in rows),
 "count_distribution":dict(Counter(str(r["k"]) for r in rows)),"stake":st,"payout":pa,"profit":net,
 "roi":100*(1+net/st),"roi_no_rebate":100*pa/st,"profit_per_race":net/n,
 "profit_without_max_payout":net-max(r["payout"] for r in rows),
 "profit_without_best_day":net-max(0.,max(a[:,0])),"max_daily_drawdown":float((np.maximum.accumulate(cum)-cum).max()),
 "forced_minimum_races":sum(r["forced"]>0 for r in rows),"forced_tickets":sum(r["forced"] for r in rows),
 "added_tickets":sum(r["added_count"] for r in rows),"removed_tickets":sum(r["removed_count"] for r in rows),
 "added_net":sum(r["added_net"] for r in rows),"removed_net":sum(r["removed_net"] for r in rows)}
 if boot:
  rng=np.random.default_rng(SEED);ix=rng.integers(0,len(a),(3000,len(a)));s=a[ix].sum(axis=1)
  m["roi_day_bootstrap95"]=np.quantile(100*(1+s[:,0]/s[:,1]),[.025,.975]).tolist()
 return m
def evaluate(rows,preds,s,detail=False):
 rr=[];comp=[];nll=[];branch=[];brier=[];resid=[]
 for r,pred in zip(rows,preds):
  gross,p=value(pred,s);ids,forced=select(gross);rr.append(make_row(r,ids,forced,p,gross))
  y=r["winner"];nll.append(-math.log(max(p[y],1e-14)));branch.append(-math.log(max(p[r["pair"]==r["pair"][y]].sum(),1e-14)))
  target=np.zeros(r["n"]);target[y]=r["payout"]
  brier.append(float(np.sum(p*p)-2*p[y]+1))
  resid.append(float(np.sum(gross-target)))
  if detail:
   base=order(r["p"])[:len(ids)];comp.append(make_row(r,base))
 m=metric(rr,detail);m.update(podium_nll=float(np.mean(nll)),prefix_nll=float(np.mean(branch)),brier=float(np.mean(brier)),
  mean_predicted_gross_minus_actual=float(np.mean(resid)))
 return m,rr,comp
def screen(rows,p):
 result={}
 for i,s in enumerate(specs()):
  result[str(i)]=evaluate(rows,p,s)[0]
 return result
def freeze(a,b):
 # No forced target hit rate; retain non-dominated profit/coverage
 # policies based on two development periods, not on holdout.
 rows=[]
 for i,s in enumerate(specs()):
  x,y=a[str(i)],b[str(i)]
  rows.append({"id":i,"spec":s,"worst_profit_per_race":min(x["profit_per_race"],y["profit_per_race"]),
   "worst_roi":min(x["roi"],y["roi"]),"worst_hit":min(x["hit_rate"],y["hit_rate"]),
   "robust_black_both":bool(min(x["profit_without_best_day"],y["profit_without_best_day"],x["profit_without_max_payout"],y["profit_without_max_payout"])>0),
   "positive_both":bool(min(x["profit"],y["profit"])>0)})
 def dom(x,y):
  keys=("worst_profit_per_race","worst_roi","worst_hit")
  return all(x[k]>=y[k] for k in keys) and any(x[k]>y[k] for k in keys)
 front=[x for x in rows if not any(dom(y,x) for y in rows)]
 ok=[x for x in rows if x["robust_black_both"]];positive=[x for x in rows if x["positive_both"]]
 best=lambda z:max(z,key=lambda x:(x["worst_profit_per_race"],x["worst_roi"],x["worst_hit"])) if z else None
 chosen={"robust_profit":best(ok),"positive_profit":best(positive),"profit_diagnostic":best(rows),
  "roi_diagnostic":max(rows,key=lambda x:(x["worst_roi"],x["worst_hit"])),
  "hit_diagnostic":max(rows,key=lambda x:(x["worst_hit"],x["worst_roi"]))}
 return chosen,front,rows
def study():
 f1,f2,h,manifest=v11.prepare(B)
 frozen=json.loads((Path("v10")/B/"frozen.json").read_text());policy=frozen["selected"]["policy"]
 a,b,t=[convert(rr,policy) for rr in (f1,f2,h)];del f1,f2,h
 print("DATA",list(map(len,(a,b,t))),"features",a[0]["X"].shape[1],flush=True)
 days=sorted({r["date"] for r in a});cut=days[int(.6*len(days))]
 tr=[r for r in a if r["date"]<cut];va=[r for r in a if r["date"]>=cut]
 assert tr and va and max(r["date"] for r in tr)<min(r["date"] for r in va)<min(r["date"] for r in b)
 m0,i0=fit(tr);p1=infer(va,m0);del m0
 m1,i1=fit(a);p2=infer(b,m1);del m1
 s1,s2=screen(va,p1),screen(b,p2);chosen,front,grid=freeze(s1,s2)
 dump(OUT/"frozen.json",{"selected":chosen,"frontier":front,"grid":grid,"original_policy":policy})
 dump(OUT/"development.json",{"validation1":s1,"validation2":s2})
 print("FROZEN",json_text(chosen),flush=True)
 m2,i2=fit(a+b);joblib.dump({"model":m2,"selected":chosen,"frontier":front,"manifest":manifest,"original_policy":policy},OUT/"model.joblib",compress=3)
 ph=infer(t,m2);original=[make_row(r,r["old"]) for r in t];base=metric(original,True);dump(OUT/"original_holdout.json",original)
 results={}
 for rec in [*front,*[x for x in chosen.values() if x is not None]]:
  k=str(rec["id"])
  if k in results:continue
  mt,rr,same=evaluate(t,ph,rec["spec"],True)
  # Audit composition benefit at equal count and old policy additions.
  mt["new_hits_vs_same_count"]=sum(x["hit"] and not y["hit"] for x,y in zip(rr,same))
  mt["lost_hits_vs_same_count"]=sum(y["hit"] and not x["hit"] for x,y in zip(rr,same))
  mt["changed_vs_same_count"]=sum(set(map(tuple,x["tickets"]))!=set(map(tuple,y["tickets"])) for x,y in zip(rr,same))
  assert abs((mt["added_net"]-mt["removed_net"])-(mt["profit"]-base["profit"]))<1e-6
  res={"frozen":rec,"holdout":mt,"same_count_probability":metric(same,True),
   "development1":s1[k],"development2":s2[k]}
  results[k]=res;dump(OUT/f"holdout_policy{k}.json",rr)
  # Store every legal ticket's expected marginal contribution for audit.
  audit=[]
  for r,pred in zip(t,ph):
   g,p=value(pred,rec["spec"]);ids,forced=select(g);selected=set(map(int,ids))
   audit.append({"rid":r["rid"],"forced":forced,"tickets":[{"ticket":list(c),"probability":float(p[i]),
    "gross_estimate_yen":float(g[i]*100),"marginal_net_yen":float((g[i]-NET_COST)*100),
    "selected":i in selected,"old":i in set(r["old"])} for i,c in enumerate(r["cs"])]})
  dump(OUT/f"marginal_policy{k}.json",audit)
  print("RESULT",k,json_text(res),flush=True)
 dump(OUT/"report.json",{"manifest":manifest,"fits":[i0,i1,i2],"original":base,"selected":chosen,
  "frontier":front,"results":results,"limits":[
   "All legal ordered triples evaluated; no predefined count range or fixed formation. Prior >=2/all-finals constraint may force negative marginal tickets; explicitly reported.",
   "Choice of marginal estimators and regularization is development-only; no fixed hit bonus or arbitrary per-ticket cost.",
   "V11 upstream unchanged. V10 OOF forecasts reconstructed; V9 probabilities used unchanged as base. New selection-layer calibration is separate.",
   "Expected gross uses historical payouts as labels, not actual current odds. No guarantee of profitability or ability to estimate true market EV.",
   "Fixed 100-yen unit and assumed 5% rebate. No stake learning; no production change.",
   "324 reused historical holdout, no fresh unseen test. Raw/q99 cap only affects fitted targets, not realized evaluation."]})
 print("BASELINE",json_text(base),flush=True);print("COMPLETE V17",len(t),len(specs()),flush=True)
def selftest():
 g=np.array([.12,1.1,.95,2.,.4]);ix,forced=select(g);assert list(ix)==[1,3] and forced==0
 ix,forced=select(np.array([.1,.2,.4,.3]));assert list(ix)==[2,3] and forced==2
 ix,forced=select(np.full(504,1.2));assert len(ix)==504 and forced==0
 p=np.array([.1,.2,.3,.4]);g=np.array([2.,4.,6.,8.]);d=g*p
 assert np.allclose(value(({"frozen":p},{"frozen":g},{"frozen":d}),("hurdle","frozen","frozen"))[0],d)
 # Exercise real metric -> freeze -> result JSON, including numpy scalars.
 import tempfile
 r={"rid":"test","date":"2026-01-01","group":"test","n":4,"cs":[(1,2,3),(1,3,2),(2,1,3),(2,3,1)],"p":p,"pair":np.array([0,1,2,3]),"winner":0,"payout":5.,"old":np.array([0,1])}
 rr=make_row(r,np.array([0,2]),np.int64(0),p,d)
 m=metric([rr],True)
 aa={str(i):dict(m) for i in range(len(specs()))}
 chosen,front,grid=freeze(aa,aa)
 obj={"selected":chosen,"frontier":front,"grid":grid,"metric":m,"np_bool":np.bool_(True),"np_int":np.int64(3),"np_array":np.array([1.,2.])}
 with tempfile.TemporaryDirectory() as td:
  out=Path(td)/"test.json";dump(out,obj)
  saved=json.loads(out.read_text());assert saved["np_bool"] is True and saved["np_int"]==3 and saved["np_array"]==[1.,2.]
  assert saved["selected"]["profit_diagnostic"]["positive_both"] is True
  assert len(saved["grid"])==len(specs())
  assert json.loads(json_text(chosen))==saved["selected"]
 print("V17 METRIC FREEZE JSON ROUNDTRIP PASSED",flush=True)
 print("V17 ALL CANDIDATE MARGINAL SELFTEST PASSED",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 else:study()
