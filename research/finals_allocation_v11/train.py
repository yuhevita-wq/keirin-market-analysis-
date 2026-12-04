"""V11: learn stake allocation ONLY, on immutable V10 ticket sets.
Identical race budgets, ticket sets, hit counts, 100-yen integer units.
Fit chronological allocation policies on realized reward labels only.
No race selection, no ticket elimination, no final odds as features.
"""
import argparse,json,math,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import joblib
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import importlib.util
P=Path(__file__).resolve().parents[1]/"finals_selection_v10"/"train.py"
spec=importlib.util.spec_from_file_location("selection_v10",P)
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
OUT=Path("allocation_output")
BETS=("2shatan","3rentan")
BUDGETS=(2,3,5) # equal baseline units per ticket, NOT proposed stake sizes
REGS=(.03,.15,.75)
CAPS=(.90,.99)
OBJECTIVES=("return","utility")
SHRINK=(.25,.5,1.)
SEED=1211
def dump(p,x):v.dump(p,x)
def frozen_path(b):return Path("v10")/b
def key(policy):return json.dumps(policy,separators=(",",":"))
def policies(b):
 root=frozen_path(b)
 z=json.loads((root/"frozen.json").read_text())
 # All V10 count-specific diagnostics and the two frozen development
 # champions. No cherry-picking using the already inspected holdout.
 records={}
 for name,rec in [("selected",z["selected"]),("highest_hit",z["highest_hit_profitable"])]+[(f"count{k}",r) for k,r in z["diagnostic_best_by_count"].items()]:
  if rec is None:continue
  p=rec["policy"];k=key(p)
  if k not in records:records[k]={"policy":p,"aliases":[]}
  records[k]["aliases"].append(name)
 return list(records.values())
def ranks(x):
 x=np.asarray(x,float);r=np.empty(len(x));r[np.argsort(-x,kind="stable")]=np.arange(len(x))/max(len(x)-1,1);return r
def features(r,ids,pn,gn):
 # All quantities come from V10's earlier-period fit. No results, paid
 # amounts, race winner or actual odds appear in the feature matrix.
 pp=r["prob"][pn][ids];prior=r["p5"][ids];p9=r["q9"][ids]
 ev=r["values"][pn,gn][ids]
 g=r["payout_est"].get(gn,r["payout_est"]["ensemble"])[ids]
 ens=r["payout_est"]["ensemble"][ids]
 direct=np.stack([r["values"][pn,x][ids] for x in ("direct0.95","direct0.99")])
 evs=np.stack([r["values"][pn,x][ids] for x in r["payout_est"]])
 probs=np.stack([r["prob"][x][ids] for x in ("v9","log0.03_blend","log0.15_blend","tree_blend")])
 def log(x):return np.log(np.maximum(x,1e-9))
 # Absolute and relative support, model disagreement and selected-set
 # confidence. Since choices are mutually exclusive, no false independent
 # ticket-event assumption is made.
 x=np.column_stack((log(pp),log(prior),log(p9),log(ev),log(g),log(ens),
  log(ev)-log(pp),log(pp)-log(p9),log(p9)-log(prior),
  log(direct[0]),log(direct[1]),log(evs.mean(axis=0)),log(evs.std(axis=0)+1e-8),
  log(probs.mean(axis=0)),log(probs.std(axis=0)+1e-8),
  ranks(pp),ranks(ev),ranks(g),ranks(p9),ranks(prior),
  log(pp)*float(pp.sum()),log(ev)*float(pp.sum()),
  log(pp)*math.log(len(ids)),log(ev)*math.log(len(ids)),
  log(ev)*float(np.std(log(ev))),log(g)*float(np.std(log(g)))))
 assert np.isfinite(x).all()
 return x
def make_rows(rows,record,expected=None):
 profile,sp,k=record["policy"];pn,gn,mode=sp;out=[]
 for r in rows:
  pool=r["pools"][profile];seq=v.sequence(r,pool,pn,gn,mode)
  n=v.count_for(r,seq,pn,gn,k);ids=seq[:n]
  assert n>=2 and len(set(ids))==n and set(ids)<=set(pool)
  tickets=[list(r["cs"][i]) for i in ids]
  x=features(r,ids,pn,gn);pay=np.asarray(r["pay"][ids],float)/100.
  assert (pay>0).sum()<=1
  out.append({"rid":r["rid"],"date":r["date"],"group":r["group"],"tickets":tickets,"x":x,
    "pay":pay,"n":n,"p":r["prob"][pn][ids],"ev":r["values"][pn,gn][ids],
    "estimated_payout":r["payout_est"].get(gn,r["payout_est"]["ensemble"])[ids]})
 if expected is not None:
  assert len(expected)==len(out)
  for a,b in zip(expected,out):
   assert a["rid"]==b["rid"] and a["tickets"]==b["tickets"] and a["k"]==b["n"],("V10 parity failed",a["rid"])
   assert np.isclose(a["payout"],b["pay"].sum()*100)
 return out
def prepare(b):
 fs,m=v.load(b);f0,f1,f2,h=fs
 # Rebuild V10's chronological predictions, not final-fitted predictions
 # applied retrospectively. Final model loaded unchanged from V10 artifact.
 start=time.monotonic()
 m0,i0=v.fit(f0);v.predictions(f1,m0);del m0
 m1,i1=v.fit(f0+f1);v.predictions(f2,m1);del m1
 z=joblib.load(frozen_path(b)/"models.joblib")
 v.predictions(h,z["model"])
 print("V10 FORECAST RECONSTRUCTION",b,[len(f) for f in fs],"seconds",time.monotonic()-start,flush=True)
 return f1,f2,h,m
def pad(rows,scaler=None):
 raw=np.concatenate([r["x"] for r in rows])
 if scaler is None:scaler=StandardScaler().fit(raw)
 nmax=max(r["n"] for r in rows);d=raw.shape[1];N=len(rows)
 X=np.zeros((N,nmax,d));mask=np.zeros((N,nmax),bool);pay=np.zeros((N,nmax));n=np.asarray([r["n"] for r in rows],int)
 for i,r in enumerate(rows):
  z=np.clip(scaler.transform(r["x"]),-6,6);z-=z.mean(axis=0)
  X[i,:r["n"]]=z;mask[i,:r["n"]]=True;pay[i,:r["n"]]=r["pay"]
 return {"X":X,"mask":mask,"pay":pay,"n":n,"scaler":scaler}
def weights(data,w):
 z=data["X"]@w;z=np.where(data["mask"],z,-np.inf)
 return softmax(z,axis=1)
def fit(rows):
 d=pad(rows);X=d["X"];n=d["n"];pay=d["pay"];wins=pay[pay>0]
 # No invented winning labels if no selected ticket won.
 if not len(wins):return {"scaler":d["scaler"],"models":{},"fit":[]}
 models={};infos=[]
 for cap in CAPS:
  limit=float(np.quantile(wins,cap));y=np.minimum(pay,limit)
  for obj in OBJECTIVES:
   for reg in REGS:
    def fn(w):
     s=weights(d,w);loss=0.;grad=np.zeros_like(w)
     for mult in BUDGETS:
      extra=(mult-1)*n
      gross=np.sum(y*(1+extra[:,None]*s),axis=1)/(mult*n)
      # Normalize profit by equal per-race budget. Gross minus cost has
      # constant cost, so maximizing gross is equivalent to maximizing
      # net on matched budgets. Utility compresses jackpot influence.
      scale=1. if obj=="return" else 1/(1+gross)
      score=gross if obj=="return" else np.log1p(gross)
      ds=y*extra[:,None]/(mult*n[:,None])*np.asarray(scale).reshape(-1,1)
      dz=s*(ds-np.sum(s*ds,axis=1,keepdims=True))
      loss-=float(score.mean())/len(BUDGETS)
      grad-=np.einsum("ij,ijk->k",dz,X)/len(rows)/len(BUDGETS)
     return loss+reg*np.dot(w,w)/2,grad+reg*w
    o=minimize(fn,np.zeros(X.shape[-1]),jac=True,method="L-BFGS-B",options={"maxiter":160,"ftol":1e-10,"gtol":1e-7})
    assert np.isfinite(o.fun) and np.isfinite(o.x).all()
    name=f"{obj}-cap{cap}-reg{reg}"
    models[name]=o.x;infos.append({"name":name,"training_races":len(rows),"winning_races":int(len(wins)),"cap":limit,"iterations":int(o.nit),"converged":bool(o.success),"loss":float(o.fun)})
 return {"scaler":d["scaler"],"models":models,"fit":infos}
def integer_allocate(s,n,mult,shrink):
 # One unit of every original ticket retained. Allocate exact remainder
 # by largest remainder with stable tie order. Same total stake as equal.
 s=np.asarray(s,float);assert len(s)==n and n>=2 and mult>=2
 s=(1-shrink)/n+shrink*s;s=s/s.sum()
 extra=n*(mult-1);raw=extra*s;units=1+np.floor(raw+1e-10).astype(int)
 remain=n*mult-int(units.sum());assert 0<=remain<=n
 if remain:units[np.argsort(-(raw-np.floor(raw+1e-10)),kind="stable")[:remain]]+=1
 assert units.sum()==n*mult and np.all(units>=1)
 return units
def evaluate(rows,ss,mult,shrink,details=False):
 assert len(ss)==len(rows);out=[]
 for r,s in zip(rows,ss):
  n=r["n"];a=integer_allocate(s,n,mult,shrink);stake=100*n*mult
  paid=float(np.dot(a,r["pay"])*100);base=float(r["pay"].sum()*mult*100)
  rebate=.05*stake;profit=paid-stake+rebate;baseprofit=base-stake+rebate
  assert (paid>0)==(base>0)
  row={"rid":r["rid"],"date":r["date"],"stake":stake,"payout":paid,"base_payout":base,"profit":profit,"base_profit":baseprofit,
   "delta":profit-baseprofit,"hit":bool(paid>0),"n":n,"max_share":float(a.max()/a.sum()),
   "different":bool(np.any(a!=mult))}
  if details:row.update(tickets=r["tickets"],stakes_yen=(100*a).tolist(),equal_stakes_yen=[100*mult]*n,model_expected_gross=float(100*np.dot(a,r["ev"])))
  out.append(row)
 return out
def metrics(out,bootstrap=False):
 n=len(out);stake=sum(r["stake"] for r in out);p=sum(r["profit"] for r in out);b=sum(r["base_profit"] for r in out);d=p-b
 deltas=np.array([r["delta"] for r in out]);pay=np.array([r["payout"] for r in out])
 days=defaultdict(lambda:np.zeros(3))
 for r in out:days[r["date"]]+=np.array([r["profit"],r["base_profit"],r["stake"]])
 a=np.stack([days[k] for k in sorted(days)]);daydelta=a[:,0]-a[:,1]
 def dd(x):
  c=np.r_[0,np.cumsum(x)];return float((np.maximum.accumulate(c)-c).max())
 result={"races":n,"hits":sum(r["hit"] for r in out),"hit_rate":sum(r["hit"] for r in out)/n,"mean_count":sum(r["n"] for r in out)/n,
  "stake":stake,"profit":p,"equal_profit":b,"profit_delta":d,"roi":100*(1+p/stake),"equal_roi":100*(1+b/stake),
  "profit_without_largest_payout":p-float(pay.max()),
  "delta_without_largest_gain":d-max(0.,float(deltas.max())),
  "delta_without_best_day":d-max(0.,float(daydelta.max())),
  "max_daily_drawdown":dd(a[:,0]),"equal_max_daily_drawdown":dd(a[:,1]),
  "mean_max_ticket_share":float(np.mean([r["max_share"] for r in out])),
  "changed_races":sum(r["different"] for r in out)}
 if bootstrap:
  rng=np.random.default_rng(SEED);ix=rng.integers(0,len(a),(4000,len(a)));s=a[ix].sum(axis=1)
  result["roi_ci95"]=list(map(float,np.quantile(100*(1+s[:,0]/s[:,2]),[.025,.975])))
  result["paired_roi_delta_ci95"]=list(map(float,np.quantile(100*(s[:,0]-s[:,1])/s[:,2],[.025,.975])))
 return result
def predict(rows,model):
 d=pad(rows,model["scaler"]);return {name:[w[i,:r["n"]] for i,r in enumerate(rows)] for name,coef in model["models"].items() for w in [weights(d,coef)]}
def screen(rows,model):
 preds=predict(rows,model);res={}
 for name,ss in preds.items():
  for shrink in SHRINK:
   for mult in BUDGETS:
    res[(name,shrink,mult)]=metrics(evaluate(rows,ss,mult,shrink))
 return res
def freeze(a,b):
 # Freeze one allocation mechanism per stake scenario using two time
 # periods; robustness against a single unusually favorable day.
 # Equal purchase remains the benchmark/fallback, not a "success".
 result={}
 for mult in BUDGETS:
  rr=[{"name":k[0],"shrink":k[1],"mult":k[2],"val1":x,"val2":b[k]} for k,x in a.items() if k in b and k[2]==mult]
  def score(r):return (min(r["val1"]["delta_without_best_day"],r["val2"]["delta_without_best_day"]),
    min(r["val1"]["profit_delta"],r["val2"]["profit_delta"]),r["val1"]["profit_delta"]+r["val2"]["profit_delta"])
  good=[r for r in rr if all(r[k]["profit_delta"]>0 and r[k]["delta_without_best_day"]>=0 for k in ("val1","val2"))]
  result[str(mult)]={"selected":max(good,key=score) if good else None,"best_diagnostic":max(rr,key=score) if rr else None,"eligible":len(good),"tested":len(rr),"grid":rr}
 return result
def study(b):
 f1,f2,h,manifest=prepare(b);records=policies(b);root=frozen_path(b);folder=OUT/b
 days=sorted({r["date"] for r in f1});cut=days[max(1,int(.60*len(days)))]
 results=[]
 for i,record in enumerate(records):
  name=f"policy{i:02d}";aliases=record["aliases"]
  parity_file=root/("selected_tickets.json" if "selected" in aliases else "highest_hit_tickets.json" if "highest_hit" in aliases else f"diagnostic_{aliases[0]}_tickets.json")
  expected=json.loads(parity_file.read_text())
  a=make_rows(f1,record);brows=make_rows(f2,record);test=make_rows(h,record,expected)
  tr=[r for r in a if r["date"]<cut];va=[r for r in a if r["date"]>=cut]
  assert max(r["date"] for r in tr)<min(r["date"] for r in va)
  m0=fit(tr);m1=fit(a)
  fr=freeze(screen(va,m0),screen(brows,m1));m2=fit(a+brows);pred=predict(test,m2)
  final={}
  for mult in BUDGETS:
   f=fr[str(mult)];equal=[np.full(r["n"],1/r["n"]) for r in test]
   sel=f["selected"];best=f["best_diagnostic"]
   ss=pred[sel["name"]] if sel else equal
   out=evaluate(test,ss,mult,sel["shrink"] if sel else 0.,True)
   assert len(out)==len(expected)
   final[str(mult)]={"metrics":metrics(out,True),"selected":sel,"diagnostic":None}
   if best:
    bd=evaluate(test,pred[best["name"]],mult,best["shrink"],True)
    final[str(mult)]["diagnostic"]={"policy":best,"metrics":metrics(bd,True)}
   dump(folder/name/f"allocations_budget{mult}.json",out)
  report={"record":record,"parity_races":len(test),"fold_sizes":[len(tr),len(va),len(a),len(brows),len(test)],"frozen":fr,"final":final,"fits":[m0["fit"],m1["fit"],m2["fit"]]}
  dump(folder/name/"report.json",report);joblib.dump({"model":m2,"frozen":{k:{x:y for x,y in z.items() if x!="grid"} for k,z in fr.items()},"record":record},folder/name/"model.joblib",compress=3)
  brief={"name":name,"aliases":aliases,"ticket_policy":record["policy"],"parity_races":len(test),"final":final}
  results.append(brief);print("POLICY",b,json.dumps(brief,ensure_ascii=False),flush=True)
 dump(folder/"summary.json",{"bet":b,"manifest":manifest,"policies":results,
   "limits":["V10 ticket selection frozen and checked against saved holdout tickets.",
    "Allocation training uses chronological V10 forecasts. V10 policies were selected on overlapping development folds; prior holdout already inspected, not an untouched test.",
    "No live odds, no market impact, historical payouts assumed proportional to stake. 5% rebate assumption retained; not verified actual rebate eligibility.",
    "Budget multipliers 2/3/5 are research comparisons, not prescribed amounts. No total bankroll target, no change of ticket count, no skipped races.",
    "Risk control and capped training rewards are research settings. Final evaluation uses all actual payouts unmodified.",
    "Per-race budgets held identical between equal and allocated stakes. No claim of robust profit merely from improved relative return."]})
 print("COMPLETE",b,"policies",len(results),"parity",sum(x["parity_races"] for x in results),flush=True)
def combine():
 result={}
 for b in BETS:
  p=Path("all_allocation")/f"allocation-{b}"/b/"summary.json"
  r=json.loads(p.read_text());assert r["bet"]==b
  result[b]=r
  for row in r["policies"]:
   print("SUMMARY",b,row["name"],json.dumps({"aliases":row["aliases"],"ticket_policy":row["ticket_policy"],"final":{k:{"metrics":v["metrics"],"selected":v["selected"] is not None,"diagnostic":v["diagnostic"]["metrics"] if v["diagnostic"] else None} for k,v in row["final"].items()}},ensure_ascii=False),flush=True)
 assert len({x["manifest"]["prepared_sha256"] for x in result.values()})==1
 dump(OUT/"summary.json",result);print("ALL V11 COMPLETE",flush=True)
def selftest():
 for n in range(2,21):
  for mult in BUDGETS:
   u=integer_allocate(np.full(n,1/n),n,mult,0.);assert np.all(u==mult)
   u=integer_allocate(np.arange(1,n+1)/sum(range(1,n+1)),n,mult,1.);assert u.sum()==n*mult and min(u)>=1
 rows=[{"rid":"x","date":"2026-01-01","n":3,"pay":np.array([0.,10.,0.]),"tickets":[[1,2],[2,1],[3,1]],"ev":np.ones(3)}]
 r=evaluate(rows,[np.array([0.,1.,0.])],3,1.,True)[0]
 assert r["stake"]==900 and r["payout"]==7000 and r["base_payout"]==3000 and r["delta"]==4000
 print("V11 ALLOCATION SELFTEST PASSED",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--bet",choices=BETS);p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.combine:combine()
 elif a.bet:study(a.bet)
 else:p.error("specify bet or combine")
