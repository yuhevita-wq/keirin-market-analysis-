"""V13 restart: outcome generation ONLY, no ticket selection.
Independent listwise and hierarchical joint outcome likelihood models.
No previous predicted probability as feature. No payout, no odds, no
purchase count, no candidate quotas, no stake or profit optimization.
All feasible ordered podiums retained with learned scenario probabilities.
"""
import argparse, math, json, time, warnings, importlib.util
from pathlib import Path
from collections import defaultdict
import numpy as np
import joblib
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("missing_v12",ROOT/"finals_missing_v12/train.py")
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
v=old.v5.v
OUT=Path("restart_output")
MODES=("full","no_expected","partial","no_pairs")
FAMILIES=("global","winner","pattern","winner_pattern")
REGS=(.05,.25)
BET_TYPES=("2shatan","3rentan")
SEED=1213
def dump(p,x):old.dump(p,x)
def soft(z):return np.exp(z-logsumexp(z))
def load(mode):
 fs,manifest=old.v9.j.load() if mode=="full" else old.rebuild(mode)
 out=[]
 for fi,rows in enumerate(fs):
  rr=[]
  for a in rows:
   # Reconstruct entry/line/meeting-history features from actual race records.
   # Existing forecasts are strictly comparison references, never features.
   x=v.make_features(a["r"])
   assert x["c"]==a["c"] and x["y"]==a["y"] and np.array_equal(x["pat"],a["pat"])
   if mode=="no_pairs":blocks=[]
   elif mode in ("no_expected","partial"):blocks=["duel","line","role","triple"]
   else:blocks=["duel","line","role","residual","triple"]
   X=np.column_stack([x["X"]]+[a["X"][k] for k in blocks]).astype(np.float32)
   X[~np.isfinite(X)]=np.nan
   rr.append({"rid":a["r"]["rid"],"date":a["r"]["date"],"group":a["r"]["group"],"c":x["c"],"pat":x["pat"],
    "y":x["y"],"X":X,"p0":a["p"],"p5":a["q"]})
  out.append(rr);print("DATA",mode,fi,len(rr),rr[0]["X"].shape[1],flush=True)
 assert all(max(r["date"] for r in a)<min(r["date"] for r in b) for a,b in zip(out,out[1:]))
 return out,manifest
def groups(r,family):
 if family=="global":return [("all",np.arange(len(r["c"])))]
 d=defaultdict(list)
 for i,(c,p) in enumerate(zip(r["c"],r["pat"])):
  k=str(c[0]) if family=="winner" else str(int(p)) if family=="pattern" else f"{c[0]}:{int(p)}"
  d[k].append(i)
 return [(k,np.asarray(d[k],int)) for k in sorted(d)]
def group_features(r,g):
 # Aggregate all feasible podium features in each scenario, independent
 # of results. Missing values preserved. No candidate-score input.
 with warnings.catch_warnings():
  warnings.simplefilter("ignore",RuntimeWarning)
  return np.stack([np.r_[math.log1p(len(ix)),np.nanmean(r["X"][ix],axis=0),np.nanmax(r["X"][ix],axis=0)] for _,ix in g]).astype(np.float32)
def fit_listwise(xlist,ys):
 lens=np.asarray([len(x) for x in xlist]);assert len(lens)>0 and np.all(lens>0)
 st=np.r_[0,np.cumsum(lens)[:-1]];yy=st+np.asarray(ys)
 raw=np.concatenate(xlist)
 im=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
 X=im.fit_transform(raw);del raw
 sc=StandardScaler();X=np.ascontiguousarray(sc.fit_transform(X),dtype=np.float32)
 # Remove per-choice-set constants, which cannot identify relative outcome.
 # No sampling of negatives: every feasible outcome in each choice set.
 models={};infos={}
 for reg in REGS:
  def fn(w):
   z=X@w.astype(np.float32);mx=np.maximum.reduceat(z,st);e=np.exp(z-np.repeat(mx,lens));den=np.add.reduceat(e,st)
   p=e/np.repeat(den,lens);p[yy]-=1
   loss=np.mean(mx+np.log(den)-z[yy])+.5*reg*np.dot(w,w)
   return float(loss),(X.T@p).astype(float)/len(st)+reg*w
  opt=minimize(fn,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":180,"ftol":1e-8,"gtol":1e-6})
  assert np.isfinite(opt.fun) and np.isfinite(opt.x).all()
  models[str(reg)]=opt.x
  infos[str(reg)]={"iterations":int(opt.nit),"converged":bool(opt.success),"loss":float(opt.fun),"message":str(opt.message)}
 info={"choice_sets":len(lens),"candidate_rows":int(lens.sum()),"features":X.shape[1],"fits":infos}
 print("FIT",info,flush=True)
 return {"im":im,"sc":sc,"coef":models},info
def logits(model,X,reg):
 return model["sc"].transform(model["im"].transform(X)).astype(np.float32)@model["coef"][str(reg)].astype(np.float32)
def fit(rows,family):
 start=time.monotonic()
 if family=="global":
  m,info=fit_listwise([r["X"] for r in rows],[r["y"] for r in rows])
  return {"family":family,"conditional":m,"group":None},{"conditional":info,"seconds":time.monotonic()-start}
 gx=[];gy=[];cx=[];cy=[]
 for r in rows:
  g=groups(r,family);j=next(j for j,(_,ix) in enumerate(g) if r["y"] in ix)
  ix=g[j][1];gx.append(group_features(r,g));gy.append(j)
  cx.append(r["X"][ix]);cy.append(int(np.flatnonzero(ix==r["y"])[0]))
 # Factorized likelihood: probability of scenario and probability of
 # exact result given scenario. Each is trained on its own true label.
 gm,gi=fit_listwise(gx,gy);del gx
 cm,ci=fit_listwise(cx,cy)
 return {"family":family,"conditional":cm,"group":gm},{"group":gi,"conditional":ci,"seconds":time.monotonic()-start}
def predict(rows,model,reg):
 out=[]
 for r in rows:
  fam=model["family"];g=groups(r,fam)
  if fam=="global":p=soft(logits(model["conditional"],r["X"],reg))
  else:
   pg=soft(logits(model["group"],group_features(r,g),reg))
   z=logits(model["conditional"],r["X"],reg);p=np.zeros(len(z))
   for m,(_,ix) in zip(pg,g):p[ix]=m*soft(z[ix])
  p=np.asarray(p,float);p/=p.sum()
  assert np.isfinite(p).all() and np.all(p>=0) and np.isclose(p.sum(),1)
  out.append(p)
 return out
def ticket_marginals(r,p,b):
 n=2 if b=="2shatan" else 3
 cs=sorted({c[:n] for c in r["c"]});idx={c:i for i,c in enumerate(cs)}
 mass=np.bincount([idx[c[:n]] for c in r["c"]],weights=p,minlength=len(cs))
 return cs,mass,idx[r["c"][r["y"]][:n]]
def metrics(rows,ps):
 loss=[];ranks=[];branchloss={f:[] for f in FAMILIES[1:]};bet={b:[] for b in BET_TYPES}
 for r,p in zip(rows,ps):
  y=r["y"];loss.append(-math.log(max(p[y],1e-15)));ranks.append(1+int(np.where(np.argsort(-p,kind="stable")==y)[0][0]))
  for f in branchloss:
   g=groups(r,f);ix=next(ix for _,ix in g if y in ix);branchloss[f].append(-math.log(max(p[ix].sum(),1e-15)))
  for b in BET_TYPES:
   cs,m,k=ticket_marginals(r,p,b);o=np.argsort(-m,kind="stable");rk=int(np.flatnonzero(o==k)[0])+1
   bet[b].append((rk,len(cs),-math.log(max(m[k],1e-15))))
 res={"races":len(rows),"podium_nll":float(np.mean(loss)),"mean_podium_rank":float(np.mean(ranks)),
 "branch_nll":{k:float(np.mean(x)) for k,x in branchloss.items()},"tickets":{}}
 # Rank/coverage diagnostics only. These are not generated ticket lists,
 # purchase counts, nor model-selection thresholds.
 for b,vals in bet.items():
  a=np.asarray(vals,float)
  res["tickets"][b]={"mean_true_rank":float(a[:,0].mean()),"median_true_rank":float(np.median(a[:,0])),
   "mean_relative_rank":float(np.mean(a[:,0]/a[:,1])),"nll":float(a[:,2].mean()),
   "capture_curve":{str(k):float(np.mean(a[:,0]<=k)) for k in (1,3,5,10,20,40,60,100,150,210)}}
 return res
def serialize(rows,ps):
 out=[]
 for r,p in zip(rows,ps):
  # Every scenario has its complete ordered list and absolute mass.
  # Every podium occurs exactly once in winner_pattern; no quota, cutoff,
  # no separate winner/line branches inserted just to increase diversity.
  scenarios=[]
  for k,ix in groups(r,"winner_pattern"):
   mass=float(p[ix].sum());o=ix[np.argsort(-p[ix],kind="stable")]
   scenarios.append({"scenario":k,"mass":mass,"outcomes":[{"podium":list(r["c"][i]),"joint_probability":float(p[i]),"conditional_probability":float(p[i]/max(mass,1e-30))} for i in o]})
  scenarios.sort(key=lambda a:-a["mass"])
  assert sum(len(s["outcomes"]) for s in scenarios)==len(r["c"])
  assert abs(sum(s["mass"] for s in scenarios)-1)<1e-7
  bets={}
  for b in BET_TYPES:
   cs,m,_=ticket_marginals(r,p,b)
   bets[b]=[{"ticket":list(cs[i]),"probability":float(m[i])} for i in np.argsort(-m,kind="stable")]
  out.append({"rid":r["rid"],"date":r["date"],"group":r["group"],"scenarios":scenarios,"all_ticket_probabilities":bets})
 return out
def study(mode,family):
 fs,manifest=load(mode);f0,f1,f2,h=fs
 m0,i0=fit(f0,family);p1={str(reg):predict(f1,m0,reg) for reg in REGS};del m0
 m1,i1=fit(f0+f1,family);p2={str(reg):predict(f2,m1,reg) for reg in REGS};del m1
 scores={k:{"validation1":metrics(f1,p1[k]),"validation2":metrics(f2,p2[k])} for k in p1}
 # Choose regularization by proper outcome likelihood on development
 # folds only. No money, ticket count, or result-based scenario quota.
 selected=min(scores,key=lambda k:np.mean([scores[k]["validation1"]["podium_nll"],scores[k]["validation2"]["podium_nll"]]))
 m2,i2=fit(f0+f1+f2,family);ph=predict(h,m2,selected)
 result={"mode":mode,"family":family,"manifest":manifest,"selected_reg":selected,"validation_grid":scores,"fits":[i0,i1,i2],
  "holdout":metrics(h,ph),"baseline_v2":metrics(h,[r["p0"] for r in h]),"baseline_v5":metrics(h,[r["p5"] for r in h]),
  "limits":["Historical holdout reused; architecture selection across families must use validation only.",
    "No payout/odds, no purchase decision, no fixed count, no pruning. All outcomes retained; capture curves evaluate ranking only.",
    "Missing modes simulate specific historical missingness; actual live adapter and data availability not validated.",
    "No_pairs still requires valid entries and declared line; meeting history retained. All 1693 usable archived finals, not every real-world final."]}
 folder=OUT/mode/family;dump(folder/"report.json",result)
 joblib.dump({"model":m2,"reg":selected,"mode":mode,"family":family,"manifest":manifest},folder/"model.joblib",compress=3)
 for name,rr,pp in (("validation1",f1,p1[selected]),("validation2",f2,p2[selected]),("holdout",h,ph)):
  dump(folder/f"generated_{name}.json",serialize(rr,pp))
 print("RESULT",mode,family,json.dumps({"selected_reg":selected,"development":scores[selected],"holdout":result["holdout"],"baseline_v2":result["baseline_v2"]}),flush=True)
def combine():
 result={}
 for mode in MODES:
  rr=[]
  for fam in FAMILIES:
   r=json.loads((Path("all_restart")/f"restart-{mode}-{fam}"/mode/fam/"report.json").read_text())
   assert r["mode"]==mode and r["family"]==fam and r["holdout"]["races"]==r["manifest"]["sizes"][-1]
   rr.append(r)
  def score(r):
   x=r["validation_grid"][r["selected_reg"]]
   return np.mean([x["validation1"]["podium_nll"],x["validation2"]["podium_nll"]])
  winner=min(rr,key=score);result[mode]={"selected_family":winner["family"],"reports":rr}
  print("SUMMARY",mode,"selected",winner["family"],json.dumps({"holdout":winner["holdout"],"baseline_v2":winner["baseline_v2"],"baseline_v5":winner["baseline_v5"]}),flush=True)
 dump(OUT/"summary.json",result);print("ALL V13 GENERATION COMPLETE",flush=True)
def selftest():
 r={"c":[(1,2,3),(1,3,2),(2,1,3)],"pat":np.array([0,1,1]),"y":1,"rid":"test","date":"2026-01-01","group":"x"}
 p=np.array([.2,.3,.5]);x=serialize([r],[p])[0]
 assert sum(len(s["outcomes"]) for s in x["scenarios"])==3
 assert np.isclose(sum(t["probability"] for t in x["all_ticket_probabilities"]["2shatan"]),1)
 assert metrics([r],[p])["mean_podium_rank"]==2
 print("V13 GENERATION SELFTEST PASSED",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--mode",choices=MODES);p.add_argument("--family",choices=FAMILIES);p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.combine:combine()
 elif a.mode and a.family:study(a.mode,a.family)
 else:p.error("specify mode and family")
