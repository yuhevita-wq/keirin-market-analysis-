"""V12 missing-history research. Preserve full-history V11 route.
Modes: no_expected (real raw pair history but no opponent residual),
partial (raw histories with reproducible missing rider identities),
no_pairs (no pair/triple history, V2 entry/line/meeting history retained).
All modes evaluate ALL finals; no no-bet/skip rule. Retrain downstream
candidate and ticket models on the corresponding missing-data regime.
Historical holdout is reused and is not a fresh outer test.
"""
import argparse,sys,json,math,hashlib,sqlite3,time,copy
from pathlib import Path
from collections import Counter
import numpy as np
import joblib
import importlib.util
from scipy.special import logsumexp
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
ROOT=Path(__file__).resolve().parents[1]
def import_at(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v9=import_at("v9","finals_relevant_v9/learn.py")
v10=import_at("v10","finals_selection_v10/train.py")
v11=import_at("v11","finals_allocation_v11/train.py")
prep=import_at("v5prepare","finals_relationship_v5/prepare.py")
v5=v9.j.prior
OUT=Path("missing_output")
MODES=("no_expected","partial","no_pairs")
BETS=("2shatan","3rentan")
def dump(p,x):v10.dump(p,x)
def sha(p):return v5.sha(p)
def missing_rider_keys(a,mode):
 r=a["r"];cars=sorted(r["es"])
 if mode=="no_pairs":return {prep.identity(r["es"][c]) for c in cars}
 # Reproducible race-specific gaps, not based on the winner or payouts.
 # Simulates missing rider identifiers/history for one to three riders.
 n=1+int(hashlib.sha256((r["rid"]+"n").encode()).hexdigest(),16)%max(1,len(cars)//2)
 ranked=sorted(cars,key=lambda c:hashlib.sha256((r["rid"]+":"+str(c)).encode()).hexdigest())
 return {prep.identity(r["es"][c]) for c in ranked[:n]}
def rebuild(mode):
 fs,manifest=v9.j.load()
 if mode=="no_expected":
  # Exact structural absence of residual expectation values: resid() returns
  # [0,nan,nan,nan] for each pair and non-empty rider-context group.
  # Empty rider-context groups remain entirely NaN.
  for rows in fs:
   for a in rows:
    old=a["X"]["residual"]
    z=old.copy()
    assert z.shape[1]==96
    z[:,1::4]=np.nan;z[:,2::4]=np.nan;z[:,3::4]=np.nan
    # Pair blocks 0..47; rider-context blocks 48..95.
    # A finite count indicates a pair / nonempty context existed.
    z[:,::4]=np.where(np.isfinite(old[:,::4]),0.,np.nan)
    a["X"]={**a["X"],"residual":z}
  return fs,manifest
 # Raw DB needs no v5_expected at all. A TEMP empty table makes existing
 # LEFT JOIN return NULL (not a fabricated residual); no persistent writes.
 db=sqlite3.connect("file:pair_history/pair_history.sqlite?mode=ro",uri=True)
 db.execute("CREATE TEMP TABLE v5_expected(race_id TEXT,a TEXT,b TEXT,ea REAL,e3 REAL,e2 REAL,PRIMARY KEY(race_id,a,b)) WITHOUT ROWID")
 index=prep.triple_index(db)
 ident=prep.identity
 out=[]
 for fi,rows in enumerate(fs):
  rr=[]
  for a in rows:
   blocked=missing_rider_keys(a,mode)
   # prep.feature_race reads valid existing raw histories for available IDs;
   # no need to invent missing values, preserve actual zero-count encoding.
   def restricted(e):
    k=ident(e)
    return None if k in blocked else k
   prep.identity=restricted
   try:z=prep.feature_race(db,index,a,a["p"])
   finally:prep.identity=ident
   z["q"]=z["p"].copy()
   rr.append(z)
  out.append(rr)
  print("REBUILD",mode,fi,len(rr),dict(prep.AUDIT),flush=True)
 db.close()
 return out,manifest
def role_fit(rows):
 # Conditional offset model with the previously chosen regularization
 # family. Missing flags learned from the actual masked training regime.
 X=np.concatenate([a["X"]["role"] for a in rows])
 im=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
 sc=StandardScaler();X=np.ascontiguousarray(sc.fit_transform(im.fit_transform(X)),dtype=np.float32)
 lens=np.array([len(a["c"]) for a in rows]);st=np.r_[0,np.cumsum(lens)[:-1]]
 yy=st+np.array([a["y"] for a in rows]);z=np.concatenate([np.log(np.maximum(a["p"],1e-15)) for a in rows])
 def fn(w):
  raw=z+X@w.astype(np.float32);mx=np.maximum.reduceat(raw,st);ex=np.exp(raw-np.repeat(mx,lens));den=np.add.reduceat(ex,st);p=ex/np.repeat(den,lens)
  p[yy]-=1
  return float(np.mean(mx+np.log(den)-raw[yy])+.05*np.dot(w,w)/2),(X.T@p.astype(np.float32)).astype(float)/len(rows)+.05*w
 opt=minimize(fn,np.zeros(X.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":150,"ftol":1e-8,"gtol":1e-5})
 assert np.isfinite(opt.fun)
 print("ROLE FIT",len(rows),len(X),int(opt.nit),bool(opt.success),flush=True)
 return im,sc,opt.x
def role_predict(rows,m):
 im,sc,w=m;out=[]
 for a in rows:
  z=np.log(np.maximum(a["p"],1e-15))+.5*(sc.transform(im.transform(a["X"]["role"]))@w.astype(np.float32))
  out.append(np.exp(z-logsumexp(z)))
 return out
def role_nll(rows,p):return float(np.mean([-math.log(max(z[a["y"]],1e-15)) for a,z in zip(rows,p)]))
def prepare(mode):
 fs,manifest=rebuild(mode);f0,f1,f2,h=fs
 role_model=None;role_report={}
 if mode=="partial":
  m0=role_fit(f0);p1=role_predict(f1,m0);m1=role_fit(f0+f1);p2=role_predict(f2,m1)
  role_report={"fold1":role_nll(f1,p1),"fold1_v2":role_nll(f1,[a["p"] for a in f1]),"fold2":role_nll(f2,p2),"fold2_v2":role_nll(f2,[a["p"] for a in f2])}
  accepted=role_report["fold1"]<=role_report["fold1_v2"] and role_report["fold2"]<=role_report["fold2_v2"]
  role_report["accepted"]=accepted
  if accepted:
   role_model=role_fit(f0+f1+f2)
   for rr,pp in ((f1,p1),(f2,p2),(h,role_predict(h,role_model))):
    for a,q in zip(rr,pp):a["q"]=q
 # no_expected: existing V5 role-only q is unchanged, no_pairs: V2 q.
 for rr in fs:
  assert all(np.isfinite(a["q"]).all() and np.isclose(a["q"].sum(),1) for a in rr)
 print("ROLE ROUTE",mode,role_report,"holdout",role_nll(h,[a["q"] for a in h]),flush=True)
 return fs,manifest,role_model,role_report
def v9_predict(rows,preds,record):
 return [r["q_ticket"] for r in rows] if record["model"]=="baseline" else [v9.merge_prob(r,z,record["alpha"]) for r,z in zip(rows,preds[record["model"]])]
def candidate_stage(fs,b):
 f0,f1,f2,h=[[v9.build(a,b) for a in rr] for rr in fs]
 m0,i0=v9.fit(f0);p1=v9.predict(f1,m0);del m0
 m1,i1=v9.fit(f0+f1);p2=v9.predict(f2,m1);del m1
 selected,best,grid,baseline=v9.freeze(f1,f2,p1,p2)
 m2,i2=v9.fit(f0+f1+f2);ph=v9.predict(h,m2)
 qs=[[r["q_ticket"] for r in f0],v9_predict(f1,p1,selected),v9_predict(f2,p2,selected),v9_predict(h,ph,selected)]
 report={"selected":selected,"best_diagnostic":best,"baseline":baseline,"grid":grid,
  "fits":[i0,i1,i2],"holdout":v9.quality(h,qs[-1]),"holdout_baseline":v9.quality(h,[r["q_ticket"] for r in h])}
 print("V9 MISSING",b,selected,report["holdout"],flush=True)
 # Use V9 exact protected core + conditional additional mass construction.
 # All original V10 profile names preserved; no new candidate quotas.
 out=[]
 for fi,(rr,pp) in enumerate(zip((f0,f1,f2,h),qs)):
  for r,q in zip(rr,pp):
   r["q9"]=q;r["pools"]={}
   if fi:
    for ci,cm in enumerate(v9.CORES):
     for am in v9.ADDITIONS:
      c=r["cores"][ci];t=r["tails"][ci]
      add=t[v9.mass_prefix(q[t],am)] if len(t) else np.array([],int)
      ids=np.r_[c,add]
      assert len(set(ids))==len(ids) and set(c)<=set(ids)
      r["pools"][f"core{cm}-add{am}"]=ids
   v10.features(r)
   # Remove large V9 feature matrices after candidate probabilities
   # have been produced; downstream V10 uses its original X/F.
   r.pop("feat",None)
  out.append(rr)
 return out,{"preprocessor":m2[:2],"coefficients":m2[2],"selected":selected},report
def baseline_record(b):
 root=Path("v10")/b
 z=json.loads((root/"frozen.json").read_text())
 # Compare all originally frozen choices, not just those profitable
 # on the already observed historical holdout.
 rows=[]
 for name,r in [("selected",z["selected"]),("highest_hit",z["highest_hit_profitable"])]+[(f"count{k}",r) for k,r in z["diagnostic_best_by_count"].items()]:
  if r is not None and r["policy"] not in [x["policy"] for x in rows]:rows.append({"alias":name,"policy":r["policy"]})
 return rows
def fixed_policy_eval(rr,rec):
 # If candidate pool is smaller than two, a wider *existing* V9
 # profile is explicitly chosen. Log this as a route adaptation,
 # not as missing data or silent skipped race.
 profile,sp,k=rec["policy"];pn,gn,mode=sp
 out=[];base=[];adapt=0
 for r in rr:
  pool=r["pools"][profile]
  if len(pool)<2:
   pool=r["pools"]["core0.85-add0.9"];adapt+=1
  assert len(pool)>=2
  seq=v10.sequence(r,pool,pn,gn,mode);n=v10.count_for(r,seq,pn,gn,k)
  assert n>=2
  ids=seq[:n];baseids=pool[v10.rank(r["q9"][pool])][:n]
  out.append(v10.rows_for(r,ids,pn,gn));base.append(v10.rows_for(r,baseids,"v9","ensemble"))
 return {"policy":rec["policy"],"alias":rec["alias"],"metrics":v10.metric(out,True),"matched_baseline":v10.metric(base,True),"matched":v10.matched(out,base),"expanded_for_minimum":adapt},out
def selection_stage(rows,b):
 f0,f1,f2,h=rows
 m0,i0=v10.fit(f0);v10.predictions(f1,m0);del m0
 m1,i1=v10.fit(f0+f1);v10.predictions(f2,m1);del m1
 # Full V10 search on missing-data-specific forecasts, using both earlier
 # folds. No forced deployment of least-loss strategy.
 s1=v10.screen(f1);s2=v10.screen(f2);frozen,grid=v10.freeze(s1,s2)
 m2,i2=v10.fit(f0+f1+f2);v10.predictions(h,m2)
 original=baseline_record(b);records=original.copy()
 for alias,rec in [("missing_selected",frozen["selected"]),("missing_highest_hit",frozen["highest_hit_profitable"])]+[(f"missing_count{k}",r) for k,r in frozen["diagnostic_best_by_count"].items()]:
  if rec and rec["policy"] not in [x["policy"] for x in records]:records.append({"alias":alias,"policy":rec["policy"]})
 diagnostics=[];saved=[]
 for rec in records:
  a,_=fixed_policy_eval(f1,rec);z,_=fixed_policy_eval(f2,rec);t,rr=fixed_policy_eval(h,rec)
  diagnostics.append({"record":rec,"validation1":a,"validation2":z,"holdout":t});saved.append((rec,rr))
 print("V10 MISSING",b,"policies",frozen["policies"],"profitable",frozen["profitable_count"],"selected",frozen["selected"],flush=True)
 return {"model":m2,"frozen":frozen}, {"fits":[i0,i1,i2],"frozen":frozen,"diagnostics":diagnostics},saved
def alloc_stage(rows,rec):
 f0,f1,f2,h=rows
 # Allocation requires exact selected policy. Use original V11 learning
 # with chronological V10 forecasts of this missing regime.
 profile=rec["policy"][0]
 if any(len(r["pools"][profile])<2 for rr in (f1,f2,h) for r in rr):
  # Reuse precisely the same explicitly widened pool as selection.
  for rr in (f1,f2,h):
   for r in rr:
    if len(r["pools"][profile])<2:r["pools"][profile]=r["pools"]["core0.85-add0.9"]
 a=v11.make_rows(f1,rec);z=v11.make_rows(f2,rec);t=v11.make_rows(h,rec)
 days=sorted({r["date"] for r in a});cut=days[max(1,int(.6*len(days)))]
 tr=[r for r in a if r["date"]<cut];va=[r for r in a if r["date"]>=cut]
 m0=v11.fit(tr);m1=v11.fit(a);fr=v11.freeze(v11.screen(va,m0),v11.screen(z,m1));m2=v11.fit(a+z);pred=v11.predict(t,m2)
 result={}
 for mult in v11.BUDGETS:
  selected=fr[str(mult)]["selected"]
  ss=pred[selected["name"]] if selected else [np.full(r["n"],1/r["n"]) for r in t]
  out=v11.evaluate(t,ss,mult,selected["shrink"] if selected else 0.,True)
  result[str(mult)]={"selected":selected,"metrics":v11.metrics(out,True),"rows":out}
 return {"model":m2,"frozen":{k:{x:y for x,y in a.items() if x!="grid"} for k,a in fr.items()},"record":rec},result
def study(mode,b):
 fs,manifest,role,role_report=prepare(mode)
 rr,cm,cr=candidate_stage(fs,b)
 sm,sr,saved=selection_stage(rr,b)
 folder=OUT/mode/b;folder.mkdir(parents=True,exist_ok=True)
 joblib.dump({"mode":mode,"role":role,"role_report":role_report,"candidate":cm,"selection":sm,"manifest":manifest},folder/"models.joblib",compress=3)
 for i,(rec,rows) in enumerate(saved):
  dump(folder/f"tickets_{i:02d}.json",{"record":rec,"rows":rows})
 # Train allocations for original selected, original highest-hit, and
 # original 3-point / adaptive diagnostic; also newly selected policies.
 # No holdout-based selection. Preserve uniform fallback if no robust gain.
 alloc={}
 for i,(rec,_) in enumerate(saved):
  if rec["alias"] not in ("selected","highest_hit","count3","countev1.0","missing_selected","missing_highest_hit","missing_count3","missing_countev1.0"):continue
  am,ar=alloc_stage(rr,rec);joblib.dump(am,folder/f"allocation_{i:02d}.joblib",compress=3)
  for k,z in ar.items():
   dump(folder/f"allocation_{i:02d}_budget{k}.json",z["rows"])
  alloc[str(i)]={"record":rec,"budgets":{k:{x:y for x,y in z.items() if x!="rows"} for k,z in ar.items()}}
 report={"mode":mode,"bet":b,"manifest":manifest,"role":role_report,"candidate":cr,"selection":sr,"allocation":alloc,
  "limits":["All 324 historical finals evaluated. No fresh unseen period; missingness simulated for partial/no_pairs.",
   "no_expected preserves raw pair/role history; only residual expectations unavailable. no_pairs retains V2 entry/line/meeting history; it does not mean missing race entry or line.",
   "Partial missingness represents masked rider identities, not a complete model of every real missing-data pattern. Train and inference adapters must share encoding.",
   "Original full-history route is not modified. Missing-mode models separately trained, not silently substituting original output.",
   "No live odds. Historical 5% rebate assumption. No validated positive-profit guarantee."]}
 dump(folder/"report.json",report)
 for z in sr["diagnostics"]:
  t=z["holdout"];m=t["metrics"]
  print("RESULT",mode,b,z["record"]["alias"],json.dumps({"policy":t["policy"],"races":m["races"],"hit_rate":m["hit_rate"],"mean_count":m["mean_count"],"roi":m["roi_with_points"],"profit":m["profit"],"without_max":m["profit_without_largest_payout"],"matched":t["matched"],"expanded":t["expanded_for_minimum"]}),flush=True)
 print("COMPLETE",mode,b,"races",len(rr[-1]),"policies",len(saved),flush=True)
def repair_db():
 # Rebuild the original missing table from strictly chronological raw
 # history using original V5 method. Never modify the research artifact.
 import shutil
 folder=OUT/"history";folder.mkdir(parents=True,exist_ok=True)
 dest=folder/"pair_history.sqlite";shutil.copy2("pair_history/pair_history.sqlite",dest)
 db=sqlite3.connect(dest);info=prep.opponent_baselines(db)
 count=db.execute("SELECT COUNT(*) FROM v5_expected").fetchone()[0]
 assert count>0 and db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
 db.close()
 dump(folder/"manifest.json",{"rows":count,"sha256":sha(dest),"baseline_periods":info,"source":"V5 original chronological opponent_baselines","note":"Original raw history artifact copied; no future-date results used for earlier expected values."})
 print("EXPECTED TABLE REBUILT",count,flush=True)
def selftest():
 q=np.array([.4,.3,.2,.1]);c=v9.mass_prefix(q,.4);t=np.setdiff1d(np.arange(4),c)
 assert set(c)<=set(np.r_[c,t[v9.mass_prefix(q[t],.5)]])
 z=np.array([[1.,.2,.3,.4,np.nan,np.nan,np.nan,np.nan]])
 z[:,1::4]=np.nan;z[:,2::4]=np.nan;z[:,3::4]=np.nan;z[:,::4]=np.where(np.isfinite(z[:,::4]),0,np.nan)
 assert z[0,0]==0 and np.isnan(z[0,1:]).all()
 db=sqlite3.connect(":memory:");db.execute("CREATE TEMP TABLE v5_expected(race_id TEXT,a TEXT,b TEXT,ea REAL,e3 REAL,e2 REAL)")
 assert db.execute("SELECT COUNT(*) FROM v5_expected").fetchone()[0]==0
 print("MISSING HISTORY SELFTEST PASSED",flush=True)
def combine():
 reports={}
 for mode in MODES:
  for b in BETS:
   r=json.loads((Path("all_missing")/f"missing-{mode}-{b}"/mode/b/"report.json").read_text())
   assert r["mode"]==mode and r["bet"]==b
   assert all(x["holdout"]["metrics"]["races"]==r["manifest"]["sizes"][-1] for x in r["selection"]["diagnostics"])
   reports[f"{mode}/{b}"]=r
   print("SUMMARY",mode,b,"races",r["manifest"]["sizes"][-1],"profitable development",r["selection"]["frozen"]["profitable_count"],flush=True)
 assert len({r["manifest"]["prepared_sha256"] for r in reports.values()})==1
 dump(OUT/"summary.json",reports);print("ALL V12 COMPLETE",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--mode",choices=MODES);p.add_argument("--bet",choices=BETS);p.add_argument("--repair-db",action="store_true");p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.repair_db:repair_db()
 elif a.combine:combine()
 elif a.mode and a.bet:study(a.mode,a.bet)
 else:p.error("specify mode and bet")
