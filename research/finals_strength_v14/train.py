"""V14: independent entry/line strength and conditional finishing ability.
Three independent information regimes, none needs v5_expected, old forecasts,
payout or odds. Every legal podium retained. No ticket selection or staking.
Training targets: winner, second given winner, third given first two.
Inference expands ALL feasible prefixes, never observes current race results.
"""
import argparse,itertools,math,json,time,hashlib,unicodedata,warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import joblib
from scipy.special import logsumexp
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
OUT=Path("strength_output")
MODES=("entry_line","meeting","raw_pair")
FIELDS="age term gear score s_count b_count nige_count makuri_count sashi_count mark_count first_count second_count third_count outside_count win_rate top2_rate top3_rate".split()
CLASSES=("SS","S1","S2","A1","A2","A3")
GROUPS=("F1_A12","F1_S","F2_A12","F2_A3","G3","G2","G1","G1G2")
CONFIGS={"linear":None,"tree7":(7,240,30,.04,8),"tree15":(15,300,45,.035,12),"tree31":(31,300,60,.035,20)}
TEMPS=(.7,.85,1.,1.2,1.5,2.)
SEED=1412
def dump(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def norm(x):return unicodedata.normalize("NFKC",str(x if x is not None else "")).strip()
def num(x):
 try:return float(norm(x).replace(",","").replace("%",""))
 except (ValueError,TypeError):return np.nan
def clean(x):
 x=np.asarray(x,dtype=np.float32);x[~np.isfinite(x)]=np.nan;return x
def agg(x,d):
 if not len(x):return np.full(3*d,np.nan)
 x=np.asarray(x,float)
 with warnings.catch_warnings():
  warnings.simplefilter("ignore",RuntimeWarning)
  return np.r_[np.nanmean(x,axis=0),np.nanmax(x,axis=0),np.nanstd(x,axis=0)]
def avg(x):
 a=np.asarray(x,float);a=a[np.isfinite(a)];return float(a.mean()) if len(a) else np.nan
def rankcols(x):
 out=np.full_like(x,np.nan,dtype=float)
 for k in range(x.shape[1]):
  col=x[:,k];ok=np.isfinite(col);a=col[ok]
  if len(a):out[ok,k]=[(np.sum(a<v)+.5*np.sum(a==v))/len(a) for v in a]
 return out
def meeting(e,h):
 # Only previous days of the meeting, already timestamp-filtered by source.
 # No history available is represented explicitly, not an adverse result.
 if not h:return np.r_[0.,np.full(14,np.nan)]
 last=h[-1]
 return np.array([len(h),avg([x["position"]/x["n"] for x in h if x["n"]]),
  avg([x["position"]==1 for x in h]),avg([x["position"]<=2 for x in h]),avg([x["position"]<=3 for x in h]),
  avg([x["last200"] for x in h]),avg([x["opponent"] for x in h]),avg(["B" in x["sb"] for x in h]),
  avg(["S" in x["sb"] for x in h]),avg([x["linepos"] for x in h]),num(last.get("position")),
  num(last.get("last200")),num(e.get("score"))-num(last.get("score")),
  avg([x["method"]=="逃" for x in h]),avg([x["method"]=="捲" for x in h])],float)
def make_input(r,mode,history_blocks=None,history_combos=None):
 """Prediction-only: r need not contain podium, paid, finish or outcomes."""
 es=r["es"];lm=r["lm"];cars=sorted(es);n=len(cars)
 assert n>=3 and set(cars)==set(lm)
 raw=clean([[num(es[c].get(f)) for f in FIELDS] for c in cars])
 pos={c:i for i,c in enumerate(cars)};d=raw.shape[1]
 with warnings.catch_warnings():
  warnings.simplefilter("ignore",RuntimeWarning)
  mean=np.nanmean(raw,axis=0);sd=np.nanstd(raw,axis=0)
 rel=(raw-mean)/np.maximum(sd,1e-6);ranks=rankcols(raw)
 field=agg(raw,d);line_members=defaultdict(list)
 for c in cars:line_members[lm[c][0]].append(c)
 line={g:sorted(cs,key=lambda c:lm[c][1]) for g,cs in line_members.items()}
 la={g:agg(raw[[pos[c] for c in cs]],d) for g,cs in line.items()}
 ls=np.stack(list(la.values()));line_rank=rankcols(ls);line_order={g:i for i,g in enumerate(line)}
 ctx=np.r_[n,len(line),*[int(r["group"]==g) for g in GROUPS],field,agg(ls,ls.shape[1])]
 # Rider ability, relative strength, line leader strength, position,
 # teammates and opponents' field profiles; no manually assigned ability.
 rider={}
 for c in cars:
  i=pos[c];g,p,size=lm[c];e=es[c];mates=[raw[pos[u]] for u in line[g] if u!=c];others=[raw[pos[u]] for u in cars if lm[u][0]!=g]
  front=line[g][0];ahead=[raw[pos[u]] for u in line[g] if lm[u][1]<p];behind=[raw[pos[u]] for u in line[g] if lm[u][1]>p]
  x=np.r_[raw[i],rel[i],ranks[i],i+1,p,size,
   *[int(norm(e.get("class"))==z) for z in CLASSES],*[int(norm(e.get("style"))==z) for z in ("逃","両","追")],
   raw[pos[front]],raw[i]-raw[pos[front]],la[g],line_rank[line_order[g]],
   agg(mates,d),agg(others,d),agg(ahead,d),agg(behind,d)]
  if mode!="entry_line":x=np.r_[x,meeting(e,r.get("history",{}).get(c,[]))]
  rider[c]=x
 def relation(c,u):
  g,p,s=lm[c];h,q,t=lm[u]
  return np.r_[g==h,p-q,s-t,raw[pos[c]]-raw[pos[u]],ranks[pos[c]]-ranks[pos[u]],
   la[g]-la[h],norm(es[c].get("prefecture"))==norm(es[u].get("prefecture"))]
 # Optional raw pair blocks only. No residual expectations, model
 # forecasts or current results. For each prefix, average over ALL legal
 # completions, not the realized next finish.
 rawlookup={}
 if mode=="raw_pair":
  assert history_blocks is not None and history_combos is not None
  Z=clean(np.column_stack([history_blocks[k] for k in ("duel","line","role","triple")]))
  for i,c in enumerate(history_combos):
   for k in (1,2,3):rawlookup.setdefault(tuple(c[:k]),[]).append(i)
  with warnings.catch_warnings():
   warnings.simplefilter("ignore",RuntimeWarning)
   rawlookup={k:np.nanmean(Z[ix],axis=0) for k,ix in rawlookup.items()}
 # Cache relative field and pair features, without changing model inputs.
 relations={(c,u):relation(c,u) for c,u in itertools.permutations(cars,2)}
 rest_cache={}
 groups=[]
 for stage in range(3):
  gg={}
  for prefix in itertools.permutations(cars,stage):
   rem=[c for c in cars if c not in prefix]
   X=[]
   for c in rem:
    # Evaluate every remaining rider, conditioned only on hypothetical
    # earlier finishers. Include remaining-field context after removal.
    rest_key=tuple(u for u in rem if u!=c)
    if rest_key not in rest_cache:rest_cache[rest_key]=agg([raw[pos[u]] for u in rest_key],d)
    x=np.r_[ctx,rider[c],rest_cache[rest_key]]
    for u in prefix:x=np.r_[x,rider[u],relations[c,u]]
    if len(prefix)==2:x=np.r_[x,relations[prefix[0],prefix[1]]]
    if mode=="raw_pair":x=np.r_[x,rawlookup[prefix+(c,)]]
    X.append(x)
   gg[prefix]=(tuple(rem),clean(X))
  groups.append(gg)
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"cars":cars,"groups":groups}
def load(mode):
 p=Path("relationship_prepared/folds.joblib");m=json.loads(Path("relationship_prepared/manifest.json").read_text())
 with p.open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
 assert h==m["folds_sha256"]
 fs=joblib.load(p);out=[]
 for fi,fold in enumerate(fs):
  rr=[]
  for a in fold:
   # Labels strictly separate from input features.
   r=a["r"];z=make_input(r,mode,a["X"],a["c"]);z["label"]=tuple(r["podium"])
   assert z["label"]==tuple(a["c"][a["y"]]);rr.append(z)
  out.append(rr);print("DATA",mode,fi,len(rr),"dimensions",[rr[0]["groups"][k][next(iter(rr[0]["groups"][k]))][1].shape[1] for k in range(3)],flush=True)
 assert list(map(len,out))==m["fold_sizes"]
 assert all(max(x["date"] for x in a)<min(x["date"] for x in b) for a,b in zip(out,out[1:]))
 return out,{"prepared_sha256":h,"sizes":list(map(len,out))}
def training(rows,stage):
 X=[];ys=[];lens=[]
 for r in rows:
  label=r["label"];cars,x=r["groups"][stage][label[:stage]];y=np.zeros(len(cars),np.int8);y[cars.index(label[stage])]=1
  X.append(x);ys.append(y);lens.append(len(cars))
 return np.concatenate(X),np.concatenate(ys),np.asarray(lens,int)
def fit(rows,stage,kind):
 start=time.monotonic();X,y,lens=training(rows,stage)
 if kind=="linear":
  im=SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True);sc=StandardScaler()
  z=np.ascontiguousarray(sc.fit_transform(im.fit_transform(X)),np.float64)
  st=np.r_[0,np.cumsum(lens)[:-1]];reg=.1
  def obj(w):
   v=z@w;mx=np.maximum.reduceat(v,st);e=np.exp(v-np.repeat(mx,lens));den=np.add.reduceat(e,st);p=e/np.repeat(den,lens)
   return float(np.mean(mx+np.log(den)-v[y>0])+.5*reg*(w@w)),z.T@(p-y)/len(lens)+reg*w
  o=minimize(obj,np.zeros(z.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":220,"ftol":1e-9})
  assert np.isfinite(o.fun) and np.isfinite(o.x).all()
  model=(kind,im,sc,o.x);iters=int(o.nit)
 else:
  leaves,iters,minleaf,lr,l2=CONFIGS[kind];w=np.repeat(1/lens,lens);w/=w.mean()
  m=HistGradientBoostingClassifier(max_iter=iters,max_leaf_nodes=leaves,min_samples_leaf=minleaf,learning_rate=lr,l2_regularization=l2,early_stopping=False,max_bins=64,random_state=SEED)
  m.fit(X,y,sample_weight=w);model=(kind,m);iters=int(m.n_iter_)
 info={"stage":stage+1,"kind":kind,"races":len(rows),"rows":len(y),"features":X.shape[1],"iterations":iters,"seconds":time.monotonic()-start}
 print("FIT",json.dumps(info),flush=True);return model,info
def logits(model,X):
 if model[0]=="linear":
  _,im,sc,w=model;return sc.transform(im.transform(X))@w
 return model[1].decision_function(X)
def soft(z,t):
 z=np.asarray(z,float)/t;return np.exp(z-logsumexp(z))
def conditional_nll_grid(rows,stage,model):
 X,y,lens=training(rows,stage);z=logits(model,X).astype(float);starts=np.r_[0,np.cumsum(lens)[:-1]]
 result={}
 for temp in TEMPS:
  raw=z/temp;mx=np.maximum.reduceat(raw,starts);den=np.add.reduceat(np.exp(raw-np.repeat(mx,lens)),starts)
  result[temp]=float(np.mean(mx+np.log(den)-raw[y>0]))
 return result
def predict(r,models,temps):
 # Model evaluation batched over hypothetical prefixes. Every legal
 # candidate generated exactly once. No label or price access here.
 probs=[]
 for k,(model,temp) in enumerate(zip(models,temps)):
  gg=r["groups"][k];keys=list(gg);lens=[len(gg[p][0]) for p in keys]
  zz=logits(model,np.concatenate([gg[p][1] for p in keys]))
  out={};offset=0
  for pre,n in zip(keys,lens):
   pp=soft(zz[offset:offset+n],temp);offset+=n;out[pre]=dict(zip(gg[pre][0],map(float,pp)))
  probs.append(out)
 podium=list(itertools.permutations(r["cars"],3))
 p=np.asarray([probs[0][()][a]*probs[1][(a,)][b]*probs[2][(a,b)][c] for a,b,c in podium])
 assert np.isfinite(p).all() and np.isclose(p.sum(),1) and len(p)==math.perm(len(r["cars"]),3)
 return podium,p,probs
def metric(rows,preds):
 n=len(rows);stage=[];ranks={2:[],3:[]};nll={2:[],3:[]};winner=[];pmax=[]
 for r,(cs,p,pr) in zip(rows,preds):
  a,b,c=r["label"];stage.append([-math.log(max(pr[0][()][a],1e-15)),-math.log(max(pr[1][(a,)][b],1e-15)),-math.log(max(pr[2][(a,b)][c],1e-15))])
  winner.append(max(pr[0][()],key=pr[0][()].get)==a);pmax.append(max(p))
  for k in (2,3):
   m=defaultdict(float)
   for t,q in zip(cs,p):m[t[:k]]+=float(q)
   actual=r["label"][:k];o=sorted(m,key=lambda t:(-m[t],t));ranks[k].append(o.index(actual)+1);nll[k].append(-math.log(max(m[actual],1e-15)))
 return {"races":n,"winner_accuracy":float(np.mean(winner)),"conditional_nll_by_finish":np.mean(stage,axis=0).tolist(),"podium_nll":float(np.mean(np.sum(stage,axis=1))),"mean_max_podium_probability":float(np.mean(pmax)),
  "tickets":{str(k):{"mean_rank":float(np.mean(ranks[k])),"median_rank":float(np.median(ranks[k])),"nll":float(np.mean(nll[k])),
   "capture_counts":{str(j):int(np.sum(np.asarray(ranks[k])<=j)) for j in (1,3,5,10,20,40,60,100)}} for k in (2,3)}}
def serialize(rows,preds):
 out=[]
 for r,(cs,p,pr) in zip(rows,preds):
  # Output complete conditional branches, not selected tickets.
  win=[]
  for a,pa in sorted(pr[0][()].items(),key=lambda t:-t[1]):
   sec=[]
   for b,pb in sorted(pr[1][(a,)].items(),key=lambda t:-t[1]):
    third=[{"car":c,"conditional":pc,"joint":pa*pb*pc} for c,pc in sorted(pr[2][(a,b)].items(),key=lambda t:-t[1])]
    sec.append({"car":b,"conditional":pb,"joint":pa*pb,"third":third})
   win.append({"car":a,"probability":pa,"second":sec})
  assert sum(len(t["third"]) for w in win for t in w["second"])==len(cs)
  out.append({"rid":r["rid"],"date":r["date"],"group":r["group"],"winner_branches":win,
    "all_3rentan":[{"ticket":list(cs[i]),"probability":float(p[i])} for i in np.argsort(-p,kind="stable")],
    "all_2shatan":[{"ticket":[w["car"],s["car"]],"probability":s["joint"]} for w in win for s in w["second"]]})
 return out
def study(mode):
 fs,manifest=load(mode);f0,f1,f2,h=fs;choices=[];models_by_fold=[[],[],[]];infos=[]
 for stage in range(3):
  grid=[];foldmodels=[{},{}]
  for kind in CONFIGS:
   m0,i0=fit(f0,stage,kind);m1,i1=fit(f0+f1,stage,kind)
   foldmodels[0][kind]=m0;foldmodels[1][kind]=m1
   a=conditional_nll_grid(f1,stage,m0);b=conditional_nll_grid(f2,stage,m1)
   for temp in TEMPS:
    grid.append({"kind":kind,"temperature":temp,"val1":a[temp],"val2":b[temp]})
   infos.extend([i0,i1])
  # Learned model family and calibration chosen solely on two development
  # folds. Not a fixed quality threshold or a prior model comparison.
  chosen=min(grid,key=lambda z:(z["val1"]+z["val2"])/2)
  choices.append({"stage":stage+1,"selected":chosen,"grid":grid})
  kind=chosen["kind"];models_by_fold[0].append(foldmodels[0][kind]);models_by_fold[1].append(foldmodels[1][kind])
  m2,i2=fit(f0+f1+f2,stage,kind);models_by_fold[2].append(m2);infos.append(i2)
  print("FROZEN",mode,stage+1,chosen,flush=True)
 temps=[c["selected"]["temperature"] for c in choices]
 folder=OUT/mode;folder.mkdir(parents=True,exist_ok=True)
 joblib.dump({"mode":mode,"models":models_by_fold[-1],"temperatures":temps,"choices":choices,"manifest":manifest},folder/"model.joblib",compress=3)
 report={"mode":mode,"manifest":manifest,"choices":choices,"fits":infos}
 for fi,(name,rows) in enumerate(zip(("validation1","validation2","holdout"),(f1,f2,h))):
  pred=[predict({k:v for k,v in r.items() if k!="label"},models_by_fold[fi],temps) for r in rows]
  report[name]=metric(rows,pred)
  dump(folder/f"generated_{name}.json",serialize(rows,pred))
  print("RESULT",mode,name,json.dumps(report[name]),flush=True)
 report["limits"]=["No v5_expected, old predicted scores, odds, payout, ticket-count choice or stake allocation.",
  "All 1693 usable archived finals; 324 historical holdout reused in previous research, not independent new test.",
  "Entry_line requires valid entry and declared line; meeting only uses earlier meeting history; raw_pair uses archived non-residual pair blocks.",
  "Raw pair blocks contain naturally missing histories; no fabricated past performance. Live feature availability and adapter not tested.",
  "Stage model and temperature chosen on two validation periods; validation scores are tuning scores."]
 dump(folder/"report.json",report)
def selftest():
 r={"rid":"x","date":"2026-01-01","group":"F1_S","es":{c:{"score":100+c,"class":"S1"} for c in range(1,5)},"lm":{1:(0,1,2),2:(0,2,2),3:(1,1,1),4:(2,1,1)}}
 x=make_input(r,"entry_line");assert [len(g) for g in x["groups"]]==[1,4,12]
 assert all(len(cs)==4-k for k,g in enumerate(x["groups"]) for cs,_ in g.values())
 x2=make_input({**r,"podium":(4,3,2),"paid":{"fake":999}},"entry_line")
 assert all(np.array_equal(a[1],x2["groups"][k][p][1],equal_nan=True) for k,g in enumerate(x["groups"]) for p,a in g.items())
 print("V14 PREDICTION INPUT SELFTEST PASSED",flush=True)
def combine():
 report={}
 for mode in MODES:
  r=json.loads((Path("all_strength")/f"strength-{mode}"/mode/"report.json").read_text())
  assert r["mode"]==mode and r["holdout"]["races"]==r["manifest"]["sizes"][-1]
  report[mode]=r;print("SUMMARY",mode,json.dumps({"choices":[x["selected"] for x in r["choices"]],"holdout":r["holdout"]}),flush=True)
 assert len({r["manifest"]["prepared_sha256"] for r in report.values()})==1
 dump(OUT/"summary.json",report);print("ALL V14 COMPLETE",flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--mode",choices=MODES);p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:selftest()
 elif a.combine:combine()
 elif a.mode:study(a.mode)
 else:p.error("specify mode")
