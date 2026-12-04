"""V6: joint combination / variable count research, every final, five separate bets.
Outcome-only ranking and hit calibration; historical realized payouts used solely
to select/validate policies, never as an input to a race's ranking or prediction.
Maximize repeatable net profit per final while reporting hit-rate tradeoffs. No fixed ROI target."""
import argparse,math,json,itertools,sys,time,hashlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"finals_relationship_v5"))
import learn as prior
v=prior.v
OUT=Path("joint_output")
SEED=1206
BETS=list(v.BETS)
MAXN={"wide":36,"2shafuku":36,"2shatan":72,"3renpuku":84,"3rentan":504}
def write(p,o):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False))
def sha(p):return prior.sha(p)
def load():
 fs,m=prior.load()
 frozen=json.loads(Path("v5_final/frozen.json").read_text())
 assert frozen["accepted_on_validation"] and frozen["selected_candidate"]["block"]=="role" and frozen["selected_candidate"]["kind"]=="conditional"
 valpath=Path("v5_validation/role-conditional/validation.joblib")
 val=joblib.load(valpath);hold=joblib.load("v5_final/holdout_predictions.joblib")
 assert val["ids"]==[a["r"]["rid"] for f in fs[1:3] for a in f]
 assert hold["ids"]==[a["r"]["rid"] for a in fs[3]]
 assert len(val["probabilities"])==len(val["ids"])
 for a,p in zip(fs[3],hold["baseline"]):assert np.allclose(a["p"],p)
 for f,ps in zip(fs,[ [a["p"] for a in fs[0]],val["probabilities"][:len(fs[1])],val["probabilities"][len(fs[1]):],hold["candidate"]]):
  for a,p in zip(f,ps):
   p=np.asarray(p,dtype=float);assert len(p)==len(a["c"]) and np.all(np.isfinite(p)) and np.all(p>=0) and np.isclose(p.sum(),1)
   a["q"]=p
 # V5 corrected OOF does not exist for f0: use V2 there, explicitly flagged.
 return fs,{"prepared_sha256":m["folds_sha256"],"v5_validation_sha256":sha(valpath),"v5_holdout_sha256":sha(Path("v5_final/holdout_predictions.joblib")),"sizes":list(map(len,fs))}
def entropy(p):
 z=p[p>0];return float(-np.sum(z*np.log(z))/math.log(len(p)))
def build(a,b):
 r=a["r"];es=r["es"];lm=r["lm"];p=a["p"];q=a["q"];k,ordered,_=v.BETS[b]
 cs=sorted({tuple(sorted(t)) for c in a["c"] for t in itertools.combinations(c,2)} if b=="wide" else {v.src.key(c[:k],ordered) for c in a["c"]})
 idx={c:i for i,c in enumerate(cs)};n=len(cs)
 hits=np.asarray([[idx[tuple(sorted(t))] for t in itertools.combinations(c,2)] if b=="wide" else [idx[v.src.key(c[:k],ordered)]] for c in a["c"]],np.int32)
 def marg(z):return np.bincount(hits.ravel(),weights=np.repeat(z,hits.shape[1]),minlength=n)
 p0,p5=marg(p),marg(q)
 assert np.isclose(p0.sum(),hits.shape[1]) and np.isclose(p5.sum(),hits.shape[1])
 y=np.zeros(n,np.int8);y[hits[a["y"]]]=1
 paid=r["paid"].get(b)
 pay=np.asarray([paid.get(c,0) for c in cs],float) if paid is not None else np.full(n,np.nan)
 if paid is not None:assert np.array_equal(pay>0,y.astype(bool))
 pat=np.asarray(a["pat"]);mass=np.zeros((n,5),float)
 for j in range(5):
  mask=pat==j
  mass[:,j]=np.bincount(hits[mask].ravel(),weights=np.repeat(q[mask],hits.shape[1]),minlength=n)
 # Weighted mean of the validated V5 role-history block, restricted to each ticket's
 # corresponding joint podium events. Missing values retained.
 z=a["X"]["role"];num=np.zeros((n,z.shape[1]));den=np.zeros_like(num)
 for j in range(hits.shape[1]):
  w=q[:,None]*np.isfinite(z);np.add.at(num,hits[:,j],np.nan_to_num(z,nan=0.)*w);np.add.at(den,hits[:,j],w)
 role=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
 cars=sorted(es);sc={c:v.num(es[c].get("score")) for c in cars}
 avg=v.safe_mean(list(sc.values()));ctx=[len(cars),n,entropy(p),entropy(q),float(np.abs(p-q).sum()),*[int(r["group"]==g) for g in v.GROUPS]]
 X=[];line_keys=[];car_ix=[]
 for i,c in enumerate(cs):
  pos=[lm[u][1] for u in c];sizes=[lm[u][2] for u in c];ls=[lm[u][0] for u in c]
  feat=[]
  for u in c:
   e=es[u]
   feat.extend([sc[u]-avg,*[v.num(e.get(f)) for f in ("age","term","b_count","s_count","win_rate","top2_rate","top3_rate")],lm[u][1],lm[u][2]])
  X.append([*ctx,p0[i],p5[i],math.log(max(p0[i],1e-15)),math.log(max(p5[i],1e-15)),p5[i]-p0[i],*mass[i],len(set(ls)),min(pos),max(pos),*pos,*sizes,*feat,*role[i]])
  line_keys.append(tuple(ls if ordered else sorted(ls)))
  car_ix.append([cars.index(u) for u in c])
 keys={k:i for i,k in enumerate(sorted(set(line_keys)))}
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"p":p,"q":q,"p0":p0,"p5":p5,"y":y,"pay":pay,"hits":hits,"true":a["y"],"cs":cs,"n":n,
 "ctx":np.asarray(ctx,float),"X":np.asarray(X,np.float32),"line_keys":np.asarray([keys[k] for k in line_keys]),"car_ix":np.asarray(car_ix,np.int32)}
def fit_rank(rows):
 X=np.concatenate([r["X"] for r in rows]);y=np.concatenate([r["y"] for r in rows])
 w=np.concatenate([np.full(r["n"],1/r["n"]) for r in rows]);w/=w.mean()
 lin=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=.08,max_iter=400))
 tree=HistGradientBoostingClassifier(max_iter=240,max_leaf_nodes=15,min_samples_leaf=90,l2_regularization=10,learning_rate=.045,early_stopping=False,max_bins=64,random_state=SEED)
 lin.fit(X,y,logisticregression__sample_weight=w);tree.fit(X,y,sample_weight=w)
 print("RANK FIT",len(rows),X.shape,int(y.sum()),"iterations",int(lin[-1].n_iter_[0]),tree.n_iter_,flush=True)
 return lin,tree
def normalize(q,b):
 if b!="wide":return q/max(q.sum(),1e-15)
 # projection to sum 3 with each marginal <=1
 q=np.maximum(q,1e-12);lo=0.;hi=3/max(q.min(),1e-12)
 for _ in range(45):
  mid=(lo+hi)/2
  if np.minimum(mid*q,1).sum()>3:hi=mid
  else:lo=mid
 return np.minimum((lo+hi)/2*q,1)
def simple(q):return np.argsort(-q,kind="stable")
def spread(r,q,lam,style):
 n=r["n"];seen=np.zeros(n,bool);cc=np.zeros(int(r["car_ix"].max())+1);ll=np.zeros(int(r["line_keys"].max())+1);out=[]
 for _ in range(n):
  pen=cc[r["car_ix"]].max(axis=1) if style=="rider" else ll[r["line_keys"]]
  score=q/(1+lam*pen);score[seen]=-np.inf
  i=int(np.argmax(score));out.append(i);seen[i]=True;cc[r["car_ix"][i]]+=1;ll[r["line_keys"][i]]+=1
 return np.asarray(out)
def union(r,p,weight=None):
 n=r["n"];hit=r["hits"];left=np.ones(len(p),bool);seen=np.zeros(n,bool);out=[]
 for _ in range(n):
  # np.bincount can return integer array when all scenarios are exhausted.
  gain=np.bincount(hit[left].ravel(),weights=np.repeat(p[left],hit.shape[1]),minlength=n).astype(float)
  if weight is not None:gain*=weight
  gain[seen]=-np.inf;i=int(np.argmax(gain));out.append(i);seen[i]=True;left &= ~np.any(hit==i,axis=1)
 return np.asarray(out)
def modes(b):
 out=["v2","v5","linear50","linear100","tree50","tree100","consensus","rider025","rider1","line025","line1"]
 return out+(["union_v2","union_v5","union_learned"] if b=="wide" else [])
def orders(r,b,rank):
 a=r["p0"];p=r["p5"];lin,tree=rank
 q1=normalize(lin.predict_proba(r["X"])[:,1],b);q2=normalize(tree.predict_proba(r["X"])[:,1],b)
 s={"v2":a,"v5":p,"linear50":.5*(q1+p),"linear100":q1,"tree50":.5*(q2+p),"tree100":q2,"consensus":normalize(np.sqrt(np.maximum(a*p,0)),b)}
 o={k:simple(q) for k,q in s.items()}
 for k,l,style in (("rider025",.25,"rider"),("rider1",1.,"rider"),("line025",.25,"line"),("line1",1.,"line")):
  o[k]=spread(r,p,l,style);s[k]=p
 if b=="wide":
  o.update(union_v2=union(r,r["p"]),union_v5=union(r,r["q"]),union_learned=union(r,r["q"],np.sqrt(np.maximum(.5*(q1+q2),1e-12)/np.maximum(p,1e-12))))
  s.update(union_v2=a,union_v5=p,union_learned=.5*(q1+q2))
 return o,s
def curves(rows,b,rank):
 out=[];mm=modes(b)
 for r in rows:
  os,ss=orders(r,b,rank);data={}
  n=r["n"];k=np.arange(1,n+1,dtype=float)
  for j,m in enumerate(mm):
   order=os[m];assert len(order)==n and len(set(order))==n
   inv=np.empty(n,int);inv[order]=np.arange(n);first=inv[r["hits"]].min(axis=1)
   c0=np.cumsum(np.bincount(first,weights=r["p"],minlength=n));c5=np.cumsum(np.bincount(first,weights=r["q"],minlength=n))
   c0[-1]=c5[-1]=1.;h=(np.arange(n)>=first[r["true"]]).astype(np.int8)
   pay=np.cumsum(r["pay"][order])
   assert np.all(np.diff(c5)>=-1e-9) and h[-1]==1
   # Candidate probability, union probability, concentration and context;
   # never use payoff, result, or actual labels as count-model features.
   car=np.zeros(int(r["car_ix"].max())+1);cl=np.zeros(int(r["line_keys"].max())+1);conc=[];lc=[]
   for ix,ii in enumerate(order,1):
    car[r["car_ix"][ii]]+=1;cl[r["line_keys"][ii]]+=1;conc.append(car.max()/ix);lc.append(cl.max()/ix)
   X=np.column_stack((np.repeat(r["ctx"][None,:],n,axis=0),np.repeat(np.eye(len(mm))[j][None,:],n,axis=0),
    k,k/n,np.log1p(k),c0,c5,np.diff(np.r_[0.,c0]),np.diff(np.r_[0.,c5]),ss[m][order],np.cumsum(ss[m][order]),np.asarray(conc),np.asarray(lc)))
   data[m]={"X":X.astype(np.float32),"hit":h,"pay":pay,"order":order,"raw":np.clip(c5,0,1),"count":n}
  out.append({"r":r,"data":data})
 print("CURVES",b,len(out),"actions",sum(r["r"]["n"]*len(mm) for r in out),flush=True)
 return out
def fit_count(rows,b):
 mm=modes(b);X=np.concatenate([r["data"][m]["X"] for r in rows for m in mm])
 y=np.concatenate([r["data"][m]["hit"] for r in rows for m in mm])
 w=np.concatenate([np.full(r["r"]["n"],1/(r["r"]["n"]*len(mm))) for r in rows for m in mm]);w/=w.mean()
 lin=make_pipeline(StandardScaler(),LogisticRegression(C=.08,max_iter=400))
 tree=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=120,l2_regularization=10,learning_rate=.045,early_stopping=False,max_bins=64,random_state=SEED)
 lin.fit(X,y,logisticregression__sample_weight=w);tree.fit(X,y,sample_weight=w)
 print("COUNT FIT",len(rows),X.shape,int(y.sum()),"iterations",int(lin[-1].n_iter_[0]),tree.n_iter_,flush=True)
 return lin,tree
def calibrate(rows,b,models):
 mm=modes(b);loss=defaultdict(list);brier=defaultdict(list)
 for r in rows:
  for m in mm:
   d=r["data"][m];X=d["X"];y=d["hit"]
   for name,model in zip(("raw","logistic","tree"),(None,*models)):
    p=d["raw"].copy() if model is None else model.predict_proba(X)[:,1]
    p=np.clip(np.maximum.accumulate(p),0,1);p[-1]=1.
    d[name]=p
    s=np.clip(p,1e-8,1-1e-8)
    loss[name].append(float(np.mean(-y*np.log(s)-(1-y)*np.log1p(-s))))
    brier[name].append(float(np.mean((p-y)**2)))
 print("COUNT CALIBRATION",b,{k:{"nll":float(np.mean(x)),"brier":float(np.mean(brier[k]))} for k,x in loss.items()},flush=True)
 return {k:{"nll":float(np.mean(x)),"brier":float(np.mean(brier[k]))} for k,x in loss.items()}
def pack(rows,b):
 # Padded arrays with per-race valid counts; all feasible prefixes kept.
 n=np.asarray([r["r"]["n"] for r in rows]);N=int(n.max());k=np.arange(1,N+1);mask=k[None,:]<=n[:,None]
 data={}
 for m in modes(b):
  d={}
  for field in ("hit","pay","raw","logistic","tree"):
   a=np.zeros((len(rows),N),float)
   for i,r in enumerate(rows):
    s=r["data"][m][field];a[i,:len(s)]=s
    a[i,len(s):]=s[-1]
   d[field]=a
  data[m]=d
 return {"rows":rows,"n":n,"k":k,"mask":mask,"data":data,"valid":np.asarray([np.isfinite(r["r"]["pay"]).all() for r in rows]),"ix":np.arange(len(rows))}
def policy_grid(b):
 # Fixed count is a comparator, not a constraint on adaptive counts.
 for m in modes(b):
  for k in range(1,MAXN[b]+1):yield (m,"fixed","raw",k)
  for cal in ("raw","logistic","tree"):
   for p in np.arange(.01,1,.01):yield (m,"coverage",cal,round(float(p),2))
   for lam in np.geomspace(.0001,.75,65):yield (m,"marginal",cal,float(lam))
def apply(pack,spec):
 m,kind,cal,param=spec;n=pack["n"];d=pack["data"][m]
 if kind=="fixed":return np.minimum(n,int(param))
 if kind=="coverage":return np.minimum(n,1+np.argmax(d[cal]>=param,axis=1))
 score=np.where(pack["mask"],d[cal]-param*pack["k"][None,:],-np.inf)
 return np.argmax(score,axis=1)+1
def quick(pack,spec,rebate,ks=None,subset=None):
 ks=apply(pack,spec) if ks is None else ks
 assert np.all((ks>=1)&(ks<=pack["n"]))
 m=spec[0];d=pack["data"][m];i=pack["ix"];hit=d["hit"][i,ks-1];pay=d["pay"][i,ks-1]
 mask=np.ones(len(ks),bool) if subset is None else subset
 valid=pack["valid"]&mask;stake=float(100*ks[valid].sum());p=float(pay[valid].sum())
 return {"races":int(mask.sum()),"cash_races":int(valid.sum()),"hit_rate":float(hit[mask].mean()),"mean_count":float(ks[mask].mean()),"roi":100*p/stake if stake else None,
  "roi_with_points":100*p/stake+100*rebate if stake else None,"stake":stake,"payout":p,
  "net_profit":p-stake*(1-rebate),"net_per_cash_race":(p-stake*(1-rebate))/int(valid.sum()) if valid.any() else None,
  "net_per_cash_race_without_largest_payout":(p-stake*(1-rebate)-float(pay[valid].max()))/int(valid.sum()) if valid.any() else None}
def key(s):
 return "|".join(map(str,s))
def frontier(records,field):
 # Non-dominated over hit rate, return and average number of tickets.
 # For each hit-rate bin retain the best return; full three-dimensional
 # frontier of shortlist computed separately for transparency.
 arr=[r for r in records if r[field]["roi_with_points"] is not None]
 best=[]
 for r in sorted(arr,key=lambda r:(-r[field]["hit_rate"],-r[field]["roi_with_points"],r[field]["mean_count"])):
  s=r[field]
  if not any(t[field]["hit_rate"]>=s["hit_rate"] and t[field]["roi_with_points"]>=s["roi_with_points"] and t[field]["mean_count"]<=s["mean_count"] for t in best):
   best=[t for t in best if not(s["hit_rate"]>=t[field]["hit_rate"] and s["roi_with_points"]>=t[field]["roi_with_points"] and s["mean_count"]<=t[field]["mean_count"])]
   best.append(r)
 return best
def screen(pack,b,rebate):
 records=[]
 for spec in policy_grid(b):
  s=quick(pack,spec,rebate);records.append({"spec":list(spec),"train":s})
 assert all(r["train"]["cash_races"]>0 for r in records)
 # Freeze shortlist using only earlier policy-development dates. Keep
 # per-family high-profit, high-return and high-hit profitable candidates,
 # plus tradeoffs across hit-rate bands; no late-test selection.
 keep={}
 def add(r):keep[key(r["spec"])]=r
 by=defaultdict(list)
 for r in records:by[tuple(r["spec"][:3])].append(r)
 for rs in by.values():
  for r in sorted(rs,key=lambda r:(-r["train"]["roi_with_points"],-r["train"]["hit_rate"],r["train"]["mean_count"]))[:5]:add(r)
  for r in sorted(rs,key=lambda r:(-r["train"]["net_per_cash_race"],-r["train"]["hit_rate"],r["train"]["mean_count"]))[:10]:add(r)
  for r in sorted(rs,key=lambda r:(-r["train"]["net_per_cash_race_without_largest_payout"],-r["train"]["hit_rate"]))[:5]:add(r)
  eligible=[r for r in rs if r["train"]["net_profit"]>0]
  for r in sorted(eligible,key=lambda r:(-r["train"]["hit_rate"],-r["train"]["net_per_cash_race"],r["train"]["mean_count"]))[:10]:add(r)
  bins=defaultdict(list)
  for r in rs:bins[int(r["train"]["hit_rate"]*20)].append(r)
  for rs2 in bins.values():
   add(max(rs2,key=lambda r:r["train"]["roi_with_points"]))
   add(max(rs2,key=lambda r:r["train"]["net_per_cash_race"]))
   add(max(rs2,key=lambda r:r["train"]["net_per_cash_race_without_largest_payout"]))
 # Include every fixed-count V2 and V5 baseline even if screened out.
 for r in records:
  if r["spec"][0] in ("v2","v5") and r["spec"][1]=="fixed":add(r)
 print("POLICY SCREEN",b,len(records),"shortlist",len(keep),"train positive-profit count",sum(r["train"]["net_profit"]>0 for r in records),flush=True)
 return records,list(keep.values())
def robust_profit(r):
 return min(r["train"]["net_per_cash_race"],r["validation"]["net_per_cash_race"])
def robust_hit(r):
 return min(r["train"]["hit_rate"],r["validation"]["hit_rate"])
def choose(records):
 assert records and all(r["train"]["cash_races"]>0 and r["validation"]["cash_races"]>0 for r in records)
 # Primary policy: maximize the weaker-period net profit per race. An actual
 # positive profit in both periods is the success criterion, not a fixed ROI
 # target. Hit rate breaks ties; a separate highest-hit profitable policy is
 # retained so this tradeoff is visible and not hidden by an arbitrary weight.
 eligible=[r for r in records if robust_profit(r)>0]
 best=max(records,key=lambda r:(robust_profit(r),robust_hit(r),min(r["train"]["roi_with_points"],r["validation"]["roi_with_points"]),-r["validation"]["mean_count"]))
 highest_hit=max(eligible,key=lambda r:(robust_hit(r),robust_profit(r),-r["validation"]["mean_count"])) if eligible else None
 return best,len(eligible),highest_hit
def profit_frontier(records):
 # Nondominated weaker-period net profit versus weaker-period hit rate.
 # Both axes are computed only from development/validation, never holdout.
 front=[];best=-math.inf
 for r in sorted(records,key=lambda r:(-robust_hit(r),-robust_profit(r),r["validation"]["mean_count"])):
  profit=robust_profit(r)
  if profit>best:
   front.append({"spec":r["spec"],"worst_period_net_per_race":profit,"worst_period_hit_rate":robust_hit(r),"train":r["train"],"validation":r["validation"]})
   best=profit
 return front
def test_policy_selection():
 def rec(name,p1,p2,h1,h2):
  def met(p,h):return {"cash_races":100,"net_per_cash_race":p,"net_profit":100*p,"hit_rate":h,"roi_with_points":100+p,"mean_count":2.}
  return {"spec":[name],"train":met(p1,h1),"validation":met(p2,h2)}
 a=rec("loss",100,-2,.9,.9);b=rec("profit",5,4,.2,.3);c=rec("high_hit",2,3,.8,.7)
 best,n,hit=choose([a,b,c]);assert best is b and n==2 and hit is c
 best,n,hit=choose([a]);assert best is a and n==0 and hit is None
 assert len(profit_frontier([a,b,c]))==3
 print("POLICY SELECTION SELF-TEST PASSED",flush=True)
def detail(pack,spec,rebate,ks=None):
 ks=apply(pack,spec) if ks is None else ks;d=pack["data"][spec[0]];i=pack["ix"];hit=d["hit"][i,ks-1];pay=d["pay"][i,ks-1]
 s=quick(pack,spec,rebate,ks);daily=defaultdict(lambda:[0.,0.]);monthly=defaultdict(lambda:[0.,0.]);rows=[]
 for j,(item,k,h,pa) in enumerate(zip(pack["rows"],ks,hit,pay)):
  r=item["r"];dd=item["data"][spec[0]]
  rr={"race_id":r["rid"],"date":r["date"],"group":r["group"],"count":int(k),"hit":bool(h),"payout":float(pa) if np.isfinite(pa) else None,"estimated_hit_probability":float(dd[spec[2]][k-1]),"tickets":[list(r["cs"][t]) for t in dd["order"][:k]]}
  rows.append(rr)
  if np.isfinite(pa):
   for table,key2 in ((daily,r["date"]),(monthly,r["date"][:7])):
    table[key2][0]+=100*k;table[key2][1]+=pa
 arr=np.asarray([daily[k] for k in sorted(daily)],float);rng=np.random.default_rng(SEED)
 ix=rng.integers(0,len(arr),size=(3000,len(arr)));boot=arr[ix].sum(axis=1);rois=100*boot[:,1]/boot[:,0]+100*rebate
 net=arr[:,1]-(1-rebate)*arr[:,0];cum=np.r_[0,np.cumsum(net)]
 pp=np.sort(pay[np.isfinite(pay)])[::-1];s.update(points=s["stake"]*rebate,profit=s["payout"]-(1-rebate)*s["stake"],roi_ci_day_bootstrap=list(map(float,np.quantile(rois,[.025,.975]))),max_daily_drawdown=float((np.maximum.accumulate(cum)-cum).max()),
  point_distribution=dict(Counter(map(int,ks))),largest_hit_share=float(pp[0]/pp.sum()) if pp.sum()>0 else None,top3_hit_share=float(pp[:3].sum()/pp.sum()) if pp.sum()>0 else None,
  roi_without_largest_payout=100*(s["payout"]-pp[0])/s["stake"]+100*rebate if len(pp) and s["stake"] else None,
  monthly={m:{"stake":float(x[0]),"payout":float(x[1]),"roi_with_points":100*x[1]/x[0]+100*rebate} for m,x in sorted(monthly.items())},
  groups={g:quick(pack,spec,rebate,ks,np.asarray([r["r"]["group"]==g for r in pack["rows"]])) for g in sorted({r["r"]["group"] for r in pack["rows"]})},
  all_races_predicted=True)
 return s,rows
def main(b):
 start=time.monotonic();fs,manifest=load();f0,f1,f2,fh=[[build(a,b) for a in f] for f in fs]
 days=sorted({r["date"] for r in f0});cut=days[len(days)//2];a0=[r for r in f0 if r["date"]<cut];b0=[r for r in f0 if r["date"]>=cut]
 assert min(map(len,(a0,b0,f1,f2,fh)))>=50
 print("DATA",b,manifest,"seed split",cut,len(a0),len(b0),"payout coverage",[sum(np.isfinite(r["pay"]).all() for r in f) for f in (a0,b0,f1,f2,fh)],flush=True)
 # Prequential ranking and count calibration. No future results in fit.
 c0=curves(b0,b,fit_rank(a0))
 c1=curves(f1,b,fit_rank(f0));cal1=fit_count(c0,b);cm1=calibrate(c1,b,cal1)
 c2=curves(f2,b,fit_rank(f0+f1));cal2=fit_count(c0+c1,b);cm2=calibrate(c2,b,cal2)
 p1=pack(c1,b);p2=pack(c2,b);rebate=0 if b=="wide" else .05
 all_records,shortlist=screen(p1,b,rebate)
 for r in shortlist:r["validation"]=quick(p2,r["spec"],rebate)
 best,npass,hit_policy=choose(shortlist)
 # Compare and freeze independently selected plain-probability policy.
 baseline_pool=[r for r in shortlist if r["spec"][0] in ("v2","v5") and r["spec"][1]=="fixed"]
 fixed,nfixed,_=choose(baseline_pool)
 frozen={"selected":best,"profitable_policy_count":npass,"highest_hit_profitable_policy":hit_policy,"fixed_baseline":fixed,"fixed_profitable_count":nfixed,"objective":"maximize minimum development/validation net profit per final; hit rate as tie-breaker; separate highest-hit profitable alternative",
  "policy_grid_count":len(all_records),"shortlist_count":len(shortlist),"calibration_train":cm1,"calibration_validation":cm2,
  "validation_frontier":frontier(shortlist,"validation"),"robust_profit_hit_frontier":profit_frontier(shortlist),"manifest":manifest}
 write(OUT/f"{b}_frozen.json",frozen);write(OUT/f"{b}_policy_search.json",{"development_grid":all_records,"shortlist":shortlist})
 print("FROZEN",b,best,"profitable_policy_count",npass,"highest_hit",hit_policy,"fixed",fixed,flush=True)
 # Historical test accessed only after policy freeze. It has already been
 # inspected in earlier rounds and is NOT an untouched independent test.
 rank_final=fit_rank(f0+f1+f2);count_final=fit_count(c0+c1+c2,b)
 ch=curves(fh,b,rank_final);cmh=calibrate(ch,b,count_final);ph=pack(ch,b)
 selected,rows=detail(ph,best["spec"],rebate)
 fixed_test,_=detail(ph,fixed["spec"],rebate)
 highest_hit_test,highest_hit_rows=detail(ph,hit_policy["spec"],rebate) if hit_policy is not None else (None,None)
 if highest_hit_rows is not None:write(OUT/f"{b}_highest_hit_race_predictions.json",highest_hit_rows)
 same_ks=apply(ph,best["spec"]);same_v2,_=detail(ph,("v2","fixed","raw",1),rebate,same_ks);same_v5,_=detail(ph,("v5","fixed","raw",1),rebate,same_ks)
 # All feasible fixed counts for every ranking family, to expose actual tradeoffs.
 test_grid={}
 for m in modes(b):
  test_grid[m]={str(k):quick(ph,(m,"fixed","raw",k),rebate) for k in range(1,int(ph["n"].max())+1)}
 result={"bet":b,"rebate":rebate,"frozen":frozen,"holdout":selected,"holdout_fixed_baseline":fixed_test,"holdout_same_count_v2":same_v2,"holdout_same_count_v5":same_v5,"holdout_calibration":cmh,
 "holdout_fixed_curves":test_grid,"holdout_highest_hit_profitable_policy":highest_hit_test,"holdout_profitable":selected["profit"]>0,"all_stages_profitable":npass>0 and selected["profit"]>0,
 "seconds":time.monotonic()-start,"limits":["All finals receive at least one ticket in each independent bet-type study. No skip, no fixed axis.",
 "Net profit includes 5% points for four bet types and zero for wide. Zero profit is not a success; no fixed ROI target.",
 "No pre-deadline odds or payout inputs; realized payouts used to select policy on earlier data and for evaluation only. This is not a live odds-aware system.",
 "V2 probabilities used for earliest ranking seed because no V5 OOF exists there. V5 correction selected using earlier validation folds; comparisons are not fully nested.",
 "2026H2 test is previously inspected, not a fresh untouched test. G1/G2/G3 not represented in that test.",
 "Ranking families and threshold grids are research design choices, not exhaustive enumeration of every possible ticket subset. No arbitrary maximum count below field size.",
 "No minimum hit rate specified. Maximize weaker-period net profit per final; preserve a separate highest-hit positive-profit policy and profit/hit frontier. Bootstrap uncertainty and outlier dependence reported, not guaranteed.",
 "Independent five-bet comparison, not combined portfolio; missing payout records excluded only from financial metric and explicitly counted."]}
 write(OUT/f"{b}_report.json",result);write(OUT/f"{b}_race_predictions.json",rows)
 joblib.dump({"rank":rank_final,"count":count_final,"policy":best["spec"],"manifest":manifest},OUT/f"{b}_model.joblib",compress=3)
 print("COMPLETE",b,{k:selected[k] for k in ("races","cash_races","hit_rate","mean_count","roi_with_points","profit","net_per_cash_race","roi_ci_day_bootstrap","max_daily_drawdown")},result["all_stages_profitable"],flush=True)
def combine():
 allr={}
 for b in BETS:
  p=Path("all_joint")/f"joint-{b}"/f"{b}_report.json"
  r=json.loads(p.read_text());assert r["bet"]==b and r["holdout"]["all_races_predicted"] and r["holdout"]["races"]==r["frozen"]["manifest"]["sizes"][-1]
  allr[b]={k:x for k,x in r.items() if k!="holdout_fixed_curves"}
 assert len({r["frozen"]["manifest"]["prepared_sha256"] for r in allr.values()})==1
 write(OUT/"summary.json",allr)
 print("ALL FIVE COMPLETE",flush=True)
 for b,r in allr.items():print("SUMMARY",b,r["frozen"]["selected"]["spec"],r["frozen"]["profitable_policy_count"],r["holdout"]["hit_rate"],r["holdout"]["mean_count"],r["holdout"]["roi_with_points"],r["all_stages_profitable"],flush=True)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--bet",choices=BETS);p.add_argument("--combine",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
 if a.self_test:test_policy_selection()
 elif a.combine:combine()
 elif a.bet:main(a.bet)
 else:p.error("specify bet or combine")
