"""Finals-only structural probability model and separate timestamped market audit.
Fit only pre-race card/line features. One coherent ordered-podium distribution
supports all five markets. Never fill a missing quote with final odds."""
import os,json,math,itertools,re,gzip,subprocess
from pathlib import Path
from datetime import datetime,timedelta
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
import joblib
import train as src
O=Path("finals_structural_output");O.mkdir(exist_ok=True)
GROUPS=("F1_S","F1_A12","F2_A12","F2_A3","G3","G1","G2","G1G2")
POOLS={"umatan":"2shatan","umaren":"2shafuku","trio":"3renpuku"}
def line_map(r,cars):
 lines=[tuple(map(int,re.findall(r"[1-9]",s))) for s in src.norm(r["r"].get("predicted_line_formation")).split("/")]
 lines=[l for l in lines if l]
 if sorted(c for l in lines for c in l)!=cars:return None
 return {c:(i,j,len(l),l) for i,l in enumerate(lines) for j,c in enumerate(l)}
def make(r):
 cars=sorted(r["es"]);lm=line_map(r,cars)
 if lm is None:return None
 winner=list(r["payouts"].get("3rentan",{}))
 if len(winner)!=1:return None
 orders=np.array(list(itertools.permutations(cars,3)),dtype=np.int16)
 hit=np.flatnonzero(np.all(orders==winner[0],axis=1))
 if len(hit)!=1:return None
 # Original published rider card; no result columns.
 fs=src.FIELDS[:-2]
 a=np.array([[src.num(r["es"][c].get(f)) for f in fs] for c in cars])
 valid=np.isfinite(a)
 med=np.array([np.median(a[valid[:,j],j]) if valid[:,j].any() else 0 for j in range(a.shape[1])])
 a=np.where(valid,a,med)
 mean=a.mean(0);sd=a.std(0);z=(a-mean)/np.maximum(sd,1e-5)
 score=fs.index("score"); back=fs.index("b_count"); win=fs.index("win_rate")
 cidx={c:i for i,c in enumerate(cars)}
 line_strength={i:sum(z[cidx[c],score] for c in l) for i,j,n,l in lm.values()}
 n=len(cars)
 features=[]
 # Every candidate uses its ordered roles and context; race-only constants
 # interact with per-rider/line values rather than being added as intercepts.
 for c in cars:
  i,j,size,l=lm[c]; idx=cidx[c];sty=src.norm(r["es"][c].get("style"))
  own=np.r_[z[idx],valid[idx].astype(float),[sty==s for s in ("逃","両","追")]]
  lf=np.array([j==0,size==1,j==1,j>=2,size,line_strength[i],z[cidx[l[0]],score],z[cidx[l[0]],back],max(z[cidx[t],score] for t in l),np.mean([z[cidx[t],win] for t in l])],float)
  features.append((own,lf))
 oi=np.array([[cidx[int(c)] for c in t] for t in orders])
 own=np.stack([v[0] for v in features]);line=np.stack([v[1] for v in features])
 X0=own[oi].reshape(len(orders),-1)
 X1=np.concatenate([line[oi].reshape(len(orders),-1),np.array([[float(lm[int(a)][0]==lm[int(b)][0]),float(lm[int(a)][0]==lm[int(b)][0] and lm[int(a)][1]<lm[int(b)][1]),abs(lm[int(a)][1]-lm[int(b)][1])] for t in orders for a,b in itertools.combinations(t,2)]).reshape(len(orders),-1)],axis=1)
 # Interaction between the candidate and strength/role of competing lines.
 ctx=np.array([n/9,len({v[0] for v in lm.values()})/5,max(v[2] for v in lm.values())/5,*[float(r["group"]==g) for g in GROUPS]])
 compact=np.concatenate([z[oi][:,:,[score,back,win]].reshape(len(orders),-1),line[oi][:,:,[0,1,2,5]].reshape(len(orders),-1)],axis=1)
 X2=(compact[:,:,None]*ctx[None,None,:]).reshape(len(orders),-1)
 return dict(r=r,orders=orders,y=int(hit[0]),x=np.asarray(np.concatenate([X0,X1,X2],axis=1),np.float32),dims=(X0.shape[1],X0.shape[1]+X1.shape[1],X0.shape[1]+X1.shape[1]+X2.shape[1]),line=lm)
def fit(items,d,reg):
 # Conditional likelihood over all ordered top-three alternatives of each race.
 X=np.concatenate([v["x"][:,:d] for v in items])
 scale=StandardScaler().fit(X);X=scale.transform(X).astype(np.float64)
 lens=np.array([len(v["orders"]) for v in items]);starts=np.r_[0,np.cumsum(lens)[:-1]];truth=starts+np.array([v["y"] for v in items])
 def loss(w):
  scores=X@w;mx=np.maximum.reduceat(scores,starts);e=np.exp(scores-np.repeat(mx,lens));s=np.add.reduceat(e,starts);p=e/np.repeat(s,lens)
  l=np.mean(mx+np.log(s)-scores[truth])+reg*(w@w)/2
  p[truth]-=1
  return l,X.T@p/len(items)+reg*w
 opt=minimize(loss,np.zeros(d),jac=True,method="L-BFGS-B",options={"maxiter":180,"ftol":1e-8})
 print("FIT",d,reg,len(items),opt.nit,float(opt.fun),opt.success,flush=True)
 return (scale,opt.x)
def pred(v,model):
 s,w=model;z=s.transform(v["x"][:,:len(w)])@w;return np.exp(z-logsumexp(z))
def metrics(items,model):
 ps=[pred(v,model) for v in items]
 return {"races":len(items),"joint_logloss":float(np.mean([-np.log(max(p[v["y"]],1e-15)) for p,v in zip(ps,items)])),"first_accuracy":float(np.mean([v["orders"][np.argmax(np.bincount(v["orders"][:,0],weights=p)[v["orders"][:,0]])][0]==v["orders"][v["y"],0] for p,v in zip(ps,items)]))}
def market_probs(v,p):
 out={b:defaultdict(float) for b in src.BETS}
 for t,w in zip(v["orders"],p):
  t=tuple(map(int,t))
  for b,(k,ordered,_) in src.BETS.items():
   keys=list(itertools.combinations(t,2)) if b=="wide" else [t[:k]]
   for q in keys:out[b][src.key(q,ordered)]+=float(w)
 for b,z in out.items():assert abs(sum(z.values())-(3 if b=="wide" else 1))<1e-7
 return out
def quote_book(rec,pool):
 off=rec.get("official",{});d=off.get("deadline")
 if not d:return {}
 deadline=datetime.fromisoformat(d)
 if deadline.tzinfo is None:return {}
 target=deadline-timedelta(minutes=5);frames=defaultdict(list)
 for f in rec.get("pools",{}).get(pool,{}).get("frames",[]):
  label=f.get("label","")
  if f.get("final") or not re.fullmatch(r"\d{2}:\d{2}",label):continue
  h,m=map(int,label.split(":"))
  if h>23 or m>59:continue
  dt=deadline.replace(hour=h,minute=m,second=0,microsecond=0)
  if 0<=(target-dt).total_seconds()<=120:frames[dt].append(f.get("odds",{}))
 if not frames or len(frames[max(frames)])!=1:return {}
 b=POOLS[pool];k,ordered,_=src.BETS[b];out={}
 for key,val in frames[max(frames)][0].items():
  t=tuple(map(int,re.findall(r"[1-9]",str(key))))
  if len(t)==k and len(set(t))==k and isinstance(val,(float,int)) and math.isfinite(val) and val>=1:out[src.key(t,ordered)]=float(val)
 return out
def archive(items):
 byid={v["r"]["rid"]:v for v in items};found={};counts=Counter()
 root=O/"timed";root.mkdir(exist_ok=True)
 for m in sorted({v["r"]["date"][:7] for v in items}):
  if not m.startswith("2026"):continue
  d=root/m;d.mkdir(exist_ok=True)
  proc=subprocess.run(["gh","release","download","path-odds-"+m,"--pattern",m+"-*.json.gz","--dir",str(d),"--skip-existing"],capture_output=True,text=True)
  if proc.returncode:print("ARCHIVE_WARNING",m,proc.stderr[-250:],flush=True)
  for file in d.glob("*.json.gz"):
   with gzip.open(file,"rt") as f:recs=json.load(f)
   for rec in recs.values():
    u=rec.get("official_url") or "";match=re.search(r"/racedetail/(\d{16})/",u)
    if not match or match[1] not in byid:continue
    rid=match[1];r=byid[rid]["r"]
    if rec.get("race_date")!=r["date"] or sorted(rec.get("cars",[]))!=sorted(r["es"]):counts["identity_mismatch"]+=1;continue
    if rid in found:raise ValueError("duplicate archived race "+rid)
    found[rid]={b:quote_book(rec,pool) for pool,b in POOLS.items()}
    counts["matched"]+=1
    for b,book in found[rid].items():counts[b+"_quoted"]+=bool(book)
  print("ARCHIVE",m,dict(counts),flush=True)
 return found,dict(counts)
def final_books(items):
 import urllib.request, hashlib, shutil
 ref="6a7d78e88b344c95c6b39b46caffea5c06819895"
 ids={v["r"]["rid"]:v for v in items};out={};cov=Counter()
 for year in sorted({v["r"]["date"][:4] for v in items}):
  if int(year)>2026:continue
  path=O/("final-odds-"+year+".gz")
  url=f"https://raw.githubusercontent.com/yuhevita-wq/keirin-market-analysis-/{ref}/data/odds_only/odds_{year}.jsonl.gz"
  with urllib.request.urlopen(url,timeout=180) as a,path.open("wb") as b:shutil.copyfileobj(a,b)
  print("FINAL_ODDS_SOURCE",year,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
  with gzip.open(path,"rt") as f:
   for line in f:
    row=json.loads(line);rid=str(row["race_id"])
    if rid not in ids:continue
    if rid in out:raise ValueError("duplicate final odds race")
    cars=sorted(ids[rid]["r"]["es"]);out[rid]={}
    for label,b in (("3連単","3rentan"),("3連複","3renpuku")):
     ordered=src.BETS[b][1];q={}
     for k,v in row["odds"].get(label,{}).items():
      t=tuple(map(int,re.findall(r"[1-9]",k)))
      if len(t)==3 and len(set(t))==3 and set(t)<=set(cars) and isinstance(v,(int,float)) and math.isfinite(v) and v>=1:q[src.key(t,ordered)]=v
     expected=math.perm(len(cars),3) if ordered else math.comb(len(cars),3)
     if len(q)!=expected:cov[b+"_incomplete"]+=1;continue
     out[rid][b]=q;cov[b+"_complete"]+=1
  path.unlink()
 return out,dict(cov)
def describe(items):
 g=defaultdict(Counter)
 for v in items:
  r=v["r"];t=list(map(int,v["orders"][v["y"]]));l=v["line"];c=g[r["group"]]
  c["races"]+=1;c["first_two_same_line"]+=l[t[0]][0]==l[t[1]][0];c["all_three_same_line"]+=len({l[i][0] for i in t})==1
  c["winner_lead"]+=l[t[0]][1]==0 and l[t[0]][2]>1;c["winner_solo"]+=l[t[0]][2]==1;c["winner_follow"]+=l[t[0]][1]>0
 return {k:dict(v) for k,v in g.items()}
def main():
 src.ingest();rs=src.build()
 items=[v for r in rs if (v:=make(r)) is not None]
 print("FINALS",len(rs),"usable_line",len(items),flush=True)
 # Common chronology across groups. 2026 is a historical replay, not new unseen data.
 tr=[v for v in items if v["r"]["date"]<"2025-07-01"];va=[v for v in items if "2025-07-01"<=v["r"]["date"]<"2026-01-01"];te=[v for v in items if v["r"]["date"]>="2026-01-01"]
 if min(map(len,(tr,va,te)))<100:raise RuntimeError("insufficient split")
 dims=items[0]["dims"];models={};valid={}
 for name,d in zip(("card","card_line","card_line_interactions"),dims):
  for reg in (.03,.1,.3):
   k=f"{name}:{reg}";models[k]=fit(tr,d,reg);valid[k]=metrics(va,models[k])
 best=min(valid,key=lambda k:valid[k]["joint_logloss"]);model=models[best];joblib.dump(model,O/"structural_model.joblib")
 # Refit the chosen structure on pre-2026 only. Separate model selection and price audit.
 model=fit(tr+va,len(model[1]),float(best.split(":")[1]));joblib.dump(model,O/"pre2026_model.joblib")
 books,cov=archive(te);finals,final_cov=final_books(te);ledger=[];final_ledger=[];proper=defaultdict(list)
 for v in te:
  r=v["r"];p=pred(v,model);mps=market_probs(v,p)
  proper[r["group"]].append(-math.log(max(p[v["y"]],1e-15)))
  for b,mp in mps.items():
   if b not in r["payouts"]:continue
   book=books.get(r["rid"],{}).get(b,{})
   for t,prob in mp.items():
    fq=finals.get(r["rid"],{}).get(b,{})
    if t in fq:
     final_ledger.append(dict(race=r["rid"],date=r["date"],group=r["group"],market=b,ticket="-".join(map(str,t)),probability=prob,odds=fq[t],expected_gross=prob*fq[t],actual_payout=r["payouts"][b].get(t,0),price_phase="final"))
    if t not in book:continue
    odds=book[t];ledger.append(dict(race=r["rid"],date=r["date"],group=r["group"],market=b,ticket="-".join(map(str,t)),probability=prob,odds=odds,expected_gross=prob*odds,actual_payout=r["payouts"][b].get(t,0)))
 # Descriptive calibration of expected vs realized gross, no purchase optimization on these dates.
 bins=defaultdict(list)
 for x in ledger:
  ev=x["expected_gross"];band="lt_0.5" if ev<.5 else "0.5_0.8" if ev<.8 else "0.8_1" if ev<1 else "1_1.25" if ev<1.25 else "ge_1.25"
  bins[(x["date"][:7],x["market"],band)].append(x)
 desc=[]
 for (month,b,band),xs in sorted(bins.items()):
  desc.append(dict(month=month,market=b,band=band,tickets=len(xs),races=len({x["race"] for x in xs}),mean_expected=float(np.mean([x["expected_gross"] for x in xs])),actual_gross=float(np.mean([x["actual_payout"] for x in xs]))/100))
 with gzip.open(O/"quote_validation.jsonl.gz","wt") as f:
  for x in ledger:f.write(json.dumps(x)+"\n")
 with gzip.open(O/"final_price_diagnostic.jsonl.gz","wt") as f:
  for x in final_ledger:f.write(json.dumps(x)+"\n")
 final_bins=defaultdict(list)
 for x in final_ledger:
  ev=x["expected_gross"];band="lt_0.5" if ev<.5 else "0.5_0.8" if ev<.8 else "0.8_1" if ev<1 else "1_1.25" if ev<1.25 else "ge_1.25"
  final_bins[(x["market"],x["group"],band)].append(x)
 final_desc=[dict(market=b,group=g,band=band,tickets=len(xs),races=len({x["race"] for x in xs}),mean_expected=float(np.mean([x["expected_gross"] for x in xs])),actual_gross=float(np.mean([x["actual_payout"] for x in xs]))/100) for (b,g,band),xs in sorted(final_bins.items())]
 report={"final_odds_coverage":final_cov,"final_price_candidates":len(final_ledger),"final_price_diagnostics":final_desc,"scope":"Finals only; actual archived coverage; no public app change","splits":{"train":len(tr),"validation":len(va),"historical_2026":len(te)},"structure_by_group":{"train":describe(tr),"validation":describe(va),"historical_2026":describe(te)},"validation":valid,"selected":best,"test_joint_logloss":{k:float(np.mean(v)) for k,v in proper.items()},"odds_coverage":cov,"quoted_candidates":len(ledger),"expectation_diagnostics":desc,"limits":["Only archived pre-cutoff T-5 quotes for three markets; no wide/trifecta quote imputation","2026 dates reused in previous experiments; not independent prospective results","No 5% promotion assumed in gross calibration; point credits must be verified separately","No actionable profitability claim; no policy fitted to 2026 outcomes"]}
 (O/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
 print("FINAL_STRUCTURAL_REPORT",json.dumps({k:v for k,v in report.items() if k not in ("expectation_diagnostics","structure_by_group","final_price_diagnostics")}),flush=True)
if __name__=="__main__":main()
