"""Decisive finals research, V2.
Aim: estimate P(1st,2nd,3rd | archived pre-race card and lineup).
No odds or payoff features in training. Nested historical expanding folds select
structure by proper joint log loss; 2026 is a frozen retrospective audit.
Only afterwards compare predicted vs realised returns at observed prices.
No change to any published app. Missing prices remain missing.
"""
import sys,os,io,csv,json,gzip,math,re,itertools,hashlib,subprocess,urllib.request,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
import joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"finals_only_20261203"))
import train as src
O=Path("finals_v2_output");O.mkdir(exist_ok=True)
REPO="yuhevita-wq/keirin-market-analysis-"
REF="6a7d78e88b344c95c6b39b46caffea5c06819895"
RAW=f"https://raw.githubusercontent.com/{REPO}/{REF}/"
FOLD_BOUNDARIES=[("2024-01-01","2024-07-01"),("2024-07-01","2025-01-01"),("2025-01-01","2025-07-01"),("2025-07-01","2026-01-01")]
GROUPS=("F1_S","F1_A12","F2_A12","F2_A3","G3","G1","G2","G1G2")
FIELDS=("score","age","term","gear","s_count","b_count","nige_count","makuri_count","sashi_count","mark_count","first_count","second_count","third_count","outside_count","win_rate","top2_rate","top3_rate")
BETS={"wide":(2,False),"2shatan":(2,True),"2shafuku":(2,False),"3renpuku":(3,False),"3rentan":(3,True)}
COVER=Counter()
def fetch(url,path):
 with urllib.request.urlopen(url,timeout=180) as a,path.open("wb") as b:shutil.copyfileobj(a,b)
 return hashlib.sha256(path.read_bytes()).hexdigest()
def old_sources():
 # Only sources with all four tables are eligible. No synthetic missing results.
 tree=json.loads(urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/git/trees/{REF}?recursive=1",timeout=90).read())
 if tree.get("truncated"):raise RuntimeError("incomplete source manifest")
 by=defaultdict(set)
 for x in tree["tree"]:
  p=x["path"]
  if re.match(r"data/(?:a_class_12|a3_challenge)/202[34]_\d+_\d+/|data/202[34]/s_class_f1_all_parts/202[34]_q\d/",p):
   by[str(Path(p).parent)].add(Path(p).name)
 needed={"races.csv","entries.csv","results.csv","payouts.csv"}
 eligible=[d for d,n in sorted(by.items()) if needed<=n]
 skipped=[d for d,n in sorted(by.items()) if not needed<=n]
 if not eligible:raise RuntimeError("no older archive tables")
 def one(d):
  dest=O/"old"/d.replace("/","_");dest.mkdir(parents=True,exist_ok=True);dig={}
  for f in sorted(needed):dig[f]=fetch(RAW+d+"/"+f,dest/f)
  def rows(name):
   with (dest/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:yield from csv.DictReader(f)
  # Select finals separately from pre-race tables. Exact grade from each row.
  chosen={}
  for r in rows("races"):
   grade=src.norm(r.get("meeting_grade")).upper()
   g=src.group(r,grade) if grade in ("F1","F2") else None
   if g:
    rid=str(r["race_id"])
    if rid in chosen:raise ValueError("duplicate in "+d)
    chosen[rid]={"r":r,"group":g,"entries":[],"results":[],"payouts":[]}
  for n in ("entries","results","payouts"):
   for r in rows(n):
    rid=str(r["race_id"])
    if rid in chosen:chosen[rid][n].append(r)
  shutil.rmtree(dest)
  return d,chosen,dig
 with ThreadPoolExecutor(max_workers=4) as pool:
  for d,chosen,dig in pool.map(one,eligible):
   for rid,r in chosen.items():
    if rid in src.DATA:raise ValueError("duplicate across archives "+rid)
    src.DATA[rid]=r
   src.AUDIT["sources"].append({"source":d,"sha256":dig,"finals":len(chosen)})
   print("OLDER_SOURCE",d,len(chosen),flush=True)
 src.AUDIT["older_missing_tables"]=skipped
def prep(r):
 cars=sorted(r["es"])
 if len(cars)<5:return None
 lines=[tuple(map(int,re.findall(r"[1-9]",s))) for s in src.norm(r["r"].get("predicted_line_formation")).split("/")]
 lines=[l for l in lines if l]
 if sorted(c for l in lines for c in l)!=cars:return None
 actual=list(r["payouts"].get("3rentan",{}))
 if len(actual)!=1:return None
 # Ensure confirmed normal result and no conflicting recorded return.
 if len(set(actual[0]))!=3:return None
 n=len(cars);idx={c:i for i,c in enumerate(cars)};truth=tuple(idx[c] for c in actual[0])
 a=np.array([[src.num(r["es"][c].get(f)) for f in FIELDS] for c in cars]);valid=np.isfinite(a)
 med=np.array([np.median(a[valid[:,j],j]) if valid[:,j].any() else 0 for j in range(a.shape[1])])
 a=np.where(valid,a,med);z=(a-a.mean(0))/np.maximum(a.std(0),1e-5)
 styles=np.array([[src.norm(r["es"][c].get("style"))==s for s in ("逃","両","追")] for c in cars],float)
 cls=np.array([[src.norm(r["es"][c].get("class"))==s for s in ("SS","S1","S2","A1","A2","A3")] for c in cars],float)
 card=np.c_[z,valid,styles,cls,np.array(cars)/9]
 loc={idx[c]:(i,j,len(l),tuple(idx[t] for t in l)) for i,l in enumerate(lines) for j,c in enumerate(l)}
 # Position/line strength relative to other lines, not merely individual scores.
 strength={i:float(sum(z[t,0] for t in l)) for i,j,nl,l in loc.values()}
 ls=[]
 for c in range(n):
  i,j,nl,l=loc[c];lead=l[0];others=[v for k,v in strength.items() if k!=i]
  ls.append([j==0,j==1,j>=2,nl==1,nl,j,strength[i],z[lead,0],z[lead,5],max(z[t,0] for t in l),np.mean(z[list(l),14]),strength[i]-max(others,default=strength[i]),sum(z[t,0]>0 for t in l)])
 line=np.asarray(ls,float)
 context=np.array([n/9,len(lines)/5,max(map(len,lines))/5,*[r["group"]==g for g in GROUPS]],float)
 return dict(r=r,cars=cars,truth=truth,card=card,line=line,loc=loc,context=context,z=z,n=n)
def design(v,history,candidates,mode):
 # candidate and the already assigned top finishers; history is NEVER a result
 # input at inference: every hypothetical prefix is enumerated.
 c=np.asarray(candidates,int);n=len(c);card=v["card"];line=v["line"];z=v["z"];loc=v["loc"]
 blocks=[card[c]]
 for h in history:blocks.extend([card[c]-card[h],np.repeat(card[h][None,:],n,axis=0)])
 if mode!="card":
  blocks.append(line[c])
  for h in history:
   rel=np.asarray([[loc[t][0]==loc[h][0],loc[t][0]==loc[h][0] and loc[t][1]>loc[h][1],loc[t][0]==loc[h][0] and abs(loc[t][1]-loc[h][1])==1,loc[t][1]-loc[h][1],loc[t][2]-loc[h][2]] for t in c],float)
   blocks.extend([rel,line[c]-line[h]])
 if mode=="context":
  compact=np.c_[z[c][:,[0,5,14,16]],line[c][:,[0,1,3,6,11]]]
  blocks.append((compact[:,:,None]*v["context"][None,None,:]).reshape(n,-1))
 return np.asarray(np.concatenate(blocks,axis=1),np.float32)
def samples(items,stage,mode):
 mats=[];ys=[];lens=[]
 for v in items:
  prefix=v["truth"][:stage];cs=[c for c in range(v["n"]) if c not in prefix]
  mats.append(design(v,prefix,cs,mode));lens.append(len(cs));ys.extend([c==v["truth"][stage] for c in cs])
 return np.concatenate(mats),np.asarray(ys,int),np.asarray(lens)
def fit(items,spec):
 mode,kind,pen=spec;out=[]
 for stage in range(3):
  X,y,lens=samples(items,stage,mode)
  if kind=="conditional":
   scale=StandardScaler().fit(X);X=scale.transform(X).astype(np.float64)
   starts=np.r_[0,np.cumsum(lens)[:-1]];truth=np.flatnonzero(y);nr=len(lens)
   assert len(truth)==nr
   def loss(w):
    s=X@w;m=np.maximum.reduceat(s,starts);e=np.exp(s-np.repeat(m,lens));z=np.add.reduceat(e,starts);p=e/np.repeat(z,lens)
    l=np.mean(m+np.log(z)-s[truth])+pen*(w@w)/2;p[truth]-=1
    return l,X.T@p/nr+pen*w
   opt=minimize(loss,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":180,"ftol":1e-9})
   if not np.isfinite(opt.fun):raise RuntimeError("nonfinite model")
   out.append((kind,scale,opt.x))
   print("FIT_STAGE",mode,kind,pen,stage+1,len(items),opt.nit,opt.success,flush=True)
  else:
   model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15 if pen==1 else 31,min_samples_leaf=35,l2_regularization=8,learning_rate=.05,random_state=17,early_stopping=False)
   model.fit(X,y,sample_weight=np.repeat(1/lens,lens)*np.mean(lens));out.append((kind,model,None))
   print("FIT_STAGE",mode,kind,pen,stage+1,len(items),model.n_iter_,flush=True)
 return out
def soft(v,m,mode,prefixes):
 mats=[];choices=[]
 for pre in prefixes:
  cs=[c for c in range(v["n"]) if c not in pre];choices.append(cs);mats.append(design(v,pre,cs,mode))
 X=np.concatenate(mats);kind,mod,w=m
 if kind=="conditional":s=mod.transform(X)@w
 else:
  p=np.clip(mod.predict_proba(X)[:,1],1e-7,1-1e-7);s=np.log(p/(1-p))
 out=[];offset=0
 for cs in choices:
  z=s[offset:offset+len(cs)];out.append(list(zip(cs,np.exp(z-logsumexp(z)))));offset+=len(cs)
 return out
def predict(v,spec,models):
 mode=spec[0];first=soft(v,models[0],mode,[()])[0]
 pp=[(a,) for a,p in first];seconds=soft(v,models[1],mode,pp)
 pref=[];mass=[]
 for (a,p),ss in zip(first,seconds):
  for b,q in ss:pref.append((a,b));mass.append(p*q)
 thirds=soft(v,models[2],mode,pref)
 orders=[];probs=[]
 for (a,b),p,ts in zip(pref,mass,thirds):
  for c,q in ts:orders.append((a,b,c));probs.append(p*q)
 p=np.asarray(probs);orders=np.asarray(orders)
 assert abs(p.sum()-1)<1e-8
 return orders,p
def metrics(items,spec,models,books=None):
 acc=np.zeros(3);nll=np.zeros(3);by=defaultdict(list);market_nll=[];bins=defaultdict(lambda:[0,0.,0.])
 for v in items:
  o,p=predict(v,spec,models);t=v["truth"];vals=[]
  for j in (1,2,3):
   q=defaultdict(float)
   for a,w in zip(o,p):q[tuple(a[:j])]+=float(w)
   pr=q[t[:j]];loss=-math.log(max(pr,1e-15));nll[j-1]+=loss;vals.append(loss)
   acc[j-1]+=max(q,key=q.get)==t[:j]
  by[v["r"]["group"]].append(vals)
  if books:
   prices=books.get(v["r"]["rid"],{}).get("3rentan",{})
   if prices:
    win=tuple(v["cars"][i] for i in t);market_nll.append(-math.log((1/prices[win])/sum(1/u for u in prices.values())))
    for order,prob in zip(o,p):
     k=tuple(v["cars"][int(i)] for i in order);ev=prob*prices[k];paid=v["r"]["payouts"]["3rentan"].get(k,0)/100
     band="lt50" if ev<.5 else "50_80" if ev<.8 else "80_100" if ev<1 else "100_125" if ev<1.25 else "ge125"
     b=bins[band];b[0]+=1;b[1]+=float(ev);b[2]+=paid
 return dict(races=len(items),nll=(nll/len(items)).tolist(),accuracy=(acc/len(items)).tolist(),by_group={g:{"races":len(a),"nll":np.mean(a,axis=0).tolist()} for g,a in by.items()},final_market_races=len(market_nll),final_market_nll=float(np.mean(market_nll)) if market_nll else None,final_price_diagnostics={k:{"tickets":a[0],"expected_gross":a[1]/a[0],"realized_gross":a[2]/a[0]} for k,a in bins.items()})
def expand_market(v,orders,p):
 out={b:defaultdict(float) for b in BETS}
 for a,w in zip(orders,p):
  t=tuple(v["cars"][int(i)] for i in a)
  for b,(n,ordered) in BETS.items():
   for q in (itertools.combinations(t,2) if b=="wide" else [t[:n]]):
    out[b][src.key(q,ordered)]+=float(w)
 for b,z in out.items():assert abs(sum(z.values())-(3 if b=="wide" else 1))<1e-7
 return out
def final_books(ids,years):
 result={};coverage=Counter()
 for y in sorted(years):
  p=O/f"odds_{y}.gz";digest=fetch(RAW+f"data/odds_only/odds_{y}.jsonl.gz",p)
  print("FINAL_ODDS_ARCHIVE",y,digest,flush=True)
  with gzip.open(p,"rt") as f:
   for s in f:
    r=json.loads(s);rid=str(r["race_id"])
    if rid not in ids:continue
    if rid in result:raise ValueError("duplicate market record")
    cars=ids[rid]["cars"];result[rid]={}
    for label,b in (("3連単","3rentan"),("3連複","3renpuku")):
     q={}
     for k,v in r["odds"].get(label,{}).items():
      t=tuple(map(int,re.findall(r"[1-9]",k)))
      if len(t)==3 and len(set(t))==3 and set(t)<=set(cars) and isinstance(v,(int,float)) and math.isfinite(v) and v>=1:q[src.key(t,BETS[b][1])]=float(v)
     if len(q)!=(math.perm(len(cars),3) if b=="3rentan" else math.comb(len(cars),3)):coverage[b+"_incomplete"]+=1;continue
     result[rid][b]=q;coverage[b+"_complete"]+=1
  p.unlink()
 return result,dict(coverage)
def timed_books(items):
 from datetime import datetime,timedelta
 manifest=json.loads(Path(__file__).with_name("timed_manifest.json").read_text())
 ids={v["r"]["rid"]:v for v in items};days={v["r"]["date"] for v in items};out={};coverage=Counter()
 assets=[a for a in manifest if a["name"][:10] in days];coverage["archive_days_matching_final_dates"]=len(assets)
 for asset in assets:
  proc=subprocess.run(["gh","api",f"repos/{REPO}/releases/assets/{asset['id']}","-H","Accept: application/octet-stream"],capture_output=True,timeout=90)
  if proc.returncode or not proc.stdout.startswith(b"\x1f\x8b"):
   coverage["asset_access_failed"]+=1
   if coverage["assets_verified"]==0 and coverage["asset_access_failed"]>=3:
    coverage["asset_access_blocked"]=1;break
   continue
  blob=proc.stdout;digest=hashlib.sha256(blob).hexdigest()
  if len(blob)!=asset["size"] or (asset.get("sha256") and asset["sha256"]!="sha256:"+digest):
   coverage["asset_integrity_failed"]+=1;continue
  coverage["assets_verified"]+=1
  for rec in json.loads(gzip.decompress(blob)).values():
   match=re.search(r"/racedetail/(\d{16})/",rec.get("official_url") or "")
   if not match or match[1] not in ids:continue
   rid=match[1];v=ids[rid]
   if rec.get("race_date")!=v["r"]["date"] or sorted(rec.get("cars",[]))!=v["cars"]:
    coverage["race_identity_mismatch"]+=1;continue
   if rid in out:raise ValueError("duplicate timed quote race")
   off=rec.get("official",{});d=off.get("deadline")
   if not d:continue
   deadline=datetime.fromisoformat(d)
   if deadline.tzinfo is None:continue
   target=deadline-timedelta(minutes=5);out[rid]={};coverage["race_matched"]+=1
   for pool,b in (("umatan","2shatan"),("umaren","2shafuku"),("trio","3renpuku")):
    frames=defaultdict(list)
    for frame in rec.get("pools",{}).get(pool,{}).get("frames",[]):
     label=frame.get("label","")
     if frame.get("final") or not re.fullmatch(r"\d{2}:\d{2}",label):continue
     h,m=map(int,label.split(":"))
     if h>23 or m>59:continue
     dt=deadline.replace(hour=h,minute=m,second=0,microsecond=0)
     if 0<=(target-dt).total_seconds()<=120:frames[dt].append(frame.get("odds",{}))
    if not frames or len(frames[max(frames)])!=1:continue
    q={};n,ordered=BETS[b]
    for k,odds in frames[max(frames)][0].items():
     t=tuple(map(int,re.findall(r"[1-9]",str(k))))
     if len(t)==n and len(set(t))==n and set(t)<=set(v["cars"]) and isinstance(odds,(float,int)) and math.isfinite(odds) and odds>=1:q[src.key(t,ordered)]=float(odds)
    if q:out[rid][b]=q;coverage[b+"_quoted_races"]+=1
  if coverage["assets_verified"]%20==0:print("TIMED_COVERAGE",dict(coverage),flush=True)
 print("TIMED_FINAL",dict(coverage),flush=True)
 return out,dict(coverage)
def market_audit(items,spec,models,books,timed):
 # Audit all candidates, not select a threshold or a betting portfolio.
 # Final-price estimates are not actionable pre-deadline prices.
 rows=[];agg=defaultdict(lambda:[0,0,0.,0.,0.]);market_comparison=defaultdict(list)
 for v in items:
  r=v["r"];o,p=predict(v,spec,models);mp=expand_market(v,o,p)
  for b,q in mp.items():
   if b not in r["payouts"]:continue
   prices=books.get(r["rid"],{}).get(b,{})
   live=timed.get(r["rid"],{}).get(b,{})
   if prices and b in ("3rentan","3renpuku"):
    winners=list(r["payouts"][b]);winner=winners[0];inv=sum(1/o for o in prices.values());market_comparison[(b,r["group"])].append((-math.log(max(q[winner],1e-15)),-math.log((1/prices[winner])/inv)))
   for t,prob in q.items():
    paid=r["payouts"][b].get(t,0);odds=prices.get(t)
    rows.append(dict(race=r["rid"],date=r["date"],group=r["group"],market=b,key="-".join(map(str,t)),p=prob,final_odds=odds,timed_odds=live.get(t),actual_yen=paid))
    for phase,quote in (("final",odds),("T5",live.get(t))):
     if quote is None:continue
     ev=prob*quote;band="lt50" if ev<.5 else "50_80" if ev<.8 else "80_100" if ev<1 else "100_125" if ev<1.25 else "ge125"
     a=agg[(phase,b,band)];a[0]+=1;a[1]+=paid>0;a[2]+=ev;a[3]+=paid/100;a[4]+=prob
 with gzip.open(O/"all_market_predictions.jsonl.gz","wt") as f:
  for row in rows:f.write(json.dumps(row)+"\n")
 return {"price_diagnostics":[dict(phase=phase,market=b,band=band,tickets=a[0],hits=a[1],mean_expected=a[2]/a[0],realised_gross=a[3]/a[0],mean_probability=a[4]/a[0],rebate_sensitivity=0 if b=="wide" else .05) for (phase,b,band),a in sorted(agg.items())],"final_market_comparison":[dict(market=b,group=g,races=len(a),model_nll=float(np.mean(a,axis=0)[0]),market_nll=float(np.mean(a,axis=0)[1])) for (b,g),a in sorted(market_comparison.items())]}
def main():
 src.ingest();old_sources()
 races=src.build();items=[v for r in races if (v:=prep(r)) is not None]
 items.sort(key=lambda v:(v["r"]["date"],v["r"]["rid"]))
 test=[v for v in items if v["r"]["date"]>="2026-01-01"]
 past=[v for v in items if v["r"]["date"]<"2026-01-01"]
 print("DATASET",len(races),len(items),dict(Counter(v["r"]["date"][:4] for v in items)),flush=True)
 (O/"data_audit.json").write_text(json.dumps({"source_audit":src.AUDIT,"usable":len(items),"excluded_no_verified_line_or_order":len(races)-len(items),"year_group":dict(Counter(v["r"]["date"][:4]+"|"+v["r"]["group"] for v in items))},ensure_ascii=False,indent=2))
 if len(past)<2000 or len(test)<400:raise RuntimeError("insufficient expanded finals coverage")
 # Ordered development sequence: remove the effect of lines, add them, test
 # contextual interactions, then nonlinear structure. Not elapsed-time padding.
 specs=[(m,"conditional",p) for m in ("card","line","context") for p in (.03,.1,.3)]+[(m,"tree",p) for m in ("card","line","context") for p in (1,2)]
 report={"aim":"joint ordered podium, learn line contribution, separate market price diagnostics","folds":[],"specs":[list(s) for s in specs]}
 all_scores=defaultdict(list)
 dev_books,dev_cov=final_books({v["r"]["rid"]:v for v in past if v["r"]["date"]>="2024-01-01"},{"2024","2025"})
 report["development_final_odds_coverage"]=dev_cov
 for start,end in FOLD_BOUNDARIES:
  tr=[v for v in past if v["r"]["date"]<start];va=[v for v in past if start<=v["r"]["date"]<end]
  if min(len(tr),len(va))<100:raise RuntimeError("insufficient fold "+start)
  fold={"train":len(tr),"validation":len(va),"start":start,"end":end,"scores":{}}
  for s in specs:
   k="|".join(map(str,s));m=fit(tr,s);met=metrics(va,s,m,dev_books);fold["scores"][k]=met;all_scores[k].append((len(va),met["nll"][2]));print("FOLD",start,k,json.dumps(met),flush=True)
  report["folds"].append(fold);(O/"development.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
 weighted={k:sum(n*l for n,l in z)/sum(n for n,l in z) for k,z in all_scores.items()}
 chosen=min(specs,key=lambda s:weighted["|".join(map(str,s))])
 # Comparison on 2026 happens only after the configuration is frozen.
 card=min([s for s in specs if s[0]=="card"],key=lambda s:weighted["|".join(map(str,s))])
 report["development_weighted_joint_nll"]=weighted;report["selected"]=list(chosen);report["card_baseline"]=list(card)
 model=fit(past,chosen);baseline=fit(past,card)
 joblib.dump({"spec":chosen,"models":model},O/"finals_model.joblib")
 report["historical_2026"]={"selected":metrics(test,chosen,model),"card_only":metrics(test,card,baseline)}
 books,cov=final_books({v["r"]["rid"]:v for v in test},{v["r"]["date"][:4] for v in test})
 timed,timed_cov=timed_books(test);report["timed_odds_coverage"]=timed_cov
 report["final_odds_coverage"]=cov;report["market_diagnostics"]=market_audit(test,chosen,model,books,timed)
 report["status"]="partial_price_validation_no_timed_3rentan_odds"
 report["timed_archive_status"]="available_partial" if timed else "BLOCKED_NO_VERIFIED_TIMED_QUOTES"
 report["limitations"]=["Archived cards obtained retrospectively; original pre-deadline state not certified","2026 repeatedly inspected in earlier research, not independent prospective test","Wide and 2-car markets get model probabilities, no fabricated price","Point rebate shown only as separate sensitivity, not verified historical cash","No profit policy fit or claim of profitable future bets"]
 (O/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
 print("FINAL_V2",json.dumps({k:v for k,v in report.items() if k!="folds"},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
