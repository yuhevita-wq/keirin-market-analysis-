"""Frozen V18 policy 196 inference adapter.
Input is the genuine label-free V2/V5 output, with all podium permutations.
No training, no dummy labels, no current-race payout or odds.
V6/V9 feature builders below are exact source copies minus label extraction.
"""
import argparse, math, itertools, json, hashlib, os
from pathlib import Path
import importlib.util
import numpy as np
import joblib

ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
v18=module("v18",ROOT/"finals_calibration_v18/train.py")
v17=v18.v17
v10=v17.v
j=v10.j
v9=module("v9",ROOT/"finals_relevant_v9/learn.py")
v=j.v
entropy=j.entropy
normal=v9.normal
order=v9.order
ticket_moments=v9.ticket_moments
mass_prefix=v9.mass_prefix
CORES=v9.CORES
ADDITIONS=v9.ADDITIONS
POLICY_ID=196
POLICY=("consensus","conditional:0.03","q99")
V17_SHA="76618aeb93fb77bda07cb3b276715ed2be59ba5cb1382b573e9fa62122b8e852"
OLD_POLICY=["core0.25-add0.25",["log0.03_blend","poisson0.99","value"],2]
def digest(p):
 with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def build_v6_live(a,b):
 r=a["r"];es=r["es"];lm=r["lm"];p=a["p"];q=a["q"];k,ordered,_=v.BETS[b]
 cs=sorted({tuple(sorted(t)) for c in a["c"] for t in itertools.combinations(c,2)} if b=="wide" else {v.src.key(c[:k],ordered) for c in a["c"]})
 idx={c:i for i,c in enumerate(cs)};n=len(cs)
 hits=np.asarray([[idx[tuple(sorted(t))] for t in itertools.combinations(c,2)] if b=="wide" else [idx[v.src.key(c[:k],ordered)]] for c in a["c"]],np.int32)
 def marg(z):return np.bincount(hits.ravel(),weights=np.repeat(z,hits.shape[1]),minlength=n)
 p0,p5=marg(p),marg(q)
 assert np.isclose(p0.sum(),hits.shape[1]) and np.isclose(p5.sum(),hits.shape[1])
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
 return {"rid":r["rid"],"date":r["date"],"group":r["group"],"p":p,"q":q,"p0":p0,"p5":p5,"hits":hits,"cs":cs,"n":n,
 "ctx":np.asarray(ctx,float),"X":np.asarray(X,np.float32),"line_keys":np.asarray([keys[k] for k in line_keys]),"car_ix":np.asarray(car_ix,np.int32)}
def build_v9_live(a,b):
 r=build_v6_live(a,b);n=r["n"];q=normal(np.maximum(r["p5"],1e-14));p=normal(np.maximum(r["p0"],1e-14))
 # Features capture prior uncertainty, marginal support, rank disagreement,
 # line and role support and all existing strictly pre-race pair-history blocks.
 rank=np.empty(n);rank[order(q)]=np.arange(n)/max(n-1,1)
 rank0=np.empty(n);rank0[order(p)]=np.arange(n)/max(n-1,1)
 def group_features(g):
  g=np.asarray(g,int);g=g-g.min()
  m=np.bincount(g,weights=q);mp=np.bincount(g,weights=p)
  cnt=np.bincount(g)
  return np.column_stack((m[g],mp[g],q/np.maximum(m[g],1e-15),p/np.maximum(mp[g],1e-15),cnt[g]))
 hist=[ticket_moments(r["hits"],a["q"],a["X"][z],n) for z in ("duel","line","residual","triple")]
 # Support of each candidate's first rider, line signature and role pattern;
 # unordered bets use rider membership, not an invented head.
 rr=a["r"];cars=sorted(rr["es"]);lm=rr["lm"]
 rider=np.eye(len(cars))[r["car_ix"]].sum(axis=1)
 rider_mass=rider.T@q
 member=rider_mass[r["car_ix"]]
 role_keys=[tuple(lm[t][1] for t in c) for c in r["cs"]]
 lut={z:i for i,z in enumerate(sorted(set(role_keys)))}
 role_group=np.asarray([lut[z] for z in role_keys])
 x=np.column_stack((r["X"],np.log(q),np.log(p),rank,rank0,rank-rank0,
  group_features(r["line_keys"]),group_features(role_group),member,*hist)).astype(np.float32)
 r.update(bet=b,q_ticket=q,p_ticket=p,feat=x)
 # Each core is protected. Tail rows never include core tickets.
 r["cores"]=[mass_prefix(q,m) for m in CORES]
 r["tails"]=[np.setdiff1d(np.arange(n),c) for c in r["cores"]]
 return r

def clean_v5(a):
 # Allowlist: only pre-race information, including V5 feature arrays.
 r=a["r"]
 return {"r":{k:r[k] for k in ("rid","date","group","es","lm")},
  **{k:a[k] for k in ("p","q","c","pat")},
  "X":{k:a["X"][k] for k in ("role","duel","line","residual","triple")}}

def load_assets(base="."):
 b=Path(base);paths={k:b/p for k,p in {
  "v9":"v9/3rentan/models.joblib","v10":"v10/3rentan/models.joblib",
  "v17":"v17/model.joblib","v18":"v18/model.joblib"}.items()}
 hashes={k:digest(p) for k,p in paths.items()}
 assert hashes["v17"]==V17_SHA,"V17 model hash mismatch"
 assets={k:joblib.load(p) for k,p in paths.items()}
 assets["hashes"]=hashes
 assert tuple(v18.specs()[POLICY_ID])==POLICY
 z=assets["v18"];assert z["meta"]["v17_sha256"]==hashes["v17"]
 assert z["meta"]["original_policy"]==OLD_POLICY
 assert assets["v17"]["original_policy"]==OLD_POLICY
 rec=[x for x in z["frontier"] if x["id"]==POLICY_ID]
 assert len(rec)==1 and tuple(rec[0]["spec"])==POLICY
 assert assets["v10"]["frozen"]["selected"]["policy"]==OLD_POLICY if "frozen" in assets["v10"] else True
 return assets

def v10_live(a,assets):
 a=clean_v5(a)
 cars=sorted(a["r"]["es"]);n=len(cars)
 assert len(a["c"])==n*(n-1)*(n-2)
 assert set(map(tuple,a["c"]))==set(itertools.permutations(cars,3))
 assert np.isclose(np.sum(a["p"]),1) and np.isclose(np.sum(a["q"]),1)
 r=build_v9_live(a,"3rentan")
 z=assets["v9"];rec=z["selected"];q=r["q_ticket"]
 if rec["model"]!="baseline":
  pp=v9.predict([r],(*z["preprocessor"],z["coefficients"]))
  q=v9.merge_prob(r,pp[rec["model"]][0],rec["alpha"])
 r["q9"]=q;r["pools"]={}
 for ci,cm in enumerate(CORES):
  core=r["cores"][ci];tail=r["tails"][ci]
  for am in ADDITIONS:
   added=tail[mass_prefix(q[tail],am)] if len(tail) else np.asarray([],int)
   r["pools"][f"core{cm}-add{am}"]=np.r_[core,added]
 v10.features(r)
 v10.predictions([r],assets["v10"]["model"])
 return r

def predict_from_v10(r,assets):
 # V17/V18 features consume only pre-race arrays, not outcome fields.
 r={k:x for k,x in r.items() if k not in ("y","pay","true","target","favorite_lost")}
 inp=v17.make_input(r,OLD_POLICY)
 assert inp["X"].shape[1]==190
 pred17=v17.predict(inp,assets["v17"]["model"])
 x=v18.calibration_input(inp,pred17)
 assert x["X"].shape[1]==265
 p,g,d=v18.predict(x,assets["v18"]["model"])
 factor=p[POLICY[1]]*g["learned:q99"];direct=d["learned:q99"]
 gross,prob=v18.value((p,g,d),POLICY)
 assert np.array_equal(gross,np.minimum(factor,direct))
 ids,forced=v17.select(gross)
 selected=set(map(int,ids))
 return {"race_id":r["rid"],"model":"V18-196","policy":list(POLICY),
  "model_hashes":assets["hashes"],"tickets":[list(r["cs"][i]) for i in ids],
  "point_count":len(ids),"stake_yen":100*len(ids),"forced_minimum":int(forced),
  "probability_mass":float(prob[ids].sum()),
  "candidates":[{"ticket":list(t),"selected":i in selected,"probability":float(prob[i]),
  "factor_gross_yen":float(100*factor[i]),"direct_gross_yen":float(100*direct[i]),
  "consensus_gross_yen":float(100*gross[i]),"marginal_net_yen":float(100*(gross[i]-v17.NET_COST))}
  for i,t in enumerate(r["cs"])]}

def predict(a,assets):return predict_from_v10(v10_live(a,assets),assets)

def parity(base="."):
 # This test reads historical labels ONLY to compare AFTER inference.
 # Nothing in live predict() sees target result or payout.
 assets=load_assets(base)
 fs,manifest=j.load();h=fs[3]
 expected=json.loads((Path(base)/"v18/holdout_policy196.json").read_text())
 exp={x["rid"]:x for x in expected}
 assert len(h)==len(exp)==324
 rows=[];diff=[];stake=pay=hits=0
 for a in h:
  out=predict(clean_v5(a),assets);rid=out["race_id"];old=exp[rid]
  new=set(map(tuple,out["tickets"]));want=set(map(tuple,old["tickets"]))
  paid=a["r"]["paid"]["3rentan"];y=sum(paid.get(t,0) for t in new)
  k=len(new);hit=bool(y);stake+=100*k;pay+=y;hits+=hit
  if new!=want or k!=old["k"] or hit!=old["hit"] or not np.isclose(y,old["payout"]):
   diff.append({"rid":rid,"actual":out["tickets"],"expected":old["tickets"],"actual_payout":y})
  rows.append({"rid":rid,"tickets":out["tickets"],"k":k,"hit":hit,"payout":y,
   "probability_mass":out["probability_mass"],"forced":out["forced_minimum"]})
 profit=pay-.95*stake
 report={"policy":POLICY_ID,"spec":POLICY,"races":len(h),"matching":len(h)-len(diff),
  "stake":stake,"payout":pay,"hits":hits,"profit_with_rebate":profit,
  "roi_with_rebate":100*(1+profit/stake),"hashes":assets["hashes"],"differences":diff,
  "input_scope":"frozen V2/V5 fixture -> label-free V6/V9/V10/V17/V18; no live data acquisition tested"}
 v17.dump(Path("parity_output/parity.json"),report);v17.dump(Path("parity_output/rows.json"),rows)
 print("PARITY",v17.json_text(report),flush=True)
 assert not diff and stake==258300 and hits==41 and abs(profit-108845)<1e-6
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--parity",action="store_true");p.add_argument("--base",default=".");args=p.parse_args()
 if args.parity:parity(args.base)
