"""Frozen V20 pruning only, uniform stake. Reuse verified V18 live V2/V5 adapter.
No fitting or V21 allocation model. The composition artifact was serialized by
V21 after exact reproduction of V20 v18_head_context tickets on 324 races.
"""
import argparse, json, importlib.util
from pathlib import Path
import numpy as np
import joblib
ROOT=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location("work_v18",ROOT/"finals_work_v18/infer.py")
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
v18=old.v18;v17=old.v17
POLICY=("consensus","conditional:0.03","q99")
DROP=tuple(range(228,235))+tuple(range(256,265))
KEEP=[i for i in range(265) if i not in DROP]
GK=tuple("q99:"+str(r) for r in v17.REGS)+("tree:q99:7","tree:q99:15")
DK=tuple("direct:q99:"+str(r) for r in v17.REGS)+("tree:q99:7","tree:q99:15")
HASHES={
 "v9":"d0327cb63e97a16aaf3b1f33980e5be0a2cfa0bd0677fe89ed40baa28e861592",
 "v10":"b999231a8297433a11edd0aa24137434383c902e087d8bed37c3ad0f0fd26a76",
 "v17":"76618aeb93fb77bda07cb3b276715ed2be59ba5cb1382b573e9fa62122b8e852",
 "composition":"f91b9137a355368197bc9992ebe427b3dd1ee3c9f8078e95fec69eebd9547920"}
def load_assets(base="."):
 b=Path(base)
 paths={"v9":b/"v9/3rentan/models.joblib","v10":b/"v10/3rentan/models.joblib",
 "v17":b/"v17/model.joblib","composition":b/"v21/composition_model.joblib"}
 hashes={k:old.digest(p) for k,p in paths.items()}
 assert hashes==HASHES,("Model asset identity mismatch",hashes)
 a={k:joblib.load(p) for k,p in paths.items()};a["hashes"]=hashes
 z=a["composition"]
 assert tuple(z["drop"])==DROP and list(z["keep"])==KEEP and len(KEEP)==249
 assert tuple(z["policy"])==POLICY and tuple(z["direct_keys"])==DK and tuple(z["payout_keys"])==GK
 assert z["upstream"]["v17_sha256"]==hashes["v17"]
 assert a["v17"]["original_policy"]==old.OLD_POLICY
 assert json.loads(json.dumps(a["v10"]["frozen"]["selected"]["policy"]))==old.OLD_POLICY
 return a
def predict_from_v10(r,assets,unit_yen=100):
 if not isinstance(unit_yen,int) or isinstance(unit_yen,bool) or unit_yen<100 or unit_yen%100:raise ValueError("uniform stake must be a positive 100-yen multiple")
 r={k:x for k,x in r.items() if k not in ("y","pay","true","target","favorite_lost")}
 inp=v17.make_input(r,old.OLD_POLICY);assert inp["X"].shape[1]==190
 x=v18.calibration_input(inp,v17.predict(inp,assets["v17"]["model"]));assert x["X"].shape[1]==265
 X=x["X"][:,KEEP];GX,GP=v18.group_features(X,x["p"],x["groups"])
 assert X.shape[1]==249 and np.allclose(GP,x["GP"])
 x={**x,"X":X,"GX":GX,"GP":GP}
 p,g,d=v18.predict(x,assets["composition"]["model"])
 prob=p["conditional:0.03"];payout=g["learned:q99"]
 assert np.allclose(payout,np.median(np.stack([g[k] for k in GK]),axis=0))
 factor=prob*payout;direct=np.median(np.stack([d[k] for k in DK]),axis=0)
 gross=np.minimum(factor,direct)
 ids,forced=v17.select(gross);chosen=set(map(int,ids))
 return {"race_id":r["rid"],"model":"V20-head-context-uniform","policy":list(POLICY),
 "model_hashes":assets["hashes"],"tickets":[list(r["cs"][i]) for i in ids],
 "point_count":len(ids),"stake_yen":unit_yen*len(ids),"unit_yen":unit_yen,
 "stakes_yen":[unit_yen]*len(ids),"forced_minimum":int(forced),"probability_mass":float(prob[ids].sum()),
 "candidates":[{"ticket":list(t),"selected":i in chosen,"probability":float(prob[i]),
 "estimated_payout_per_100_yen":float(100*payout[i]),"factor_gross_yen":float(100*factor[i]),
 "direct_gross_yen":float(100*direct[i]),"consensus_gross_yen":float(100*gross[i]),
 "marginal_net_yen":float(100*(gross[i]-v17.NET_COST))} for i,t in enumerate(r["cs"])]}
def predict(a,assets,unit_yen=100):return predict_from_v10(old.v10_live(a,assets),assets,unit_yen)
def parity(base="."):
 assets=load_assets(base);fs,_=old.j.load();h=fs[3]
 expected=json.loads((Path(base)/"v20_expected/refit_v18_head_context_rows.json").read_text())
 exp={x["rid"]:x for x in expected};assert len(h)==len(exp)==324
 rows=[];diff=[];stake=pay=hits=0
 for a in h:
  out=predict(old.clean_v5(a),assets);rid=out["race_id"];want=exp[rid]
  # Outcome access strictly after the result-free inference.
  paid=a["r"]["paid"]["3rentan"];tickets=out["tickets"];y=sum(paid.get(tuple(t),0) for t in tickets)
  k=len(tickets);hit=bool(y);stake+=out["stake_yen"];pay+=y;hits+=hit
  if tickets!=want["tickets"] or k!=want["k"] or hit!=want["hit"] or not np.isclose(y,want["payout"]):
   diff.append({"rid":rid,"actual":tickets,"expected":want["tickets"],"payout":y})
  assert out["stakes_yen"]==[100]*k and out["stake_yen"]==100*k
  rows.append({"rid":rid,"tickets":tickets,"k":k,"stakes_yen":out["stakes_yen"],"payout":y,"hit":hit,"profit":y-95*k})
 profit=pay-.95*stake
 report={"races":324,"matching":324-len(diff),"stake":stake,"payout":pay,"hits":hits,"profit_with_rebate":profit,
 "roi_with_rebate":100*(1+profit/stake),"hashes":assets["hashes"],"differences":diff,
 "input_scope":"Frozen V2/V5 fixture through live label-free V6/V9/V10/V17/V20; does not test live fetch or V2/V5 recreation."}
 v17.dump(Path("parity_output/parity.json"),report);v17.dump(Path("parity_output/rows.json"),rows)
 print("V20_WORK_PARITY",v17.json_text(report),flush=True)
 assert not diff and stake==208500 and hits==40 and abs(profit-171615)<1e-6
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--parity",action="store_true");p.add_argument("--base",default=".");a=p.parse_args()
 if a.parity:parity(a.base)
