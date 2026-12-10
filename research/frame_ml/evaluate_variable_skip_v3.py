"""V3 corrected: variable-length learned prediction sets, then independent skip audit.
All candidates remain in V2. No odds, no fixed ticket count, no real wagers.
A historical expected-return policy learns from V2's out-of-training validation predictions.
Test period is reused for comparison, not an independent confirmation.
"""
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import train_v2 as v2
import train_v1 as v1

OUT=Path("research/frame_ml/output_v3_variable")
OUT.mkdir(parents=True,exist_ok=True)
def design(p):
    # Every nonempty prefix is available, from one ticket to the whole market.
    # No frame identity, singleton flag, results or payouts in decision features.
    order=np.argsort(-p,axis=1,kind="stable")
    q=np.take_along_axis(p,order,axis=1)
    n,m=q.shape
    ks=np.broadcast_to(np.arange(1,m+1,dtype=float),(n,m))
    cumulative=np.cumsum(q,axis=1)
    entropy=-np.sum(q*np.log(np.maximum(q,1e-12)),axis=1)
    b=lambda x:np.broadcast_to(np.asarray(x)[:,None],(n,m))
    tail=np.concatenate([q[:,1:],np.zeros((n,1))],axis=1)
    x=np.stack([ks,ks/m,cumulative,q,tail,q-tail,cumulative/ks,
        b(q[:,0]),b(q[:,1]),b(q[:,0]-q[:,1]),b(entropy),
        b(np.sum(q*q,axis=1)),b(np.sum(q>=1/m,axis=1))],axis=2)
    return order,x
def outcome_matrix(rows,order,k):
    labels=v1.labels(rows,k)
    cash=np.array([r["payout"][k-1] for r in rows],dtype=float)
    hit=np.cumsum(order==labels[:,None],axis=1)>0
    stake=np.arange(1,order.shape[1]+1)[None,:]*100
    return hit*cash[:,None]-stake
def make_policy(name):
    if name=="ridge":return make_pipeline(StandardScaler(),Ridge(alpha=20))
    return HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=20,early_stopping=False,random_state=42)
def fit_policy(name,x,y,mask):
    model=make_policy(name)
    with threadpool_limits(limits=4):
        model.fit(x[mask].reshape(-1,x.shape[-1]),y[mask].ravel())
    return model
def choose(model,x):
    with threadpool_limits(limits=4):
        u=model.predict(x.reshape(-1,x.shape[-1])).reshape(x.shape[:2])
    assert np.isfinite(u).all()
    return np.argmax(u,axis=1)+1
def stats(mask,hit,pay,counts):
    races=int(mask.sum()); hits=int((mask&hit).sum())
    stake=int(counts[mask].sum()*100);payout=int(pay[mask&hit].sum())
    return {"races":races,"hits":hits,"tickets":int(counts[mask].sum()),"mean_tickets":float(counts[mask].mean()) if races else None,"ticket_histogram":dict(sorted(Counter(map(int,counts[mask])).items())),"stake_yen":stake,"payout_yen":payout,"net_yen":payout-stake,"roi_pct":100*payout/stake if stake else None,"hit_rate_pct":100*hits/races if races else None}
def evaluate(rows,order,counts,k):
    # Finish the complete set BEFORE any singleton hypothesis is consulted.
    pairs=v1.ORDERED if k==1 else v1.UNORDERED
    single=np.array([a<=3 and b<=3 for a,b in pairs])
    chosen=np.arange(order.shape[1])[None,:]<counts[:,None]
    labels=v1.labels(rows,k)
    hit=((order==labels[:,None])&chosen).any(axis=1)
    pay=np.asarray([r["payout"][k-1] for r in rows])
    s=single[order]&chosen
    n=s.sum(axis=1)
    allmask=np.ones(len(rows),bool)
    base=stats(allmask,hit,pay,counts)
    # Multiple-ticket mixed sets have no user-specified rule. Report independent
    # interpretations, never adopt any one or alter any candidate.
    masks={"all_selected_singletons":n==counts,
           "top_prediction_singleton":single[order[:,0]],
           "any_selected_singleton":n>0}
    result={}
    for name,skip in masks.items():
        kept=stats(~skip,hit,pay,counts);omitted=stats(skip,hit,pay,counts)
        for key in ("races","hits","tickets","stake_yen","payout_yen","net_yen"):
            assert base[key]==kept[key]+omitted[key]
        monthly={}
        for m in sorted(set(r["day"][:7] for r in rows)):
            mm=np.array([r["day"][:7]==m for r in rows])
            monthly[m]={"baseline":stats(mm,hit,pay,counts),"kept":stats(mm&~skip,hit,pay,counts),"skipped":stats(mm&skip,hit,pay,counts)}
        result[name]={"kept":kept,"skipped_counterfactual":omitted,"net_delta_yen":kept["net_yen"]-base["net_yen"],"roi_delta_pp":kept["roi_pct"]-base["roi_pct"] if kept["roi_pct"] is not None else None,"monthly":monthly}
    return {"baseline":base,"mixed_races":int(((n>0)&(n<counts)).sum()),"all_singleton_races":int((n==counts).sum()),"none_singleton_races":int((n==0).sum()),"skip_rule_scenarios":result}
def run():
    groups=defaultdict(list)
    for r in v1.records():groups[r["split"]].append(r)
    counts={s:len(groups[s]) for s in ("train","valid","test")}
    assert counts=={"train":6908,"valid":1128,"test":2030},counts
    train=groups["train"]
    car=v2.fit_predict(train,groups,0,"histgb","full_line")
    out={"status":"RUNNING","counts":counts,"protocol":{"prediction":"same V2 selected model 75% car and 25% direct, same all-candidate probabilities; reproduction verified on top-ranked historical receipts only","policy_fit":"2025 Jan-Apr","policy_selection":"2025 May-Jun; maximize historical net before skip","policy_final_fit":"2025 Jan-Jun, no test results","evaluation":"2025 Jul to 2026 Jun; reused V2 comparison period","candidate_set":"every nonempty probability-ranked prefix (1 through entire pool); learned expected net, no fixed points, no maximum except legal candidates","mixed_sets":"three whole-race skip scenarios reported separately; no adoption","final_odds_used":False,"real_wagers":False},"markets":{}}
    expected={1:{"valid":(237,102860),"test":(406,177950)},2:{"valid":(371,100670),"test":(644,168490)}}
    for k,name in ((1,"2枠単"),(2,"2枠複")):
        direct=v2.fit_predict(train,groups,k,"histgb","full_line")
        matrices={}
        for split in ("valid","test"):
            p=v1.agg(car[split],v1.O_IDX,33)
            if k==2:p=v1.agg(p,v1.U_IDX,18)
            p=.75*p+.25*direct[split]
            order,x=design(p)
            lab=v1.labels(groups[split],k)
            hit=order[:,0]==lab
            pay=np.array([r["payout"][k-1] for r in groups[split]])
            assert (int(hit.sum()),int(pay[hit].sum()))==expected[k][split],("V2 reproduction mismatch",name,split)
            matrices[split]=(order,x)
        order,x=matrices["valid"]
        y=outcome_matrix(groups["valid"],order,k)
        fit=np.array([r["day"]<"2025-05-01" for r in groups["valid"]])
        assert fit.sum()>=200 and (~fit).sum()>=200
        scores={}
        for method in ("ridge","histgb"):
            model=fit_policy(method,x,y,fit)
            chosen=choose(model,x[~fit])
            net=y[~fit][np.arange(len(chosen)),chosen-1]
            scores[method]={"net_yen":int(net.sum()),"races":len(chosen),"ticket_histogram":dict(sorted(Counter(map(int,chosen)).items()))}
        selected=max(scores,key=lambda m:scores[m]["net_yen"])
        policy=fit_policy(selected,x,y,np.ones(len(y),bool))
        order_test,x_test=matrices["test"]
        chosen=choose(policy,x_test)
        test=evaluate(groups["test"],order_test,chosen,k)
        out["markets"][name]={"policy_validation":scores,"selected_policy":selected,"test":test}
        print("VARIABLE_SKIP_RESULT",name,json.dumps({"policy_validation":scores,"selected_policy":selected,"test":{**test,"skip_rule_scenarios":{q:{kk:vv for kk,vv in s.items() if kk!="monthly"} for q,s in test["skip_rule_scenarios"].items()}}},ensure_ascii=False),flush=True)
        (OUT/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
    out["status"]="COMPLETE"
    (OUT/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__":run()
