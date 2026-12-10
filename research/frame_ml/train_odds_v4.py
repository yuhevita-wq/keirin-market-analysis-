"""V4: historical odds-aware frame research. No live wagers.
Use existing encrypted books only, never publish raw odds or private keys.
Prediction unrestricted; variable candidate subsets; skip evaluated afterwards.
"""
import json, tempfile, sys, os
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
import train_v2 as v2
import train_v1 as v1
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"deletion_ai"))
from secure_seven_bet_bridge import catalog, decrypt_sealed, secure_key_temp, race_day

OUT=Path("research/frame_ml/output_v4")
OUT.mkdir(parents=True,exist_ok=True)
MARKETS={"2wakutan":v1.ORDERED,"2wakufuku":v1.UNORDERED,"2shatan":v1.PAIRS,
         "2shafuku":sorted({tuple(sorted(p)) for p in v1.PAIRS})}
CAR_UN=MARKETS["2shafuku"]
CAR_UN_IDX=np.array([v1.UNORDERED.index(tuple(sorted((v1.FRAME[a],v1.FRAME[b])))) for a,b in CAR_UN])
def normalize(p):
    p=np.asarray(p,float);return p/p.sum(axis=-1,keepdims=True)
def book(raw):
    d=defaultdict(dict)
    for r in raw:
        kind=r[2]
        if kind not in MARKETS:continue
        a,b=map(int,r[3].split("-"))
        key=(a,b)
        if kind in ("2wakufuku","2shafuku"):key=tuple(sorted(key))
        lo,hi=float(r[4]),float(r[5])
        if not np.isfinite(lo) or lo<1 or lo!=hi or key in d[kind]:return None
        d[kind][key]=lo
    if any(set(d[k])!=set(keys) for k,keys in MARKETS.items()):return None
    return {k:tuple(d[k][p] for p in keys) for k,keys in MARKETS.items()}
def archive_join(rows):
    byday=defaultdict(set)
    for r in rows:byday[r["day"]].add(r["rid"])
    byid={r["rid"]:r for r in rows}
    src,census=catalog(min(byday),max(byday))
    audit=Counter()
    audit["target_races"]=len(rows);audit["target_days"]=len(byday)
    audit["catalog_files_including_references"]=census["sealed_files"]
    joined={}
    manager,key=secure_key_temp()
    try:
        for day,ids in sorted(byday.items()):
            if day not in src:
                audit["no_archive_day"]+=1;continue
            got={};conflicted=set()
            with tempfile.TemporaryDirectory(prefix="frame_private_day_") as tmp:
                for path,sha in src[day]:
                    raw=decrypt_sealed(path,sha,key,tmp)
                    audit["files_decrypted"]+=1
                    for rid in ids.intersection(raw):
                        if rid in conflicted:continue
                        if race_day(rid)!=day:
                            audit["date_mismatch"]+=1;continue
                        b=book(raw[rid])
                        if b is None:
                            audit["incomplete_four_markets"]+=1;continue
                        if rid in got and got[rid]!=b:
                            got.pop(rid);conflicted.add(rid)
                            continue
                        got[rid]=b
            audit["conflicting_books"]+=len(conflicted)
            audit["days_decrypted"]+=1
            joined.update(got)
            if audit["days_decrypted"]%40==0:
                print("DECRYPT_PROGRESS",dict(audit),"joined",len(joined),flush=True)
    finally:manager.cleanup()
    audit["joined"]=len(joined);audit["unmatched"]=len(rows)-len(joined)
    counts=defaultdict(Counter)
    for r in rows:
        counts[r["split"]]["eligible"]+=1
        if r["rid"] in joined:
            counts[r["split"]]["matched"]+=1
            # No outcome-based exclusion. Official payout is settlement truth.
            for k,m in ((1,"2wakutan"),(2,"2wakufuku")):
                quote=joined[r["rid"]][m][r["labels"][k]]
                if abs(quote*100-r["payout"][k-1])>1:
                    counts[r["split"]][m+"_winning_quote_payout_mismatch"]+=1
    return joined,{"totals":dict(audit),"by_split":{k:dict(c) for k,c in counts.items()}}

def market_features(p,rows,joined,k):
    market="2wakutan" if k==1 else "2wakufuku"
    cm="2shatan" if k==1 else "2shafuku"
    odds=np.array([joined[r["rid"]][market] for r in rows],float)
    car=np.array([joined[r["rid"]][cm] for r in rows],float)
    mp=normalize(1/odds)
    cp=v1.agg(normalize(1/car),v1.O_IDX if k==1 else CAR_UN_IDX,p.shape[1])
    log=lambda z:np.log(np.maximum(z,1e-12))
    # No explicit frame exclusion: every outcome stays in the prediction model.
    x=np.stack([log(p),log(mp),log(cp),log(odds),log(p/mp),log(mp/cp),
                np.argsort(np.argsort(-p,axis=1),axis=1)/p.shape[1],
                np.argsort(np.argsort(-mp,axis=1),axis=1)/p.shape[1]],axis=2)
    return odds,mp,cp,x
def fit_models(x,y):
    models={"logit":make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=300,random_state=42)),
            "histgb":HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=9,min_samples_leaf=120,l2_regularization=8,early_stopping=False,random_state=42)}
    for m in models.values():
        with threadpool_limits(limits=4):m.fit(x.reshape(-1,x.shape[-1]),y.ravel())
    return models
def prob(model,x):
    with threadpool_limits(limits=4):
        p=model.predict_proba(x.reshape(-1,x.shape[-1]))[:,1].reshape(x.shape[:2])
    return normalize(np.maximum(p,1e-12))
def score(p,l):
    return float(-np.log(np.maximum(p[np.arange(len(l)),l],1e-12)).mean())
def accounting(mask,sel,l,payout):
    n=sel.sum(axis=1);hit=sel[np.arange(len(l)),l]
    stake=int(n[mask].sum()*100);ret=int(payout[mask&hit].sum())
    rs=int(mask.sum());hits=int((mask&hit).sum())
    return {"races":rs,"hits":hits,"tickets":int(n[mask].sum()),"stake_yen":stake,"payout_yen":ret,"net_yen":ret-stake,"roi_pct":100*ret/stake if stake else None,"hit_rate_pct":100*hits/rs if rs else None,"mean_tickets":float(n[mask].mean()) if rs else None,"ticket_histogram":dict(sorted(Counter(map(int,n[mask])).items()))}
def audit_selection(rows,sel,k):
    l=v1.labels(rows,k);cash=np.array([r["payout"][k-1] for r in rows])
    pairs=v1.ORDERED if k==1 else v1.UNORDERED
    bought=sel.any(axis=1)
    single=np.array([a<=3 and b<=3 for a,b in pairs])
    contained=(sel&single).sum(axis=1)
    n=sel.sum(axis=1)
    # These are separate retrospective scenarios, never used to generate picks.
    masks={"unchanged":bought,"all_selected_singletons_skip":bought&(contained!=n),
           "any_selected_singleton_skip":bought&(contained==0)}
    out={q:accounting(m,sel,l,cash) for q,m in masks.items()}
    out["eligible"]=len(rows);out["no_selection"]=int((~bought).sum())
    out["mixed_races"]=int(((contained>0)&(contained<n)).sum())
    out["monthly"]={}
    for mo in sorted({r["day"][:7] for r in rows}):
        mm=np.array([r["day"][:7]==mo for r in rows])
        out["monthly"][mo]={q:accounting(m&mm,sel,l,cash) for q,m in masks.items()}
    return out
def choose_thresholds(p,odds,l,cash):
    # A decision threshold is selected by chronological calibration, not
    # an imposed ticket count. All legal outcomes independently considered.
    ev=p*odds
    thresholds=np.unique(np.r_[np.linspace(.7,1.5,33),1.75,2,2.5,3,4,5,8])
    rows=[]
    for t in thresholds:
        sel=ev>=t
        a=accounting(sel.any(axis=1),sel,l,cash)
        rows.append({"threshold":float(t),**a})
    active=[a for a in rows if a["races"]>=30]
    # Include abstention as a genuine control, not a forced purchase.
    best=max(active,key=lambda a:(a["net_yen"],-a["tickets"])) if active else None
    return best,rows
def selftest():
    p=np.array([[.2,.3,.5],[.4,.3,.3]])
    odds=np.array([[8.,2.,1.1],[1.,1.,1.]])
    sel=p*odds>=1
    assert sel.tolist()==[[True,False,False],[False,False,False]]
    a=accounting(sel.any(axis=1),sel,np.array([0,1]),np.array([800,100]))
    assert a["net_yen"]==700 and a["races"]==1
    assert len(MARKETS["2wakutan"])==33 and len(MARKETS["2wakufuku"])==18
def run():
    selftest()
    if not os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM"):
        (OUT/"coverage.json").write_text(json.dumps({"status":"BLOCKED","reason":"repository Actions secret KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM is not configured or not accessible"}))
        raise RuntimeError("PRIVATE_KEY_NOT_CONFIGURED: no odds training was performed")
    groups=defaultdict(list)
    for r in v1.records():groups[r["split"]].append(r)
    full_counts={s:len(groups[s]) for s in ("train","valid","test")}
    assert full_counts=={"train":6908,"valid":1128,"test":2030},full_counts
    joined,coverage=archive_join(groups["valid"]+groups["test"])
    report={"status":"RUNNING","coverage":coverage,"v2_counts":full_counts,
            "protocol":{"source":"verified encrypted seven-bet books, matched race ID and day, four complete point-price markets",
            "odds_phase":"historical FINAL odds; not proof of executable pre-close performance",
            "model":"V2 fixed 75% car +25% frame; odds classifier Jan-Apr 2025; model and threshold selection May-Jun 2025; frozen comparison Jul 2025-Jun 2026",
            "selection":"unrestricted legal candidates, variable points including zero, threshold validation; no actual wagers",
            "limits":"V2 test period reused; no independent deployment claim; 30-race minimum for active validation scenario is a research support floor, not point cap",
            "privacy":"aggregate outputs only, no private key or source price exports"},"markets":{}}
    (OUT/"coverage.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("FRAME_ODDS_COVERAGE",json.dumps(coverage,ensure_ascii=False),flush=True)
    ids={s:np.array([i for i,r in enumerate(groups[s]) if r["rid"] in joined],int) for s in ("valid","test")}
    matched={s:[groups[s][i] for i in ids[s]] for s in ids}
    fit=np.array([r["day"]<"2025-05-01" for r in matched["valid"]])
    if fit.sum()<150 or (~fit).sum()<75 or len(matched["test"])<300:
        raise RuntimeError("insufficient matched frame odds: see coverage; no fabricated data")
    car=v2.fit_predict(groups["train"],groups,0,"histgb","full_line")
    for k,name in ((1,"2枠単"),(2,"2枠複")):
        direct=v2.fit_predict(groups["train"],groups,k,"histgb","full_line")
        d={}
        for s in ids:
            p=v1.agg(car[s],v1.O_IDX,33)
            if k==2:p=v1.agg(p,v1.U_IDX,18)
            p=(.75*p+.25*direct[s])[ids[s]]
            odds,mp,cp,x=market_features(p,matched[s],joined,k)
            d[s]={"v2":p,"market":mp,"car_market":cp,"odds":odds,"x":x,"labels":v1.labels(matched[s],k)}
        v=d["valid"];t=d["test"]
        yy=np.arange(v["v2"].shape[1])[None,:]==v["labels"][:,None]
        models=fit_models(v["x"][fit],yy[fit])
        for m,model in models.items():
            v[m]=prob(model,v["x"]);t[m]=prob(model,t["x"])
        names=["v2","market","car_market","logit","histgb"]
        cal_scores={m:score(v[m][~fit],v["labels"][~fit]) for m in names}
        chosen=min(cal_scores,key=cal_scores.get)
        test_scores={m:score(t[m],t["labels"]) for m in names}
        # Validate thresholds for each probability source separately.
        cash=np.array([r["payout"][k-1] for r in matched["valid"]])[~fit]
        policies={}
        for m in names:
            best,grid=choose_thresholds(v[m][~fit],v["odds"][~fit],v["labels"][~fit],cash)
            policies[m]={"validation_best_active":best,"validation_grid":grid}
        active=[m for m in names if policies[m]["validation_best_active"] is not None]
        if not active:raise RuntimeError("no active validation scenario meets research support floor")
        policy_name=max(active,key=lambda m:policies[m]["validation_best_active"]["net_yen"])
        threshold=policies[policy_name]["validation_best_active"]["threshold"]
        sel=t[policy_name]*t["odds"]>=threshold
        test=audit_selection(matched["test"],sel,k)
        # This is descriptive research; abstention is a valid validation decision.
        valnet=policies[policy_name]["validation_best_active"]["net_yen"]
        decision="active" if valnet>0 else "abstain"
        outcomes={"probability_validation_logloss":cal_scores,"probability_test_logloss":test_scores,
            "probability_selected":chosen,"policy_selected_active":policy_name,"threshold":threshold,
            "validation_net_yen":valnet,"validation_decision_vs_zero":decision,
            "active_policy_test_counterfactual":test,"policies":policies}
        report["markets"][name]=outcomes
        print("FRAME_ODDS_RESULT",name,json.dumps({q:z for q,z in outcomes.items() if q!="policies" and q!="active_policy_test_counterfactual"}|{"active_policy_test_counterfactual":{q:z for q,z in test.items() if q!="monthly"}},ensure_ascii=False),flush=True)
        (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    report["status"]="COMPLETE"
    (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":
    if "--selftest" in sys.argv:selftest();print("SELFTEST_OK")
    else:run()
