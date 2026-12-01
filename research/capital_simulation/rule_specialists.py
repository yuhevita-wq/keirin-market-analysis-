"""Phase23: independent rule specialists and partial pooling.
Keep exact 54 frozen rules and their original ticket sets; no new rules,
no merging tickets. Separate rule-by-race observations. Evaluate each
specialist against its own unchanged rule. Historical research only.
"""
from combination_learning import action_table,N_RULE
from frozen_recurrence import load_unseen,stats
from fresh_outcome_model import Net
from pathlib import Path
from collections import defaultdict,Counter
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
import numpy as np
import torch,json,gzip,hashlib,joblib
SRC=Path("phase20-archive");AUDIT=Path("phase21-archive")
OUT=Path("capital-rule-specialist-results")
def instances(t):
    # Exactly one observation per original rule and eligible race.
    links=sorted((i,j) for j,ix in t["individual"].items() for i in ix)
    ai=np.array([i for i,j in links]);rid=np.array([j for i,j in links])
    a=[t["actions"][i] for i in ai]
    # Retain race structure, action probability and portfolio summaries.
    # Remove multi-hot rule identity columns; use explicit single rule ID.
    raw=t["X"][ai];nbase=raw.shape[1]-136
    assert nbase>0
    x=np.column_stack((raw[:,:nbase],raw[:,nbase+108:]))
    y=np.array([r["payout"]/r["stake"] for r in a],float)
    dates=np.array([r["day"] for r in a]);counts=Counter(r["race_id"] for r in a)
    w=np.array([1/counts[r["race_id"]] for r in a])
    return dict(x=x,y=y,hit=(y>0).astype(int),dates=dates,w=w,rule=rid,ai=ai,actions=a)
def design(z,ids,mode):
    n=len(z);d=z.shape[1];rows=np.arange(n)
    one=sparse.csr_matrix((np.ones(n),(rows,ids)),shape=(n,N_RULE))
    # Separate rule coefficients, with L2 regularization. Partial pooling
    # combines shared coefficients with regularized rule-specific deviations.
    local=sparse.csr_matrix((z.ravel(),(np.repeat(rows,d),(ids[:,None]*d+np.arange(d)).ravel())),shape=(n,N_RULE*d))
    common=sparse.csr_matrix(np.column_stack((np.ones(n),z)))
    if mode=="shared":return common
    if mode=="independent":return sparse.hstack((one,local),format="csr")
    if mode=="partial":return sparse.hstack((common,one,local),format="csr")
    raise ValueError(mode)
def fit_model(A,y,w,kind,alpha):
    if kind=="direct":
        return (Ridge(alpha=alpha,fit_intercept=False,solver="lsqr").fit(A,y-1,sample_weight=w),)
    hit=y>0
    # One shared fit over block-diagonal features implements separate
    # penalized specialists without averaging their targets.
    cl=LogisticRegression(C=1/alpha,fit_intercept=False,max_iter=1000,solver="lbfgs").fit(A,hit,sample_weight=w)
    # Learn payout conditional on a hit on original scale; no payout clipping.
    mean=float(np.average(y[hit],weights=w[hit]))
    reg=Ridge(alpha=alpha,fit_intercept=False,solver="lsqr").fit(A[hit],y[hit]-mean,sample_weight=w[hit])
    return (cl,reg,mean)
def score(A,obj,kind):
    if kind=="direct":return np.maximum(0,1+obj[0].predict(A)),None
    h=obj[0].predict_proba(A)[:,1]
    g=np.maximum(0,obj[2]+obj[1].predict(A))
    return h*g,h
def ledger(data,idx):
    return stats([data["actions"][i] for i in sorted(idx,key=lambda j:(data["actions"][j]["day"],data["actions"][j]["time"],data["actions"][j]["race_id"]))])
def compact(a):
    return {k:v for k,v in a.items() if k in ("races","stake","payout","roi","net","hits","hit_rate","max_drawdown_yen","max_cumulative_deficit_yen","longest_miss","roi_without_biggest")}
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);OUT.mkdir(exist_ok=True)
    raw=(SRC/"frozen_rules.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="4703286381711d13299ed1c976b38d3957a212a3ac584c989aa260531eb4f481"
    rules=json.loads(raw)["variants"]["all_recurring"];assert len(rules)==N_RULE
    state=torch.load(SRC/"frozen_model.pt",map_location="cpu",weights_only=True)
    net=Net(state["mode"]);net.load_state_dict(state["state_dict"])
    rows,audit,cov=load_unseen();assert len(rows)==46322
    # One full inference, same row order as individual phase21 audit.
    t=action_table(rows,net,np.array(state["mu"]),np.array(state["sd"]),rules)
    data=instances(t);del t
    dates=data["dates"];ids=data["rule"];y=data["y"];w=data["w"]
    fit=dates<"2023-07-01";dev=(dates>="2023-07-01")&(dates<"2024-01-01");test=dates>="2024-01-01"
    previous=json.loads((AUDIT/"summary.json").read_text(encoding="utf8"))
    mismatch=[]
    for r in previous["rules"]:
        j=r["number"]-1
        for year in ("2023","2024"):
            old=r["external"][year];new=ledger(data,np.flatnonzero((ids==j)&np.char.startswith(dates,year)))
            if old["races"]!=new["races"] or old["payout"]!=new["payout"]:
                mismatch.append(dict(rule=j+1,year=year,old=compact(old),new=compact(new)))
    print("SPEC_REPLAY",json.dumps(dict(mismatches=len(mismatch),examples=mismatch[:5]),ensure_ascii=False),flush=True)
    if mismatch:raise RuntimeError("Phase21 individual ledger mismatch")
    print("SPEC_SPLITS",json.dumps(dict(fit=int(fit.sum()),validation=int(dev.sum()),test=int(test.sum()),
        fit_rules=len(set(ids[fit])),validation_rules=len(set(ids[dev])),test_rules=len(set(ids[test])))),flush=True)
    scaler=StandardScaler().fit(data["x"][fit],sample_weight=w[fit])
    z=np.clip(scaler.transform(data["x"]),-8,8)
    model_table={};scores={};models={}
    # Choose hyperparameter per architecture/target on development MSE,
    # not retrospective test ROI. Keep all six best model families.
    for mode in ("shared","independent","partial"):
        A=design(z,ids,mode)
        for kind in ("direct","hurdle"):
            best=None
            for alpha in (.3,3.,30.,100.):
                obj=fit_model(A[fit],y[fit],w[fit],kind,alpha)
                v,h=score(A[dev],obj,kind)
                mse=float(np.average((y[dev]-v)**2,weights=w[dev]))
                brier=float(np.average((data["hit"][dev]-h)**2,weights=w[dev])) if h is not None else None
                # Expected-return regression error is the common criterion;
                # proper hit-score is reported separately.
                if best is None or mse<best[0]:best=(mse,alpha,obj,brier)
            mse,alpha,obj,brier=best;label=mode+"_"+kind
            model_table[label]=dict(alpha=alpha,validation_mse=mse,validation_hit_brier=brier)
            scores[label]=score(A,obj,kind)[0];models[label]=obj
    print("SPEC_MODELS",json.dumps(model_table),flush=True)
    # Per-rule specialist diagnostics at fixed retained fractions; cutoff is
    # learned from dev scores. Keep unchanged rule as candidate; no combining.
    result=[];chosen_counts=Counter()
    with gzip.open(OUT/"individual_diagnostics.jsonl.gz","wt",encoding="utf8") as f:
        for j,r in enumerate(rules):
            fd=np.flatnonzero(fit&(ids==j));dd=np.flatnonzero(dev&(ids==j));tt=np.flatnonzero(test&(ids==j))
            base=dict(fit=compact(ledger(data,fd)),validation=compact(ledger(data,dd)),test=compact(ledger(data,tt)))
            configs=[dict(model="unchanged",fraction=1.,cut=None,validation=base["validation"],test=base["test"])]
            if len(dd)>=10:
                for label,v in scores.items():
                    for frac in (.25,.5,.75):
                        cut=float(np.quantile(v[dd],1-frac))
                        vd=dd[v[dd]>=cut];td=tt[v[tt]>=cut]
                        configs.append(dict(model=label,fraction=frac,cut=cut,validation=compact(ledger(data,vd)),test=compact(ledger(data,td))))
            eligible=[c for c in configs if c["validation"]["races"]>=max(10,int(np.ceil(len(dd)*.5)))]
            # Selection rule fixed before testing: keep at least half of
            # original dev opportunities and choose max dev ROI. When sample
            # too small or no improvement, original rule remains unchanged.
            winner=max(eligible,key=lambda c:(c["validation"]["roi"],c["validation"]["races"],c["model"]=="unchanged")) if eligible else configs[0]
            chosen_counts[winner["model"]]+=1
            record=dict(number=j+1,market=r["market"],points=r["points"],rule=r["rule"],
                original=base,selected=winner,diagnostics=configs)
            result.append(record);f.write(json.dumps(record,ensure_ascii=False)+"\n")
            print("SPEC_RULE",json.dumps({k:v for k,v in record.items() if k!="diagnostics"},ensure_ascii=False),flush=True)
    def roi(x):return x.get("roi") or 0.
    improved=[r for r in result if r["selected"]["model"]!="unchanged" and roi(r["selected"]["test"])>roi(r["original"]["test"])]
    changed=[r for r in result if r["selected"]["model"]!="unchanged"]
    counts=dict(rules=len(result),changed=len(changed),improved=len(improved),worsened=sum(roi(r["selected"]["test"])<roi(r["original"]["test"]) for r in changed),
      original_positive=sum(roi(r["original"]["test"])>=1 for r in result),
      selected_positive=sum(roi(r["selected"]["test"])>=1 for r in result),
      improved_positive=sum(roi(r["selected"]["test"])>=1 for r in improved),
      selected_over150=sum(roi(r["selected"]["test"])>=1.5 for r in result),
      selected_over200=sum(roi(r["selected"]["test"])>=2 for r in result),
      model_counts=dict(chosen_counts))
    print("SPEC_COUNTS",json.dumps(counts),flush=True)
    print("SPEC_TOP",json.dumps([dict(number=r["number"],market=r["market"],points=r["points"],original=r["original"]["test"],selected=r["selected"]) for r in sorted(result,key=lambda r:roi(r["selected"]["test"]),reverse=True)[:10]],ensure_ascii=False),flush=True)
    (OUT/"summary.json").write_text(json.dumps(dict(status="COMPLETE",research_only=True,real_wagers=False,counts=counts,models=model_table,rules=result,audit=audit,
      limitations=["54 exact rules and original ticket sets retained, no rule union.",
       "Training 2023 H1, model selection and per-rule fraction selection H2, 2024 diagnostic; all previously explored, not untouched.",
       "Partial pooling and independent penalized models compare historical expected return and hit/conditional payout; no odds input.",
       "Fractions 25/50/75% and at least 10 dev races and half original dev support for rule-level selection are research settings, not user specified.",
       "Tiny rule samples and selection across many variants can yield noisy estimates; no future profit claim, no deployment."]),ensure_ascii=False,indent=2),encoding="utf8")
    joblib.dump(dict(scaler=scaler,models=models,model_specs=model_table,selected=[r["selected"] for r in result]),OUT/"specialists.joblib")
if __name__=="__main__":main()
