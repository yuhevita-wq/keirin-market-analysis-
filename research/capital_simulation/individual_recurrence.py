"""Phase21: individual audit, no combining or selecting by test results.
Use exact frozen phase20 model and 54 original rules. Historical accounting.
"""
from frozen_recurrence import load_unseen,masks_for,ledger,stats,policies,feature_table,pack,predictions
from fresh_outcome_model import Net
from pathlib import Path
from collections import Counter
import json,gzip,hashlib
import numpy as np
import torch
SRC=Path("phase20-archive");OUT=Path("capital-individual-recurrence-results")
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);OUT.mkdir(exist_ok=True)
    raw=(SRC/"frozen_rules.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="4703286381711d13299ed1c976b38d3957a212a3ac584c989aa260531eb4f481"
    payload=json.loads(raw);rules=payload["variants"]["all_recurring"];assert len(rules)==54
    state=torch.load(SRC/"frozen_model.pt",map_location="cpu",weights_only=True)
    model=Net(state["mode"]);model.load_state_dict(state["state_dict"])
    mu=np.array(state["mu"]);sd=np.array(state["sd"])
    rows,audit,cov=load_unseen();assert len(rows)==46322
    d=pack(rows,mu,sd);p=predictions(model,d);names,X=feature_table(rows,d,p)
    ps=policies(rows,p);ns=names+["portfolio_top","portfolio_sum","portfolio_last","portfolio_gap","market_probability_std","candidate_count"]
    masks=masks_for(rules,X,ps,ns);out=[]
    with gzip.open(OUT/"individual_ledgers.jsonl.gz","wt",encoding="utf8") as f:
        for j,(r,ix) in enumerate(zip(rules,masks),1):
            a,_=ledger(rows,[r],[ix],ps)
            result={yr:stats([x for x in a if x["day"].startswith(yr)]) for yr in ("2023","2024")}
            result["combined"]=stats(a)
            record=dict(number=j,id=r["id"],origin=r["origin"],market=r["market"],points=r["points"],
                rule=r["rule"],original_periods=r["periods"],external=result,
                months={m:stats([x for x in a if x["day"].startswith(m)]) for m in sorted({x["day"][:7] for x in a})})
            out.append(record)
            for x in a:f.write(json.dumps(dict(number=j,**x),ensure_ascii=False)+"\n")
            print("INDIVIDUAL_RULE",json.dumps({k:v for k,v in record.items() if k!="months"},ensure_ascii=False),flush=True)
    counts={}
    for n in (1,10,30,100):
        eligible=[r for r in out if all(r["external"][y]["races"]>=n for y in ("2023","2024"))]
        counts[str(n)]={"eligible":len(eligible)}
        for threshold in (1.,1.5,2.):
            a=[r for r in eligible if all((r["external"][y]["roi"] or 0)>=threshold for y in ("2023","2024"))]
            counts[str(n)][str(threshold)]=len(a)
        counts[str(n)]["pooled_100"]=sum((r["external"]["combined"]["roi"] or 0)>=1 for r in eligible)
    def rank(r):
        return min((r["external"][y]["roi"] or 0) for y in ("2023","2024"))
    print("INDIVIDUAL_COUNTS",json.dumps(counts),flush=True)
    print("INDIVIDUAL_TOP",json.dumps([dict(number=r["number"],market=r["market"],points=r["points"],external=r["external"]) for r in sorted(out,key=rank,reverse=True)[:15]],ensure_ascii=False),flush=True)
    (OUT/"summary.json").write_text(json.dumps(dict(status="COMPLETE",research_only=True,real_wagers=False,
      rules=out,counts=counts,audit=audit,limitations=["No rule union or stake aggregation across rules.",
       "2023-2024 already inspected at ensemble level in phase20; individual audit is diagnostic, not pristine holdout.",
       "Conditions frozen before phase20; no test-based changes or new deployment."]),ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
