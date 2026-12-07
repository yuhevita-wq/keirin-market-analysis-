"""Chronological matched-budget experiments on the broad finals archive."""
from collections import defaultdict
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from xgboost import XGBClassifier, XGBRanker

from features import Race, key, meeting_features

FOLDS = [("2025-07-01","2025-09-30"),("2025-10-01","2025-12-31"),("2026-01-01","2026-03-31"),
         ("2026-04-01","2026-06-30"),("2026-07-01","2026-10-07")]
BUDGETS = 2,4,6,10
VIEWS = "base","recent","meet","action"
ALGORITHMS = "classification","ranking"


def fit(kind,x,labels,counts):
    opts=dict(n_estimators=75,max_depth=4,min_child_weight=8,learning_rate=.055,subsample=.9,
              colsample_bytree=.9,reg_lambda=6,reg_alpha=.4,max_bin=64,n_jobs=3,
              random_state=27213,tree_method="hist")
    if kind=="classification":
        model=XGBClassifier(objective="binary:logistic",**opts)
        model.fit(x,labels,sample_weight=np.repeat(210/counts,counts))
    else:
        model=XGBRanker(objective="rank:pairwise",**opts)
        model.fit(x,labels,group=counts)
    return model.get_booster()


def record(writer, totals, fold, name, race, probs):
    order=np.argsort(-probs,kind="stable")
    wins=np.flatnonzero(race.y[order]>0)
    rank=int(wins[0])+1
    stakes=[]
    for n in BUDGETS:
        tickets=order[:n]
        yen=int(race.pay[tickets].sum())
        stats=totals[name][n]
        stats["races"]+=1
        stats["invested"]+=n*100
        stats["payout"]+=yen
        stats["hits"]+=int(yen>0)
        stats["win_rank_sum"]+=rank
        stats["reciprocal_sum"]+=1/rank
        stakes.append(yen)
    writer.writerow([fold,name,race.data["id"],race.data["date"],race.data["grade"],
                     int(any(race.data["history"].values())),rank,
                     " ".join(key(race.tickets[i]) for i in order[:max(BUDGETS)]), *stakes])


def as_stats(d):
    return {k:{n:{**s,"roi":100*s["payout"]/s["invested"],"profit":s["payout"]-s["invested"],
                  "mrr":s["reciprocal_sum"]/s["races"],"mean_win_rank":s["win_rank_sum"]/s["races"]}
               for n,s in groups.items()} for k,groups in d.items()}


def counts_dict():
    return defaultdict(lambda:defaultdict(lambda:defaultdict(float)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    root=args.out
    with gzip.open(root/"finals.jsonl.gz","rt",encoding="utf-8") as source:
        races=[Race(json.loads(l)) for l in source]
    assert len({r.data["id"] for r in races})==len(races)
    features=[meeting_features(r) for r in races]
    phases={}
    selection=counts_dict()
    folds=FOLDS[:1] if args.smoke else FOLDS
    with gzip.open(root/"decisions.csv.gz","wt",encoding="utf-8",newline="") as ledger:
        writer=csv.writer(ledger)
        writer.writerow(["fold","model","race_id","date","grade","history_present","winning_rank","first_10",
                         *[f"payout_top_{n}" for n in BUDGETS]])
        for begin,end in folds:
            testing=[i for i,r in enumerate(races) if begin<=r.data["date"]<=end]
            test_meetings={races[i].data["id"][:10] for i in testing}
            training=[i for i,r in enumerate(races) if r.data["date"]<begin and r.data["id"][:10] not in test_meetings]
            if args.smoke:
                training,testing=training[:50],testing[:8]
            assert max(races[i].data["date"] for i in training)<min(races[i].data["date"] for i in testing)
            assert test_meetings.isdisjoint({races[i].data["id"][:10] for i in training})
            counts=np.array([len(races[i].tickets) for i in training])
            targets=np.concatenate([races[i].y>0 for i in training]).astype(np.int32)
            hold=counts_dict()
            ranked={}
            for view in VIEWS:
                x=np.concatenate([features[i][view] for i in training])
                for algorithm in ALGORITHMS:
                    model=fit(algorithm,x,targets,counts)
                    ranked[algorithm,view]=[softmax(model.inplace_predict(features[i][view],predict_type="margin"))
                                            for i in testing]
                    if begin==FOLDS[-1][0]:
                        model.save_model(root/f"{algorithm}-{view}.ubj")
                del x
            for j,idx in enumerate(testing):
                race=races[idx]
                covered=any(race.data["history"].values())
                for algorithm in ALGORITHMS:
                    base=ranked[algorithm,"base"][j]
                    record(writer,hold,begin,f"{algorithm}/base",race,base)
                    for view in VIEWS[1:]:
                        alt=ranked[algorithm,view][j] if covered else base
                        for a in (0.5,1.0):
                            record(writer,hold,begin,f"{algorithm}/{view}@{a:g}",race,(1-a)*base+a*alt)
            stats=as_stats(hold)
            phases[begin]={"train":len(training),"test":len(testing),"first":begin,"last":end,"results":stats}
            if begin!=FOLDS[-1][0]:
                for k,g in hold.items():
                    for n,s in g.items():
                        for field,v in s.items():
                            selection[k][n][field]+=v
            print("TRAINED",begin,len(training),len(testing),flush=True)
    pre=as_stats(selection)
    reviewed=[k for k in selection if not k.endswith("/base")]
    chosen=max(reviewed,key=lambda m:pre[m][6]["payout"])
    result={"selected":chosen,"benchmark":chosen.split("/")[0]+"/base","rankers":len(reviewed)+len(ALGORITHMS),
            "selection_rule":"pre-final-fold: highest full payout on paired 6-ticket portfolio",
            "source_finals":len(races),"folds":phases,"selection":pre}
    (root/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("SELECTED",chosen,result["benchmark"],flush=True)
    if FOLDS[-1][0] in phases:
        for m in (result["benchmark"],chosen):
            print(m,phases[FOLDS[-1][0]]["results"][m][6],flush=True)


if __name__=="__main__":
    main()
