"""Train each base policy only on finals held before its evaluation month."""
import argparse
import gzip
import hashlib
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import softmax

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"finals_meeting_history_scale"))
from features import Race, key, centered
from train_scale import fit

VIEWS=("base","recent","meet")
ALGORITHMS=("classification","ranking")
BUDGETS=(2,4,6,10)
MONTHS=tuple([f"2025-{m:02}" for m in range(7,13)]+[f"2026-{m:02}" for m in range(1,13)])


def make_features(race,history):
    cars=sorted(map(int,race.data["riders"]))
    positions={c:i for i,c in enumerate(cars)}
    combo=np.array([[positions[x] for x in t] for t in race.tickets])
    recent,meet,mutual=[],[],{}
    for car in cars:
        rows=history[str(car)]
        assert all(r["date"]<race.data["date"] and ("race_id" not in r or r["race_id"][:10]==race.data["id"][:10])
                   for r in rows)
        last=rows[-1] if rows else {}
        rank=[r["finish"] for r in rows if r["finish"] is not None]
        laps=[r["last_lap"] for r in rows if r["last_lap"] is not None]
        x=[last.get("finish"),last.get("last_lap"),bool(rows),
           *[int(s in last.get("stage","")) for s in ("準決勝","特選","予選","選抜")]]
        recent.append(x)
        meet.append(x+[len(rows),np.mean(rank) if rank else None,min(rank) if rank else None,
                       np.mean(laps) if laps else None,min(laps) if laps else None,
                       rank[-2]-rank[-1] if len(rank)>1 else None,
                       sum(k==1 for k in rank),sum(k<=3 for k in rank),len(rows)-len(rank)])
        mutual[car]={(r["date"],r["race_number"]):r["finish"] for r in rows
                     if r["race_number"] is not None and r["finish"] is not None}

    def scaled(entries):
        matrix=np.array(entries,dtype=np.float32)
        observed=np.isfinite(matrix).any(axis=0)
        matrix[:,observed]-=np.nanmedian(matrix[:,observed],axis=0)
        return matrix[combo].reshape(len(combo),-1)

    pair={}
    for a in cars:
        for b in cars:
            if a!=b:
                delta=[mutual[b][r]-mutual[a][r] for r in sorted(mutual[a].keys() & mutual[b].keys())]
                pair[a,b]=[len(delta),delta[-1] if delta else np.nan,np.mean(delta) if delta else np.nan]
    together=np.array([[*pair[a,b],*pair[a,c],*pair[b,c]] for a,b,c in race.tickets],dtype=np.float32)
    base=centered(race.view("full")).astype(np.float32)
    return {"base":base,"recent":np.column_stack((base,scaled(recent))),
            "meet":np.column_stack((base,scaled(meet),together))}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--input",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--month",required=True,choices=MONTHS)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    with gzip.open(args.input,"rt",encoding="utf-8") as f:
        rows=list(map(json.loads,f))
    month=args.month
    test=[r for r in rows if r["date"].startswith(month)]
    excluded={r["id"][:10] for r in test}
    training=[r for r in rows if r["date"]<month and r["id"][:10] not in excluded]
    if args.smoke:
        training,test=training[:35],test[:6]
    assert training and test
    training_races=[Race(r) for r in training]
    test_races=[Race(r) for r in test]
    training_x=[make_features(r,r.data["history"]) for r in training_races]
    test_x=[make_features(r,r.data["history"]) for r in test_races]
    y=np.concatenate([r.y>0 for r in training_races]).astype(np.int32)
    sizes=np.array([len(r.tickets) for r in training_races])
    scores={}
    for view in VIEWS:
        x=np.concatenate([r[view] for r in training_x])
        for family in ALGORITHMS:
            model=fit(family,x,y,sizes)
            scores[family,view]=[softmax(model.inplace_predict(row[view],predict_type="margin")) for row in test_x]
        del x
    args.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(args.out/(month+".jsonl.gz"),"wt",encoding="utf-8") as f:
        f.write(json.dumps({"training_races":len(training),"evaluation_races":len(test),
                            "training_last":max(r["date"] for r in training),
                            "source_sha256":hashlib.sha256(args.input.read_bytes()).hexdigest()})+"\n")
        for i,r in enumerate(test_races):
            subject=r.data
            ledger={"id":subject["id"],"date":subject["date"],"grade":subject["grade"],"payouts":subject["payouts"],"policies":{}}
            for family in ALGORITHMS:
                base=scores[family,"base"][i]
                views={"base":base}
                for view in VIEWS[1:]:
                    other=scores[family,view][i] if any(subject["history"].values()) else base
                    for mix in (0.5,1.0):
                        views[f"{view}@{mix:g}"]=(1-mix)*base+mix*other
                for name,output in views.items():
                    ordered=np.argsort(-output,kind="stable")[:max(BUDGETS)]
                    ledger["policies"][f"{family}/{name}"]=[key(r.tickets[index]) for index in ordered]
            f.write(json.dumps(ledger,ensure_ascii=False,separators=(",",":"))+"\n")
    print(month,"training",len(training),"evaluation",len(test),flush=True)


if __name__=="__main__":
    main()
