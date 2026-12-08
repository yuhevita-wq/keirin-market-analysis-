"""Evaluate monthly policy selection with a nested, strictly prior-only replay."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import gzip
import hashlib
import json
from pathlib import Path

BUDGETS=(2,4,6,10)
METHODS=("expanding","recent_2_months","decay_2_months","grade_decay","online_selector")
WARMUP_END="2026-01"
ANCHOR="ranking/base"


def index(month):
    return int(month[:4])*12+int(month[5:7])


def read_predictions(dataset, directory):
    with gzip.open(dataset,"rt",encoding="utf-8") as src:
        source={r["id"]:r for r in map(json.loads,src)}
    digest=hashlib.sha256(dataset.read_bytes()).hexdigest()
    months={}
    for path in sorted(directory.rglob("????-??.jsonl.gz")):
        month=path.name[:7]
        assert month not in months
        with gzip.open(path,"rt",encoding="utf-8") as src:
            meta=json.loads(next(src))
            races=list(map(json.loads,src))
        assert meta["source_sha256"]==digest and meta["training_last"]<month
        assert len(races)==len({r["id"] for r in races})==meta["evaluation_races"]
        assert {r["id"] for r in races}=={r["id"] for r in source.values() if r["date"].startswith(month)}
        evaluation_meetings={r["id"][:10] for r in races}
        assert meta["training_races"]==sum(r["date"]<month and r["id"][:10] not in evaluation_meetings for r in source.values())
        for r in races:
            original=source[r["id"]]
            assert r["date"]==original["date"] and r["grade"]==original["grade"] and r["payouts"]==original["payouts"]
            payouts=r["payouts"]
            for name,tickets in list(r.pop("policies").items()):
                assert len(tickets)==len(set(tickets))==10
                assert all(len(set(t.split("-")))==3 and set(t.split("-")) <= original["riders"].keys() for t in tickets)
                for n in BUDGETS:
                    r[(name,n)]=sum(payouts.get(t,0) for t in tickets[:n])
        months[month]=races
    return months


def summarize(s):
    return {**s,"profit":s["payout"]-s["stake"],"roi":100*s["payout"]/s["stake"]}


def best_policy(allowed, policy_stat, default):
    def score(a):
        units, yen = policy_stat[a]
        return yen/units if units>0 else float("-inf")
    if not any(policy_stat[a][0]>0 for a in allowed):
        return default
    return max(allowed,key=score)


def evaluate(by_month, allowed, stage, writer):
    fixed=None
    past={}
    selector_history=defaultdict(Counter)
    overall=defaultdict(Counter)
    month_stats={}
    switches=defaultdict(int)
    prev_choices={}
    anchor=(ANCHOR,6)
    for month,races in sorted(by_month.items()):
        assert all(p<month for p in past)
        grade_keys=sorted({r["grade"] for r in races})
        if month>=WARMUP_END and fixed is None:
            stat={a:(sum(a[1]*100 for rr in past.values() for _ in rr),
                     sum(r[a] for rr in past.values() for r in rr)) for a in allowed}
            fixed=best_policy(allowed,stat,anchor)

        graded=defaultdict(lambda:defaultdict(lambda:[0.,0.]))
        scores={m:defaultdict(lambda:[0.,0.]) for m in METHODS[:3]}
        for previous,older_races in past.items():
            age=index(month)-index(previous)
            decay=2**(-(age-1)/2)
            recency={"expanding":1.,"recent_2_months":float(age<=2),"decay_2_months":decay}
            for r in older_races:
                for a in allowed:
                    stake=a[1]*100
                    yen=r[a]
                    for m,w in recency.items():
                        s=scores[m][a]
                        s[0]+=w*stake
                        s[1]+=w*yen
                    cell=graded[r["grade"]][a]
                    cell[0]+=decay*stake
                    cell[1]+=decay*yen

        choices={m:{g:best_policy(allowed,scores[m],anchor) for g in grade_keys} for m in METHODS[:3]}
        pooled=scores["decay_2_months"]
        grade_choices={}
        for grade in grade_keys:
            smoothed={}
            for a in allowed:
                stake,paid=graded[grade][a]
                pop_stake,pop_paid=pooled[a]
                pseudo_stake=30*a[1]*100 if pop_stake else 0
                smoothed[a]=(stake+pseudo_stake,paid+(pseudo_stake*pop_paid/pop_stake if pop_stake else 0))
            grade_choices[grade]=best_policy(allowed,smoothed,anchor)
        choices["grade_decay"]=grade_choices

        def prior_quality(m):
            stat=selector_history[m]
            return stat["payout"]/stat["stake"] if stat["stake"] else float("-inf")

        chosen_rule=max(METHODS[:4],key=prior_quality)
        choices["online_selector"]=choices[chosen_rule]
        current=defaultdict(Counter)
        for r in races:
            grade=r["grade"]
            actions={m:choice[grade] for m,choice in choices.items()}
            if fixed:
                actions["frozen"]=fixed
                actions["frozen_same_stakes"]=(fixed[0],actions["online_selector"][1])
            for m,a in actions.items():
                payout=r[a]
                current[m].update(races=1,stake=100*a[1],payout=payout,hits=int(payout>0),points=a[1])
                if month>=WARMUP_END:
                    writer.writerow([stage,month,m,r["id"],r["date"],grade,*a,payout])
        if month>=WARMUP_END:
            for m,c in current.items():
                overall[m].update(c)
            for g,action in choices["online_selector"].items():
                if g in prev_choices and prev_choices[g]!=action:
                    switches[g]+=1
                prev_choices[g]=action
            month_stats[month]={"rule":chosen_rule,"choices":choices,"results":{m:summarize(s) for m,s in current.items()}}
        for m in METHODS[:4]:
            selector_history[m].update(current[m])
        past[month]=races
    return {"frozen_policy":fixed,"overall":{m:summarize(s) for m,s in overall.items()},
            "by_month":month_stats,"switches_by_grade":dict(switches)}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--dataset",required=True,type=Path)
    cli.add_argument("--predictions",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    by_month=read_predictions(args.dataset,args.predictions)
    expected=[f"2025-{m:02}" for m in range(7,13)]+[f"2026-{m:02}" for m in range(1,13)]
    assert list(by_month)==expected
    first=next(iter(by_month.values()))[0]
    actions=sorted(k for k in first if isinstance(k,tuple))
    assert len(actions)==40 and all(set(k for k in r if isinstance(k,tuple))==set(actions)
                                    for rs in by_month.values() for r in rs)
    args.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(args.out/"adaptive_decisions.csv.gz","wt",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["mode","month","selector","race_id","date","grade","ranking_policy","points","payout"])
        metrics={name:evaluate(by_month,[a for a in actions if name=="variable" or a[1]==6],name,writer)
                 for name in ("six","variable")}
    result={"race_counts":{m:len(rs) for m,rs in by_month.items()},"modes":metrics}
    (args.out/"adaptive_metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    for mode,summary in metrics.items():
        print(mode,summary["frozen_policy"],summary["overall"],flush=True)


if __name__=="__main__":
    main()
