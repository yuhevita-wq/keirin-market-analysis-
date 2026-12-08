"""Choose candidates within the development window and audit a later replay."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path

POINTS=(2,4,6,8,10,14,20)
FIRST="2025-10"
DEVELOPMENT="2026-01"
HOLDOUT="2026-07"
AUTUMN="2026-10"


def verify(inputs,root):
    with gzip.open(inputs,"rt",encoding="utf-8") as f:
        source={r["id"]:r for r in map(json.loads,f)}
    expected={r["id"] for r in source.values() if r["date"][:7]>=FIRST}
    seen=set()
    months={}
    for path in sorted(root.rglob("????-??.jsonl.gz")):
        month=path.name[:7]
        assert month not in months
        with gzip.open(path,"rt",encoding="utf-8") as f:
            meta=json.loads(next(f)); rows=list(map(json.loads,f))
        assert month==meta["month"] and meta["train_last"]<month
        excluded={r["id"][:10] for r in rows}
        eligible=[r["date"] for r in source.values() if r["date"]<month and r["id"][:10] not in excluded]
        assert meta["train"]==len(eligible) and meta["train_last"]==max(eligible)
        assert meta["test"]==len(rows)>0
        for row in rows:
            rid=row["id"]; raw=source[rid]
            assert rid not in seen and raw["date"]==row["date"] and row["date"].startswith(month)
            assert raw["grade"]==row["grade"] and raw["payouts"]==row["payouts"]
            seen.add(rid)
            stats={}
            for policy,ordered in row["choices"].items():
                assert len(ordered)==len(set(ordered))==20
                assert all(len(set(t.split("-")))==3 and set(t.split("-"))<=raw["riders"].keys() for t in ordered)
                prizes=[raw["payouts"].get(t,0) for t in ordered]
                for n in POINTS:
                    stats[policy,n]=sum(prizes[:n])
            row["returns"]=stats
        months[month]=rows
    assert seen==expected
    return months


def replay(months):
    first=next(iter(months.values()))[0]
    models=sorted(first["choices"])
    assert len(models)==20
    period=defaultdict(lambda:defaultdict(Counter))
    month_stats={}
    previous=[]
    gate_logs={}
    for month,rows in sorted(months.items()):
        population=defaultdict(Counter)
        sections=defaultdict(Counter)
        for row in previous:
            section=(row["grade"],row["field"],row["max_line"])
            for a,paid in row["returns"].items():
                population[a].update(n=1,yen=paid,hit=int(paid>0))
                sections[section,a].update(n=1,yen=paid,hit=int(paid>0))
        totals=defaultdict(Counter)
        gate_logs[month]=Counter()
        for row in rows:
            section=(row["grade"],row["field"],row["max_line"])
            outcomes=dict(row["returns"])
            for n in POINTS:
                for metric,gate in (("yen","context_return"),("hit","context_hits")):
                    def prior(model):
                        k=(model,n)
                        whole=population[k]; local=sections[section,k]
                        mean=whole[metric]/max(1,whole["n"])
                        return (local[metric]+45*mean)/(local["n"]+45)
                    selected=max(models,key=prior) if previous else "ensemble_finish"
                    outcomes[gate,n]=outcomes[selected,n]
                    gate_logs[month][gate+":"+selected]+=1
            for a,paid in outcomes.items():
                totals[a].update(races=1,stake=a[1]*100,paid=paid,hits=int(paid>0))
        month_stats[month]=totals
        if month>=DEVELOPMENT:
            bucket="development" if month<HOLDOUT else ("summer" if month<AUTUMN else "autumn")
            for a,value in totals.items():
                period[bucket][a].update(value)
                if month>=HOLDOUT:
                    period["holdout"][a].update(value)
        previous.extend(rows)
    return period,month_stats,gate_logs


def scored(stat):
    return {**stat,"roi":stat["paid"]/stat["stake"]*100,"profit":stat["paid"]-stat["stake"]}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--input",required=True,type=Path)
    cli.add_argument("--forecasts",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    months=verify(args.input,args.forecasts)
    periods,monthly,gates=replay(months)
    dev=periods["development"]
    ranked=sorted(dev,key=lambda a:scored(dev[a])["roi"],reverse=True)
    shortlist=ranked[:5]
    six=next(a for a in ranked if a[1]==6)
    if six not in shortlist:
        shortlist.append(six)
    sampled=[]
    for a in shortlist:
        phases={s:scored(v[a]) for s,v in periods.items()}
        market_above=all(phases[s]["roi"]>100 for s in ("holdout","summer","autumn"))
        sampled.append({"model":a[0],"points":a[1],"phases":phases,"holdout_consistency_pass":market_above,
                        "by_month":{m:scored(s[a]) for m,s in monthly.items() if m>=DEVELOPMENT}})
    n=len(ranked)
    waterfall={k:{f"{a[0]}|{a[1]}":scored(s) for a,s in values.items()} for k,values in periods.items()}
    action={"candidate_count":n,"months":{m:len(v) for m,v in months.items()},"selected":sampled,
            "all_comparisons":waterfall,"gate_choices":{m:dict(c) for m,c in gates.items()}}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"family_search.json").write_text(json.dumps(action,ensure_ascii=False,indent=2)+"\n")
    lines=["# 決勝戦3連単モデルの探索","",
           f"{n}通りを比較。2026年1〜6月で候補を選び、7月〜12月6日に評価。確定払戻は全額計上。","",
           "| 候補 | 点数 | 選択期間回収率 | 7〜9月 | 10〜12月6日 | 検証全体 | 検証収支 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for row in sampled:
        p=row["phases"]
        lines.append(f"| {row['model']} | {row['points']} | {p['development']['roi']:.2f}% | {p['summer']['roi']:.2f}% | {p['autumn']['roi']:.2f}% | {p['holdout']['roi']:.2f}% | {p['holdout']['profit']:+,}円 |")
    lines+=["",f"基準を通過した候補数 {sum(r['holdout_consistency_pass'] for r in sampled)}"]
    (args.out/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)
    print("AUDITED",len(months),sum(map(len,months.values())),len(sampled),flush=True)


if __name__=="__main__":
    main()
