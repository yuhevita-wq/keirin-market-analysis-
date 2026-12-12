"""Read-only canonical archive audit. No repaired dataset or model is produced."""
import itertools,json,math
from collections import defaultdict,Counter
from pathlib import Path
from keirin_data import iter_races,manifest
import market_formulas as mf

def main():
    counts=Counter();stats=defaultdict(lambda:defaultdict(Counter));samples=defaultdict(list);joint=defaultdict(Counter)
    for r in iter_races():
        day=r["features"]["race"]["race_date"];month=day[:7];counts[month]+=1
        n=len(r["features"]["entries"]);keys,_=mf.geometry(n)
        for m,book in r["final_odds"].items():
            pay=r["labels"]["payout_yen"][m];expected={"-".join(map(str,k)) for k in keys[m]}
            assert set(book)==expected,(r["race_id"],m)
            perms=list(itertools.permutations(range(3 if m=="3rentan" else 2))) if m in ("3rentan","2shatan","2wakutan") else [tuple(range(3 if m=="3renpuku" else 2))]
            for win,yen in pay.items():
                if float(yen)<=0:continue
                k=win.split("-");matches=[];vals={}
                for p in perms:
                    name="".join(str(i+1) for i in p);key="-".join(k[i] for i in p);lo,hi=map(float,book[key]);y=float(yen)/100
                    delta=max(lo-y,y-hi,0)
                    vals[name]=[key,lo,hi]
                    for group in ("ALL",day[:4],month):
                        s=stats[(group,m)][name];s["n"]+=1;s["exact"]+=int(delta<1e-7);s["within_10_yen"]+=int(delta<=.10000001);s["within_1pct"]+=int(delta<=.01*y+1e-7);s["above_20pct"]+=int(delta>.2*y+1e-7)
                    if delta<1e-7:matches.append(name)
                joint[m]["/".join(matches) or "NONE"]+=1
                if len(samples[m])<20:
                    samples[m].append({"race_id":r["race_id"],"date":day,"winning":win,"payout_yen":yen,"permutations":vals,"exact":matches})
        if sum(counts.values())%10000==0:print("READ",sum(counts.values()),flush=True)
    assert sum(counts.values())==manifest()["complete_races"]
    out={"source_commit":"e96c5f355f460b9a3cf6db99109bec46aea68791","read":sum(counts.values()),"counts":dict(counts),"statistics":{g+"/"+m:{p:dict(v) for p,v in s.items()} for (g,m),s in stats.items()},"joint_matches":{m:dict(v) for m,v in joint.items()},"examples":dict(samples),"note":"Outcome-only alignment audit. A mapping must be validated on all groups and independent source before repair; no per-race permutation based on results."}
    d=Path("ordered-odds-audit");d.mkdir(exist_ok=True);(d/"report.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print("ALL",json.dumps({m:{p:dict(v) for p,v in s.items()} for (g,m),s in stats.items() if g=="ALL"}),flush=True)
if __name__=="__main__":main()
