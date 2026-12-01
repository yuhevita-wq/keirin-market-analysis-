"""Phase20: frozen recurrence-library ensemble, external historical audit.
2023-24 not used by phases15-19; backward time test, not a prospective test.
Rule sets frozen from phase19 before reading external data. No tuning on test.
No wagers or production changes.
"""
from reach_policy import ROOT,MARKETS,FRAME,ORDERED,FIELDS,num,parse_line,norm,key,expected
from discovery_library import policies,feature_table,pack,train,predictions,load
import csv,io,zipfile,json,math,re,itertools,unicodedata,gzip,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
OUT=Path("capital-frozen-recurrence-results")
SRC=Path("phase19-archive")
PERIODS=("2025_Q4","2026_H1","2026_H2_available")
def unseen_sources():
    d=ROOT/"data";ds=[]
    for year in ("2023","2024"):
        ds+=list((d/year/"s_class_f1_all_parts").glob("*"))+[d/year/"s_class_yosen"]
        for name in ("a_class_12","a3_challenge"):
            ds+=list((d/name).glob(year+"*"))
    for p in sorted(set(ds)):
        if all((p/(k+".csv")).is_file() for k in ("races","entries","payouts")):
            def read(k):
                with (p/(k+".csv")).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
            yield str(p.relative_to(ROOT)),{k:read(k) for k in ("races","entries","payouts")}
    zs=[]
    for year in ("2023","2024"):
        zs+=list((d/"grade_races/g1g2").glob("*"+year+"*.zip"))
        zs+=list((d/"grade_races/g3"/year).glob("*.zip"))
    for p in sorted(zs):
        with zipfile.ZipFile(p) as z:
            names=set(z.namelist())
            for r in sorted(names):
                if r.rsplit("/",1)[-1]!="races.csv":continue
                pre=r.rpartition("/")[0];pre=pre+"/" if pre else ""
                if not all(pre+k+".csv" in names for k in ("races","entries","payouts")):continue
                def read(k):
                    with z.open(pre+k+".csv") as f,io.TextIOWrapper(f,encoding="utf-8-sig") as h:return list(csv.DictReader(h))
                yield str(p.relative_to(ROOT))+"!"+pre,{k:read(k) for k in ("races","entries","payouts")}
def load_unseen(): 
    allr={};bad=set();audit=Counter();coverage=defaultdict(Counter)
    for src,data in unseen_sources():
        es=defaultdict(dict);ps=defaultdict(lambda:defaultdict(list))
        meta={r["race_id"]:r for r in data["races"] if "2023-01-01"<=r.get("race_date","")<="2024-12-31"}
        for r in data["entries"]:
            rid=r.get("race_id","")
            if rid not in meta:continue
            try:c=int(r["car_no"])
            except (ValueError,KeyError):continue
            v=np.array([num(r.get(k,"")) for k in FIELDS],np.float32)
            es[rid][c]=(v,norm(r.get("class")))
        for p in data["payouts"]:
            if p.get("race_id") in meta:ps[p["race_id"]][norm(p.get("ticket_type"))].append(p)
        for rid,r in meta.items():
            if rid in bad:continue
            e=es[rid];cars=sorted(e);n=len(cars);typ=norm(r.get("race_type"))
            if n not in (5,6,7,8,9) or cars!=list(range(1,n+1)):audit["incomplete_car_grid"]+=1;continue
            if any(e[c][1].startswith("L") for c in cars) or re.search("女子|ガールズ",typ):continue
            lines=parse_line(r.get("predicted_line_formation","") or "",cars)
            if not lines:audit["missing_line"]+=1;continue
            v=np.stack([e[c][0] for c in cars])
            if not np.isfinite(v[:,0]).all() or min(v[:,0])<=0:audit["missing_score"]+=1;continue
            day=r["race_date"];dt=norm(r.get("deadline") or r.get("start_time"))
            if not re.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?",dt):audit["missing_time"]+=1;continue
            hh,mm,*_=dt.split(":");dt=f"{int(hh):02d}:{int(mm):02d}"
            pay={}
            try:
                for m in MARKETS:
                    rr=ps[rid].get(m,[])
                    if not rr:raise ValueError("missing market")
                    if m in FRAME and n!=9:
                        if not all(x.get("status")=="not_offered" for x in rr):raise ValueError("unexpected frame format")
                        continue
                    d={}
                    for x in rr:
                        if x.get("status")!="paid":raise ValueError("abnormal payout")
                        raw=norm(x.get("combination"))
                        if not re.fullmatch(r"[1-9](?:[-=][1-9]){1,2}",raw):raise ValueError("bad combination")
                        k=key(tuple(map(int,re.split("[-=]",raw))),m in ORDERED)
                        p=int(str(x["payout_yen"]).replace(",",""))
                        if p<100 or p%10 or k in d:raise ValueError("invalid payout")
                        d[k]=p
                    pay[m]=d
                if len(pay["3連単"])!=1:raise ValueError("dead heat")
                finish=next(iter(pay["3連単"]))
                if len(finish)!=3 or len(set(finish))!=3 or not set(finish)<=set(cars):raise ValueError("finish")
                exp=expected(finish,n)
                if any(set(pay[m])!=ex for m,ex in exp.items()):raise ValueError("inconsistent payout markets")
            except (ValueError,KeyError,TypeError):
                audit["missing_or_abnormal_payout_excluded"]+=1;continue
            obj=(day,dt,rid,(cars,v,lines),pay)
            if rid in allr:
                old=allr[rid]
                if old[:2]!=obj[:2] or old[3][0]!=cars or old[3][2]!=lines or not np.allclose(old[3][1],v,equal_nan=True) or old[4]!=pay:
                    allr.pop(rid);bad.add(rid);audit["conflict_excluded"]+=1
                continue
            allr[rid]=obj
        audit["sources"]+=1
    rows=sorted(allr.values(),key=lambda x:x[:3])
    for d,_,_,_,p in rows:
        for m in p:coverage[d[:7]][m]+=1
    audit["usable_races"]=len(rows)
    print("REACH_DATA",json.dumps({"audit":dict(audit),"months":coverage},ensure_ascii=False),flush=True)
    return rows,dict(audit),{d:dict(c) for d,c in coverage.items()}

def freeze():
    with gzip.open(SRC/"cross_period_conditions.jsonl.gz","rt",encoding="utf8") as f:
        rules=[json.loads(l) for l in f]
    assert len(rules)==8514
    def eligible(r,n,roi):
        return all(r["periods"][p]["races"]>=n and r["periods"][p]["roi"]>=roi for p in PERIODS)
    def canonical(r):
        return (r["market"],r["points"],tuple(sorted((x["feature"],x["op"],x["cut"]) for x in r["rule"])))
    def unique(rr):
        out={}
        for r in rr:out.setdefault(canonical(r),r)
        return list(out.values())
    sets={"all_recurring":unique([r for r in rules if eligible(r,10,1.)]),
          "larger_sample":unique([r for r in rules if eligible(r,30,1.)]),
          "high_return":unique([r for r in rules if eligible(r,10,1.5)]),
          "chronological_q4":unique([r for r in rules if r["origin"]=="2025_Q4" and eligible(r,10,1.)])}
    print("FROZEN_RULE_COUNTS",json.dumps({k:len(v) for k,v in sets.items()}),flush=True)
    assert len(sets["all_recurring"]) in (53,54)
    assert len(sets["high_return"])==2
    # Primary is union of all recurring records, not selected on outside test.
    payload={"primary":"all_recurring","variants":sets,"aggregation":"union of unique (market,ticket) per race; 100 yen per distinct ticket; no financial optimization",
             "research_only":True,"selection_periods":list(PERIODS)}
    raw=json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)
    (OUT/"frozen_rules.json").write_text(raw,encoding="utf8")
    print("FROZEN_RULE_SHA256",hashlib.sha256(raw.encode()).hexdigest(),flush=True)
    return sets
def masks_for(rr,X,ps,ns):
    out=[]
    for r in rr:
        v=ps[r["market"],r["points"]];m=v["ok"].copy()
        for z in r["rule"]:
            j=ns.index(z["feature"]);a=(X[:,j] if j<X.shape[1] else v["x"][:,j-X.shape[1]]).astype(np.float64);c=z["cut"]
            if z["op"]=="le":m&=a<=c
            elif z["op"]=="ge":m&=a>=c
            elif z["op"]=="gt":m&=a>c
            else:raise ValueError(z["op"])
        out.append(np.flatnonzero(m))
    return out
def ledger(rows,rr,masks,ps):
    acts=defaultdict(set);votes=Counter()
    for r,ids in zip(rr,masks):
        m,k=r["market"],r["points"];v=ps[m,k]
        for i in ids:
            i=int(i);votes[i]+=1
            acts[i].update((m,tuple(t)) for t in v["tickets"][i])
    result=[];mix=defaultdict(lambda:[0,0])
    for i in sorted(acts):
        day,dt,rid,card,pay=rows[i];tickets=acts[i];cost=100*len(tickets)
        cash=sum(pay[m].get(t,0) for m,t in tickets)
        for m,t in tickets:
            mix[m][0]+=100;mix[m][1]+=pay[m].get(t,0)
        result.append(dict(day=day,time=dt,race_id=rid,stake=cost,payout=cash,
            rules=votes[i],tickets=[dict(market=m,ticket=t) for m,t in sorted(tickets)]))
    return result,{m:dict(stake=x[0],payout=x[1],roi=x[1]/x[0]) for m,x in mix.items()}
def stats(a):
    if not a:return dict(races=0,stake=0,payout=0,roi=None)
    cost=np.array([r["stake"] for r in a],np.int64);p=np.array([r["payout"] for r in a],np.int64)
    path=np.r_[0,np.cumsum(p-cost)];dd=np.maximum.accumulate(path)-path
    days=defaultdict(int);run=longest=0
    for r in a:
        days[r["day"]]+=r["payout"]-r["stake"]
        run=run+1 if r["payout"]==0 else 0;longest=max(longest,run)
    return dict(races=len(a),stake=int(cost.sum()),payout=int(p.sum()),net=int(path[-1]),roi=float(p.sum()/cost.sum()),
        hits=int((p>0).sum()),hit_rate=float((p>0).mean()),mean_tickets=float(cost.mean()/100),
        max_tickets=int(cost.max()/100),max_drawdown_yen=int(dd.max()),max_cumulative_deficit_yen=int(-path.min()),
        worst_day_yen=int(min(days.values())),longest_miss=longest,
        roi_without_biggest=float((p.sum()-p.max())/cost.sum()),biggest_payout=int(p.max()))
def evaluate(label,rr,sets,model,mu,sd):
    if not rr:return {"races":0,"status":"NO_DATA"}
    d=pack(rr,mu,sd);p=predictions(model,d);names,X=feature_table(rr,d,p)
    ps=policies(rr,p);ns=names+["portfolio_top","portfolio_sum","portfolio_last","portfolio_gap","market_probability_std","candidate_count"]
    out={"races":len(rr),"variants":{}}
    with gzip.open(OUT/(label+"_ledger.jsonl.gz"),"wt",encoding="utf8") as f:
        for name,rules in sets.items():
            masks=masks_for(rules,X,ps,ns);a,mix=ledger(rr,rules,masks,ps)
            res=stats(a);res["market_mix"]=mix;res["by_month"]={m:stats([r for r in a if r["day"].startswith(m)]) for m in sorted(set(r["day"][:7] for r in a))}
            res["active_rules"]=sum(len(i)>0 for i in masks)
            out["variants"][name]=res
            for r in a:f.write(json.dumps(dict(variant=name,**r),ensure_ascii=False)+"\n")
            print("FROZEN_RESULT",label,name,json.dumps({k:v for k,v in res.items() if k!="by_month"},ensure_ascii=False),flush=True)
    return out
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);OUT.mkdir(exist_ok=True)
    sets=freeze()
    rows,audit,cov=load()
    fit=[r for r in rows if "2025-01-01"<=r[0]<"2025-09-01"]
    dev=[r for r in rows if "2025-09-01"<=r[0]<"2025-10-01"]
    raw=np.concatenate([r[3][1] for r in fit]);mu=np.nan_to_num(np.nanmedian(raw,axis=0))
    sd=np.nan_to_num(np.maximum(np.nanstd(raw,axis=0),.01),nan=1.)
    model,_=train("line_attention",pack(fit,mu,sd),pack(dev,mu,sd),17)
    torch.save(dict(mode="line_attention",state_dict=model.state_dict(),mu=mu.tolist(),sd=sd.tolist()),OUT/"frozen_model.pt")
    # Freeze rule list and network before any external historical rows read.
    # Replay archived origin counts and payouts on each rule to verify model.
    for period,lo,hi in (("2025_Q4","2025-10-01","2026-01-01"),("2026_H1","2026-01-01","2026-07-01"),("2026_H2_available","2026-07-01","2026-11-01")):
        rr=[r for r in rows if lo<=r[0]<hi];d=pack(rr,mu,sd);p=predictions(model,d)
        names,X=feature_table(rr,d,p);ps=policies(rr,p);ns=names+["portfolio_top","portfolio_sum","portfolio_last","portfolio_gap","market_probability_std","candidate_count"]
        rules=sets["all_recurring"];masks=masks_for(rules,X,ps,ns)
        for r,ix in zip(rules,masks):
            expected=r["periods"][period];assert len(ix)==expected["races"]
            assert int(ps[r["market"],r["points"]]["paid"][ix].sum())==expected["payout"]
        print("FROZEN_REPLAY",period,len(rules),"OK",flush=True)
    # External historical dates earlier than training. Not a forward holdout.
    extra,extra_audit,extra_cov=load_unseen()
    assert not (set(r[2] for r in rows)&set(r[2] for r in extra))
    print("FROZEN_EXTERNAL",json.dumps(dict(races=len(extra),audit=extra_audit,coverage=extra_cov),ensure_ascii=False),flush=True)
    results={}
    for label,lo,hi in (("2023","2023-01-01","2024-01-01"),("2024","2024-01-01","2025-01-01"),("2023_2024","2023-01-01","2025-01-01")):
        rr=[r for r in extra if lo<=r[0]<hi]
        results[label]=evaluate(label,rr,sets,model,mu,sd)
    (OUT/"summary.json").write_text(json.dumps(dict(status="COMPLETE",primary="all_recurring",rule_counts={k:len(v) for k,v in sets.items()},
       results=results,external_audit=extra_audit,external_coverage=extra_cov,real_wagers=False,research_only=True,
       limitations=["2023-24 was excluded from phases15-19 but may have been used in other prior project research; backward historical test, not prospective.",
        "Only existing sources with consistent line, rider and payout data included; no claim of complete national coverage.",
        "Rules frozen from three already mined periods; no modification after reading external outcomes.",
        "Union of unique market/ticket per race, not optimized race or staking policy. Multiple markets and variable ticket count.",
        "No November 2026 forward test available here; no future profit claim or production changes." ]),ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
