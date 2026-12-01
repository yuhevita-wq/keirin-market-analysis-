"""Final inventory of frozen 54-rule specialist research.
No training, no payout-driven combination, no new thresholds.
Compare actual historical outputs; preserve rule identities.
"""
from rule_specialists import instances, design, score
from combination_learning import action_table
from frozen_recurrence import load_unseen, stats
from fresh_outcome_model import Net, load
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import torch,json,gzip,hashlib,joblib,shutil,itertools,sys,sklearn,scipy
ROOT=Path(__file__).resolve().parent
OUT=Path("capital-final-rule-inventory")
P20=Path("phase20-archive")
P23=Path("phase23-archive")
def sig(r):
    return (r["race_id"],tuple(sorted((t["market"],tuple(t["ticket"])) for t in r["tickets"])))
def evaluate(rows,net,state,rules,bundle,labels):
    t=action_table(rows,net,np.array(state["mu"]),np.array(state["sd"]),rules)
    d=instances(t);del t
    ids=d["rule"];dates=d["dates"]
    z=np.clip(bundle["scaler"].transform(d["x"]),-8,8)
    scores={}
    for mode in ("shared","independent","partial"):
        A=design(z,ids,mode)
        for kind in ("direct","hurdle"):
            key=mode+"_"+kind
            scores[key]=score(A,bundle["models"][key],kind)[0]
    result={};sets={}
    for label,mask in labels(dates).items():
        result[label]={};sets[label]={}
        for j in range(54):
            ix=np.flatnonzero(mask&(ids==j));cfg=bundle["selected"][j]
            selected=ix if cfg["model"]=="unchanged" else ix[scores[cfg["model"]][ix]>=cfg["cut"]]
            original=[d["actions"][i] for i in ix];chosen=[d["actions"][i] for i in selected]
            result[label][j+1]={"original":stats(original),"specialist":stats(chosen)}
            sets[label][j+1]={"original":set(map(sig,original)),"specialist":set(map(sig,chosen))}
    return result,sets
def overlap(sets,active):
    out=[];exact=[]
    for a,b in itertools.combinations(active,2):
        per={}
        for period,by in sets.items():
            pair={}
            for kind in ("original","specialist"):
                x,y=by[a][kind],by[b][kind];i=len(x&y);u=len(x|y)
                pair[kind]={"a":len(x),"b":len(y),"intersection":i,"union":u,
                            "jaccard":i/u if u else None,"identical":x==y}
            per[period]=pair
        n=sum(v["specialist"]["union"] for v in per.values())
        inter=sum(v["specialist"]["intersection"] for v in per.values())
        j=inter/n if n else 0.
        eq=n>=10 and all(v["specialist"]["identical"] for v in per.values())
        row={"a":a,"b":b,"pooled_specialist_jaccard":j,"identical_all_audited_periods":eq,"periods":per}
        if eq:exact.append([a,b])
        if j>=.75 or [a,b] in [[15,16],[19,21],[44,45]]:out.append(row)
    return sorted(out,key=lambda r:-r["pooled_specialist_jaccard"]),exact
def groups(active,exact):
    parent={n:n for n in active}
    def root(n):
        while parent[n]!=n:n=parent[n]
        return n
    for a,b in exact:
        ra,rb=root(a),root(b)
        if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
    by=defaultdict(list)
    for n in active:by[root(n)].append(n)
    return list(by.values())
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);OUT.mkdir(exist_ok=True)
    registry=json.loads((ROOT/"active_rule_registry.json").read_text(encoding="utf8"))
    raw=(P20/"frozen_rules.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==registry["source"]["phase20_frozen_rules_sha256"]
    rules=json.loads(raw)["variants"]["all_recurring"];assert len(rules)==54
    active=registry["active_rule_numbers"];paused=registry["paused_rule_numbers"];reserve=registry["reserve_rule_numbers"]
    assert len(active)==44 and sorted(active+paused+reserve)==list(range(1,55))
    state=torch.load(P20/"frozen_model.pt",map_location="cpu",weights_only=True)
    net=Net(state["mode"]);net.load_state_dict(state["state_dict"])
    bundle=joblib.load(P23/"specialists.joblib");prev=json.loads((P23/"summary.json").read_text(encoding="utf8"))
    assert len(bundle["selected"])==54
    rows,audit,cov=load_unseen();assert len(rows)==46322
    results,sets=evaluate(rows,net,state,rules,bundle,lambda d:{"2023_H1":d<"2023-07-01","2023_H2":(d>="2023-07-01")&(d<"2024-01-01"),"2024":d>="2024-01-01"})
    # Verify exact phase23 selected membership counts and payout totals.
    checks=0
    for r in prev["rules"]:
        n=r["number"]
        for period,key in (("2023_H2","validation"),("2024","test")):
            a=results[period][n]["specialist"];b=r["selected"][key]
            assert (a["races"],a["payout"])==(b["races"],b["payout"]),(n,period,a,b)
            checks+=1
    print("INVENTORY_REPLAY",checks,"OK",flush=True)
    del rows
    rows,_,_=load();rows=[r for r in rows if "2025-10-01"<=r[0]<"2026-11-01"]
    more,msets=evaluate(rows,net,state,rules,bundle,lambda d:{"2025_Q4":d<"2026-01-01","2026_H1":(d>="2026-01-01")&(d<"2026-07-01"),"2026_H2_available":d>="2026-07-01"})
    results.update(more);sets.update(msets)
    pairs,exact=overlap(sets,active);aliases=groups(active,exact)
    statuses={n:("active" if n in active else "reserve" if n in reserve else "paused") for n in range(1,55)}
    final=dict(registry,status="audited_research_inventory",effective_reporting_groups=len(aliases),
        exact_output_groups=[g for g in aliases if len(g)>1],
        near_overlap_pairs=[p for p in pairs if not p["identical_all_audited_periods"]],
        replay_checks=checks,periods=list(results),model_retrained=False,
        notes=["Alias groups are historical output equivalence only, not universal rule equivalence.",
               "Different ticket sets remain separate; no performance aggregation or purchase selection.",
               "All periods have been explored. Inventory is not a fresh prospective test."])
    final["overlap_policy"]["status"]="audited"
    final["overlap_policy"]["actual_output_groups"]=aliases
    (OUT/"final_registry.json").write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding="utf8")
    for name,p in (("frozen_rules.json",P20/"frozen_rules.json"),("frozen_model.pt",P20/"frozen_model.pt"),("specialists.joblib",P23/"specialists.joblib"),("phase23_summary.json",P23/"summary.json")):
        shutil.copy2(p,OUT/name)
    for name in ("rule_specialists.py","combination_learning.py","frozen_recurrence.py","fresh_outcome_model.py","discovery_library.py","reach_policy.py","exploratory_200.py","rider_line.py","final_rule_inventory.py","active_rule_registry.json"):
        p=ROOT/name
        if p.is_file():
            (OUT/"source").mkdir(exist_ok=True);shutil.copy2(p,OUT/"source"/name)
    inventory=[]
    for n,r in enumerate(rules,1):
        inventory.append(dict(number=n,status=statuses[n],market=r["market"],points=r["points"],rule=r["rule"],
          specialist=bundle["selected"][n-1],periods={p:rr[n] for p,rr in results.items()}))
    (OUT/"inventory.json").write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding="utf8")
    with gzip.open(OUT/"output_signatures.jsonl.gz","wt",encoding="utf8") as f:
        for period,by in sets.items():
            for n,ss in by.items():
                for kind,values in ss.items():
                    for race,tickets in sorted(values):f.write(json.dumps(dict(period=period,number=n,kind=kind,race_id=race,tickets=tickets),ensure_ascii=False)+"\n")
    print("INVENTORY_COUNTS",json.dumps(dict(active=len(active),paused=len(paused),reserve=len(reserve),reporting_groups=len(aliases),exact_groups=final["exact_output_groups"],near_pairs=len(final["near_overlap_pairs"])),ensure_ascii=False),flush=True)
    print("INVENTORY_OVERLAPS",json.dumps(pairs[:20],ensure_ascii=False),flush=True)
    print("INVENTORY_PERIODS",json.dumps({p:{"active_rules":sum(rr[n]["specialist"]["races"]>0 for n in active),"positive_rules":sum((rr[n]["specialist"].get("roi") or 0)>=1 for n in active)} for p,rr in results.items()},ensure_ascii=False),flush=True)
    (OUT/"environment.json").write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,torch=str(torch.__version__),sklearn=sklearn.__version__,scipy=scipy.__version__,joblib=joblib.__version__),indent=2),encoding="utf8")
    manifest={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob("*")) if p.is_file()}
    (OUT/"sha256_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
if __name__=="__main__":main()
