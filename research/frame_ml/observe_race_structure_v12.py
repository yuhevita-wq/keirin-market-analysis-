"""V12: observe actual line-level race structures, not ticket scores.
No probability-model fitting, no purchase decisions, no pair enumeration as a
prediction task. Odds are used only as an independent market benchmark for
observed structural events. 2021-24 discovery, 2025 H1 descriptive replication.
"""
import json,os,re,zipfile
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import train_v1 as v1
import train_odds_v4 as v4
import final_study_v5 as v5
OUT=Path("research/frame_ml/output_v12_race_structure")
OUT.mkdir(parents=True,exist_ok=True)
CUT="2025-07-01"
QC=Counter()
REQ=["score","b_count","s_count","nige_count","makuri_count","sashi_count","mark_count","win_rate","top2_rate","top3_rate"]
def raw_features(r,e):
    line=v1.get_line(r)
    if not line or str(r.get("line_status","")).strip().lower()!="published":QC["line_missing"]+=1;return None
    vals={c:{k:v1.num(e[c].get(k)) for k in REQ} for c in e}
    if any(not np.isfinite(x) for row in vals.values() for x in row.values()):QC["ability_missing"]+=1;return None
    groups=defaultdict(list)
    for c,(i,p,n) in line.items():groups[i].append(c)
    groups={i:sorted(cs,key=lambda c:line[c][1]) for i,cs in groups.items()}
    return {"line":line,"groups":groups,"riders":vals,"race_type":v1.norm(r.get("race_type","")),"venue":str(r["race_id"])[:2]}
def records():
    # Reuse existing paid-frame cohort and strict official pair verification.
    # The hook retains raw line and role information rather than pair features.
    v1.features=raw_features
    rs=[r for r in v1.records() if r["day"]<CUT]
    ids={r["rid"] for r in rs}
    third={};conflicts=set()
    for path in v1.source_paths():
        z=zipfile.ZipFile(path) if path.suffix==".zip" else path
        try:p=v1.load_csv(z,"payouts.csv")
        finally:
            if isinstance(z,zipfile.ZipFile):z.close()
        p=p[p["race_id"].isin(ids)&(p["status"]=="paid")&(p["ticket_type"]=="3連単")]
        for r in p.to_dict("records"):
            s=v1.norm(r["combination"])
            if not re.fullmatch(r"[1-9]\s*[-－−→–]\s*[1-9]\s*[-－−→–]\s*[1-9]",s):continue
            c=tuple(map(int,re.findall(r"\d",s)));rid=r["race_id"]
            if len(set(c))!=3:continue
            if rid in third and third[rid]!=c:conflicts.add(rid)
            third[rid]=c
    for r in rs:
        c=v1.PAIRS[r["labels"][0]]
        t=third.get(r["rid"])
        r["finish"]=t if t and t[:2]==c and r["rid"] not in conflicts else c
        QC["official_top3_verified" if len(r["finish"])==3 else "top2_only"]+=1
    return rs
def role(r,c):
    _,p,n=r["f"]["line"][c]
    return "solo" if n==1 else "leader" if p==1 else "second" if p==2 else "third_or_later"
def topology(r):
    return "-".join(map(str,sorted(map(len,r["f"]["groups"].values()),reverse=True)))
def line_order(r,key):
    f=r["f"];g=f["groups"];v=f["riders"]
    if key=="leader_score":metric=lambda cs:v[cs[0]]["score"]
    elif key=="leader_b":metric=lambda cs:v[cs[0]]["b_count"]
    elif key=="mean_score":metric=lambda cs:np.mean([v[c]["score"] for c in cs])
    else:metric=lambda cs:max(v[c]["score"] for c in cs)
    # Equal ranks stay tied, never privilege line display order or car number.
    values={i:float(metric(cs)) for i,cs in g.items()}
    ranks={i:1+sum(w>v for w in values.values()) for i,v in values.items()}
    return values,ranks
def describe(r):
    f=r["f"];g=f["groups"];v=f["riders"];lm=f["line"];a,b=r["finish"][:2]
    wa,wb=lm[a][0],lm[b][0]
    ranks={key:line_order(r,key)[1] for key in ("leader_score","leader_b","mean_score","max_score")}
    # Compare the two highest-B leaders; ties retained and marked ambiguous.
    candidates=[i for i,cs in g.items() if len(cs)>1]
    ranked=sorted(candidates,key=lambda i:v[g[i][0]]["b_count"],reverse=True)
    contest=None
    if len(ranked)>=3:
        i,j=ranked[:2];x,z=v[g[i][0]],v[g[j][0]]
        if z["b_count"]>v[g[ranked[2]][0]]["b_count"]:
            contest={"b_gap":abs(x["b_count"]-z["b_count"]),"score_gap":abs(x["score"]-z["score"]),
               "leaders_b_mean":(x["b_count"]+z["b_count"])/2,"third_line_wins":wa not in (i,j),
               "both_top_lines_miss_top2":wa not in (i,j) and wb not in (i,j),
               "two_top_lines":(i,j)}
    d={"r":r,"topology":topology(r),"winner_role":role(r,a),"second_role":role(r,b),"same_line":wa==wb,
       "winner_line_size":lm[a][2],"winner_line_ranks":{key:q[wa] for key,q in ranks.items()},"contest":contest}
    if len(r["finish"])==3:
        c=r["finish"][2];wc=lm[c][0]
        d["top3_line_count"]=len({wa,wb,wc})
        d["top3_structure"]="same_line_3" if wa==wb==wc else "three_lines" if len({wa,wb,wc})==3 else "two_lines"
    return d
def summary(ds):
    n=len(ds)
    if not n:return {"races":0}
    top3=[d for d in ds if "top3_structure" in d]
    def counts(key):return dict(Counter(str(d[key]) for d in ds))
    return {"races":n,"same_line_top2_count":sum(d["same_line"] for d in ds),
        "same_line_top2_pct":100*sum(d["same_line"] for d in ds)/n,
        "winner_role":counts("winner_role"),"second_role":counts("second_role"),
        "same_line_role_pairs":dict(Counter(d["winner_role"]+"-"+d["second_role"] for d in ds if d["same_line"])),
        "cross_line_role_pairs":dict(Counter(d["winner_role"]+"-"+d["second_role"] for d in ds if not d["same_line"])),
        "winner_line_size":counts("winner_line_size"),
        "winner_line_rank":{key:dict(Counter(str(d["winner_line_ranks"][key]) for d in ds)) for key in ("leader_score","leader_b","mean_score","max_score")},
        "verified_top3":len(top3),"top3_structure":dict(Counter(d["top3_structure"] for d in top3))}
def market_events(d,books):
    r=d["r"];o=np.array(books[r["rid"]]["2shatan"],float);p=o**-1;p/=p.sum()
    lm=r["f"]["line"];a,b=r["finish"][:2]
    vals,ranks=line_order(r,"leader_score")
    events={"same_line_top2":lambda x,y:lm[x][0]==lm[y][0],
        "leader_wins":lambda x,y:role(r,x)=="leader",
        "second_role_wins":lambda x,y:role(r,x)=="second",
        "solo_wins":lambda x,y:role(r,x)=="solo",
        "highest_leader_score_line_wins":lambda x,y:ranks[lm[x][0]]==1,
        "same_line_leader_second":lambda x,y:lm[x][0]==lm[y][0] and role(r,x)=="leader" and role(r,y)=="second",
        "same_line_second_leader":lambda x,y:lm[x][0]==lm[y][0] and role(r,x)=="second" and role(r,y)=="leader"}
    if d["contest"] is not None:
        ii=d["contest"]["two_top_lines"]
        events["outside_two_highest_B_lines_wins"]=lambda x,y:lm[x][0] not in ii
    return {name:(float(sum(p[j] for j,(x,y) in enumerate(v1.PAIRS) if func(x,y))),int(func(a,b))) for name,func in events.items()}
def event_summary(ds,books):
    by=defaultdict(list)
    for d in ds:
        if d["r"]["rid"] not in books:continue
        for name,t in market_events(d,books).items():by[name].append((d["r"]["day"],*t))
    out={}
    for name,arr in by.items():
        a=np.array([(p,y) for _,p,y in arr]);n=len(a)
        days=np.array([t for t,_,_ in arr]);unique=np.unique(days)
        size=np.array([(days==day).sum() for day in unique])
        gap=np.array([(a[days==day,1]-a[days==day,0]).sum() for day in unique])
        rng=np.random.default_rng(42);i=rng.integers(0,len(unique),size=(2000,len(unique)))
        draws=100*gap[i].sum(1)/size[i].sum(1)
        out[name]={"races":n,"market_expected_pct":100*float(a[:,0].mean()),"actual_pct":100*float(a[:,1].mean()),
            "actual_minus_market_pp":100*float((a[:,1]-a[:,0]).mean()),"day_cluster_gap95_pp":[float(x) for x in np.quantile(draws,[.025,.975])]}
    return out
def main():
    rs=records();ds=[describe(r) for r in rs]
    disc=[d for d in ds if d["r"]["day"]<"2025-01-01"]
    rep=[d for d in ds if d["r"]["day"]>="2025-01-01"]
    assert len(disc)>1000 and len(rep)>300
    # Data-derived bins fixed on discovery sample. Compare same topology to
    # avoid mistaking different numbers of lines for an interaction.
    c=[d["contest"] for d in disc if d["contest"]]
    assert len(c)>100
    bq=float(np.median([d["b_gap"] for d in c]));sq=float(np.median([d["score_gap"] for d in c]))
    # Market is an independent descriptive reference; no EV or purchases.
    target=[r for r in rs if r["day"]>="2023-01-01"]
    raw,cov=v4.archive_join(target)
    fixed={"chosen_using_2023":{k:{"transform":"transpose" if k in ("2wakutan","2shatan") else "identity"} for k in v4.MARKETS}}
    books=v5.corrected(raw,fixed);del raw
    for r in target:
        if r["rid"] in books:
            assert abs(books[r["rid"]]["2wakufuku"][r["labels"][2]]*100-r["payout"][1])<=1
    report={"status":"COMPLETE","protocol":{"discovery":"2021-24","replication":"2025 H1",
         "market_reference":"2023-25 H1 final odds normalized, not purchase prices in this study",
         "observed":"official top2/top3, published line, pre-race card attributes",
         "not_observed":"actual mid-race lead changes, fights or tactics; association is not causation",
         "competition_proxy":"two highest-B multi-rider line leaders, strict separation from third; B and score gaps split at discovery medians",
         "no_model_or_purchase_policy":True},"qc":dict(QC),"coverage":cov,
         "contest_discovery_medians":{"b_gap":bq,"score_gap":sq},"periods":{}}
    for label,part in [("2021-24",disc),("2024",[d for d in disc if d["r"]["day"][:4]=="2024"]),("2025H1",rep)]:
        topologies=sorted({d["topology"] for d in part})
        grouped={t:summary([d for d in part if d["topology"]==t]) for t in topologies}
        ct={}
        for topo in topologies:
            subset=[d for d in part if d["topology"]==topo and d["contest"] is not None]
            if not subset:continue
            cells={}
            for b in (False,True):
                for s in (False,True):
                    z=[d for d in subset if (d["contest"]["b_gap"]<=bq)==b and (d["contest"]["score_gap"]<=sq)==s]
                    if not z:continue
                    key=("B_close" if b else "B_far")+"/"+("score_close" if s else "score_far")
                    cells[key]={"races":len(z),"outside_two_wins":sum(d["contest"]["third_line_wins"] for d in z),
                      "outside_two_win_pct":100*sum(d["contest"]["third_line_wins"] for d in z)/len(z),
                      "both_top_lines_miss_top2":sum(d["contest"]["both_top_lines_miss_top2"] for d in z),
                      "market_reference":event_summary(z,books).get("outside_two_highest_B_lines_wins")}
            ct[topo]=cells
        type_groups=defaultdict(list)
        for d in part:type_groups[d["r"]["f"]["race_type"]].append(d)
        report["periods"][label]={"overall":summary(part),"by_topology":grouped,"by_race_type":{t:summary(z) for t,z in type_groups.items()},
            "competition_proxy_by_topology":ct,"market_reference":event_summary(part,books)}
        print("V12_PERIOD",label,json.dumps({"overall":summary(part),"common_topologies":{t:z for t,z in grouped.items() if z["races"]>=100},
           "market_reference":report["periods"][label]["market_reference"],
           "competition_proxy_3_3_3":ct.get("3-3-3",{}),"competition_proxy_3_2_2_2":ct.get("3-2-2-2",{})},ensure_ascii=False),flush=True)
    (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print("V12_COMPLETE",json.dumps({"qc":dict(QC),"medians":report["contest_discovery_medians"]}),flush=True)
if __name__=="__main__":main()
