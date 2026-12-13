"""V4: interpretable race/line interaction discovery, no odds or payouts.
Each rule is a concrete pre-race signature; a rule only predicts if exactly
one rider in that race matches. No model confidence or top-percent gate.
"""
import sys,json,math,itertools,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"first_place_market_v2"))
from raw_features import ROOT,load,num,norm
OUT=ROOT/"results/first_place_mechanism_v4";OUT.mkdir(parents=True,exist_ok=True)
TRAIN_START="2025-04-01";TRAIN_END="2026-01-01";VAL_END="2026-07-01"
def finite(v):return np.isfinite(v)
def binv(v,cuts):
    if not finite(v):return "unknown"
    return str(int(np.searchsorted(cuts,v,side="right")))
def rank(v,arr):
    if not finite(v) or not all(finite(x) for x in arr):return "unknown"
    k=1+sum(x>v for x in arr)
    return str(k) if k<=3 else "4+"
def avg(a):
    a=[x for x in a if finite(x)]
    return sum(a)/len(a) if a else np.nan
def gap(a,b):return a-b if finite(a) and finite(b) else np.nan
def maxv(a):
    a=[x for x in a if finite(x)]
    return max(a) if a else np.nan
def history_label(st,prior=.15):
    n,w=st
    if n<5:return "unknown"
    return binv((w+4*prior)/(n+4),(.12,.22,.35,.5))
def pair_label(st):
    n,w=st
    if n<3:return "unknown"
    return binv((w+2)/(n+4),(.35,.5,.65))
def method(r):
    s=[r[k] for k in ("nige_count","makuri_count","sashi_count","mark_count")]
    if not all(finite(x) for x in s) or sum(s)<=0:return "unknown"
    m=max(s)
    if s.count(m)>1:return "mixed"
    return ("escape","sprint","pass","mark")[s.index(m)]
def frame(days):
    hist=defaultdict(lambda:[0,0]);duel=defaultdict(lambda:[0,0]);partner=defaultdict(lambda:[0,0]);last={}
    rec=[];universe=[]
    for day,races in sorted(days.items()):
        for rs in races:
            rid=rs[0]["race_id"];n=len(rs);cls=Counter(r["cls"] for r in rs).most_common(1)[0][0]
            complete=all(r["line_id"] and finite(num(r["line_position"])) for r in rs)
            lines=defaultdict(list)
            if complete:
                for r in rs:lines[r["line_id"]].append(r)
                complete=all(sorted(num(x["line_position"]) for x in a)==list(range(1,len(a)+1)) for a in lines.values())
            structure="-".join(map(str,sorted(map(len,lines.values()),reverse=True))) if complete else "unknown"
            leads=[min(a,key=lambda x:num(x["line_position"])) for a in lines.values()] if complete else []
            if day>=TRAIN_START:
                universe.append(dict(race_id=rid,date=day,cls=cls,stage=rs[0]["stage"],grade=rs[0]["grade"]))
            for r in rs:
                if day<TRAIN_START:continue
                opp=[x for x in rs if x is not r]
                k=r["key"];pos=num(r["line_position"])
                role=("solo" if len(lines[r["line_id"]])==1 else "lead" if pos==1 else "second" if pos==2 else "rear") if complete else "unknown"
                allies=[x for x in lines[r["line_id"]] if x is not r] if complete else []
                leader=next((x for x in allies if num(x["line_position"])==1),None)
                behind=next((x for x in allies if num(x["line_position"])==pos+1),None)
                rivals=[x for x in leads if x["line_id"]!=r["line_id"]] if complete else []
                strongest=max(opp,key=lambda x:x["score"] if finite(x["score"]) else -math.inf)
                best_rival=max(rivals,key=lambda x:x["score"] if finite(x["score"]) else -math.inf) if rivals else None
                sc=r["score"]; b=r["b_count"]; wr=r["win_rate"]; mt=method(r)
                h=hist[("overall",k)];hs=hist[("stage",k,r["stage"])];hc=hist[("class",k,r["cls"])]
                past=last.get(k)
                # same-day history is excluded by the barrier below
                ownrate=(h[1]+2)/(h[0]+12)
                stage_delta=(hs[1]+8*ownrate)/(hs[0]+8)-ownrate if hs[0]>=5 and h[0]>=10 else np.nan
                pp=[duel[(k,x["key"])] for x in opp];known=[(w+2)/(nn+4) for nn,w in pp if nn>=3]
                leader_b=leader["b_count"] if leader else np.nan
                leader_score=leader["score"] if leader else np.nan
                rival_b=maxv([x["b_count"] for x in rivals])
                own_attack=sum(r[a] for a in ("nige_count","makuri_count")) if all(finite(r[a]) for a in ("nige_count","makuri_count")) else np.nan
                d=dict(race_id=rid,date=day,car=int(r["car_no"]),name=r["player_name"],y=r["win"],
                       stage=r["stage"],grade=r["grade"],cls=cls,field=str(n),
                       structure=structure,role=role,style=norm(r["style"]) or "unknown",method=mt,
                       score_rank=rank(sc,[x["score"] for x in rs]),
                       win_rank=rank(wr,[x["win_rate"] for x in rs]),
                       b_rank=rank(b,[x["b_count"] for x in rs]),
                       score_gap=binv(gap(sc,maxv([x["score"] for x in opp])),(-8,-4,-2,0,2,5,8)),
                       win_gap=binv(gap(wr,maxv([x["win_rate"] for x in opp])),(-20,-10,-5,0,5,10,20)),
                       b_gap=binv(gap(b,maxv([x["b_count"] for x in opp])),(-8,-3,0,3,8)),
                       score_spread=binv(gap(maxv([x["score"] for x in rs]),min([x["score"] for x in rs if finite(x["score"])],default=np.nan)),(4,8,12,18)),
                       own_attack=binv(own_attack,(1,3,6,10)),
                       rival_lead_b=binv(rival_b,(3,6,10,15)),
                       lead_count=str(len(leads)) if complete else "unknown",
                       rival_active=str(sum(x["b_count"]>=6 for x in rivals)) if complete and all(finite(x["b_count"]) for x in rivals) else "unknown",
                       length=str(len(allies)+1) if complete else "unknown",
                       leader_method=method(leader) if leader else "unknown",
                       leader_b_gap=binv(gap(leader_b,rival_b),(-8,-3,0,3,8)),
                       leader_score_gap=binv(gap(leader_score,maxv([x["score"] for x in rivals])),(-6,-3,0,3,6)),
                       own_vs_leader=binv(gap(sc,leader_score),(-6,-3,0,3,6)),
                       own_vs_behind=binv(gap(sc,behind["score"] if behind else np.nan),(-6,-3,0,3,6)),
                       own_vs_rival_lead=binv(gap(sc,best_rival["score"] if best_rival else np.nan),(-6,-3,0,3,6)),
                       rival_method=method(best_rival) if best_rival else "unknown",
                       opponent_method=method(strongest),
                       overall_form=history_label(h,1/n),stage_form=history_label(hs,1/n),
                       class_form=history_label(hc,1/n),
                       stage_delta=binv(stage_delta,(-.12,-.05,0,.05,.12)),
                       rival_duel=pair_label(duel[(k,best_rival["key"])]) if best_rival else "unknown",
                       top_duel=pair_label(duel[(k,strongest["key"])]),
                       duel_average=binv(avg(known),(.35,.45,.55,.65)) if len(known)>=2 else "unknown",
                       partner_win=history_label(partner[(k,leader["key"],role)],1/n) if leader else "unknown",
                       previous_stage=past[0] if past else "unknown",
                       previous_class=past[1] if past else "unknown",
                       previous_role=past[2] if past else "unknown",
                       previous_finish=past[3] if past else "unknown",
                       day_no=norm(r["meeting_day_no"]) or "unknown")
                rec.append(d)
        for rs in races:
            for r in rs:
                k=r["key"];w=r["win"];p=num(r["line_position"])
                role="unknown"
                if r["line_id"] and finite(p):
                    allies=[x for x in rs if x["line_id"]==r["line_id"]]
                    role="solo" if len(allies)==1 else "lead" if p==1 else "second" if p==2 else "rear"
                    leader=next((x for x in allies if num(x["line_position"])==1 and x is not r),None)
                    if leader:
                        st=partner[(k,leader["key"],role)];st[0]+=1;st[1]+=w
                for key in (("overall",k),("stage",k,r["stage"]),("class",k,r["cls"])):
                    st=hist[key];st[0]+=1;st[1]+=w
                last[k]=(r["stage"],r["cls"],role,str(int(r["finish"])) if finite(r["finish"]) else "unknown")
                for x in rs:
                    if x is r or not finite(r["finish"]) or not finite(x["finish"]) or r["finish"]==x["finish"]:continue
                    st=duel[(k,x["key"])];st[0]+=1;st[1]+=int(r["finish"]<x["finish"])
        if day.endswith("-01"):print("mechanisms",day,len(rec),flush=True)
    return pd.DataFrame(rec),pd.DataFrame(universe)
# Families encode race mechanisms rather than probability cutoffs.
FAMILIES={
 "lead_pressure":["role","length","b_rank","b_gap","own_vs_behind","rival_active","rival_method","method","own_vs_rival_lead"],
 "protected_second":["role","length","leader_method","leader_b_gap","leader_score_gap","own_vs_leader","method","own_attack","partner_win"],
 "rear_opportunity":["role","length","leader_b_gap","leader_score_gap","own_vs_leader","rival_active","method","score_rank"],
 "solo_vs_lines":["role","structure","method","own_attack","rival_active","own_vs_rival_lead","score_rank","b_gap"],
 "opponent_conflict":["role","lead_count","rival_active","method","rival_method","opponent_method","own_vs_rival_lead","score_rank","b_rank"],
 "context_advantage":["stage","cls","day_no","role","stage_delta","stage_form","class_form","score_rank","win_rank"],
 "direct_matchup":["role","method","top_duel","rival_duel","duel_average","score_rank","score_gap","opponent_method"],
 "partnership":["role","length","leader_method","partner_win","leader_b_gap","own_vs_leader","method","score_rank"],
 "role_transition":["role","previous_role","previous_finish","previous_stage","previous_class","stage","cls","score_rank","method"],
 "balanced_field":["score_spread","score_rank","win_rank","score_gap","b_rank","method","role","rival_active"],
 "different_strengths":["role","method","score_rank","win_rank","b_rank","win_gap","own_attack","rival_method"],
}
ROLE_FILTERS={"lead_pressure":{"lead"},"protected_second":{"second"},"rear_opportunity":{"rear"},"solo_vs_lines":{"solo"},"partnership":{"second","rear"}}
def run():
    days,audit=load()
    d,u=frame(days);u=u.drop_duplicates("race_id");assert len(u)==d.race_id.nunique()
    assert (d.groupby("race_id").y.sum()==1).all()
    rules=[];ncomb=0;written=0
    frozen=OUT/"frozen_predictions.csv.gz"
    if frozen.exists():frozen.unlink()
    # For each family, anchor the first feature (role, stage, or spread) and
    # enumerate all 2-,3-,4-attribute conditions with observed training support.
    for fam,fields in FAMILIES.items():
        eligible=d[d.role.isin(ROLE_FILTERS[fam])] if fam in ROLE_FILTERS else d
        for k in (2,3,4):
            for extra in itertools.combinations(fields[1:],k-1):
                fs=[fields[0],*extra];ncomb+=1
                # Unknown never means solo or a real condition.
                x=eligible.loc[(eligible[fs]!="unknown").all(axis=1),list(dict.fromkeys(["race_id","date","car","name","y","cls","stage","grade",*fs]))].copy()
                # A rule is only actionable if a single rider satisfies it.
                x=x.loc[~x.duplicated(["race_id",*fs],keep=False)]
                tr=x[x.date<TRAIN_END]
                stat=tr.groupby(fs,observed=True).y.agg(["size","sum"])
                # Support only, no winner-rate cut, no odds, no payout thresholds.
                stat=stat[stat["size"]>=60].reset_index()
                if stat.empty:continue
                fu=x[x.date>=TRAIN_END].merge(stat,on=fs,how="inner",validate="many_to_one")
                if fu.empty:continue
                batch=[]
                for vals,g in fu.groupby(fs,sort=False,observed=True):
                    if not isinstance(vals,tuple):vals=(vals,)
                    v=g[g.date<VAL_END];t=g[g.date>=VAL_END]
                    if len(v)<30 or t.empty:continue
                    condition=dict(zip(fs,map(str,vals)))
                    key=fam+":"+hashlib.sha1(json.dumps(condition,sort_keys=True).encode()).hexdigest()[:12]
                    rules.append(dict(method=key,family=fam,conditions=condition,train_selected=int(g["size"].iloc[0]),train_hits=int(g["sum"].iloc[0])))
                    batch.append(g[["race_id","date","car","y"]].assign(method=key))
                if batch:
                    p=pd.concat(batch,ignore_index=True)
                    assert not p.duplicated(["method","race_id"]).any()
                    p.to_csv(frozen,index=False,compression="gzip",mode="a",header=written==0)
                    written+=len(p)
        print("rules",fam,len(rules),flush=True)
    assert written>0 and len({r["method"] for r in rules})==len(rules)
    u.to_csv(OUT/"race_universe.csv.gz",index=False,compression="gzip")
    (OUT/"rulebook.json").write_text(json.dumps(rules,ensure_ascii=False,indent=2))
    (OUT/"prediction_protocol.json").write_text(json.dumps({"raw_audit":dict(audit),"families":FAMILIES,"role_filters":{k:sorted(v) for k,v in ROLE_FILTERS.items()},"attribute_combinations":ncomb,"rules":len(rules),"train_support_min":60,"validation_support_min":30,"odds_used":False,"payout_used":False,"train_period":[TRAIN_START,"2025-12-31"],"validation_period":[TRAIN_END,"2026-06-30"],"comparison_period":[VAL_END,"2026-10-31"]},ensure_ascii=False,indent=2))
    print("FROZEN",len(rules),"rules",written,"predictions",flush=True)
if __name__=="__main__":run()
