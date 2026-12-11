"""Outcome-first research. No old learned models or selected rules.
Discover joint finish phenomena by comparing realized event counts to a
complete normalized market, then test exact paid historical returns.
"""
import collections as C
import json, math, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import train as raw
from edge_discovery import payouts, load_books, key

OUT=Path("outcome-study-output"); OUT.mkdir(exist_ok=True)
MARKETS={"trio":"3連複","trifecta":"3連単"}
CUTS=("2024-01-01","2025-01-01","2025-04-01","2025-07-01","2026-01-01","2026-07-01")
SEED=20261211
COUNT=C.Counter()
# v: tickets, expected events, observed events, payout units, opportunity races,
# max payout units, sum p*(1-p), expected paid units using listed odds.
def merge(dst,v):
    dst[:5]+=v[:5]; dst[5]=max(dst[5],v[5]);dst[6:]+=v[6:]
def metrics(v):
    t,e,h,p,r,m,var,em=map(float,v)
    return dict(tickets=int(t),races=int(r),observed=int(h),market_expected=round(e,4),
      market_lift=h/e if e>0 else None,market_excess=round(h-e,4),
      observed_per_opportunity=h/r if r else None,market_per_opportunity=e/r if r else None,
      roi=p/t if t else None,stake_yen=int(t*100),return_yen=round(p*100),
      profit_yen=round((p-t)*100),roi_without_largest=(p-m)/t if t else None,
      market_implied_roi=em/t if t else None,
      # Diagnostic only: outcomes correlated within dates; test uses daily blocks.
      diagnostic_z=(h-e)/math.sqrt(var) if var>0 else None)
def period(ds):
    return sum(ds>=x for x in CUTS[:-1])
def rank(a):
    # Ties are not broken by car number; equal score gets same minimum rank.
    return pd.Series(a).rank(ascending=False,method="min").to_numpy().astype(int)
def pack(a,base=10):
    a=np.asarray(a,dtype=np.int64)
    if a.ndim==1:return a
    z=np.zeros(len(a),dtype=np.int64)
    for i in range(a.shape[1]):z=z*base+a[:,i]
    return z
def ordered(a,m):
    return a if m=="trifecta" else np.sort(a,axis=1)
def add(p,name,a):
    p[name]=np.asarray(a,dtype=np.int64)
def race_info(g):
    cars=g.car_no.to_numpy(int);n=len(cars)
    score=g.score.to_numpy(float);line=g.line_id.to_numpy(float)
    pos=g.line_position.to_numpy(float);sizes=g.line_size.to_numpy(float)
    if not (np.isfinite(score).all() and np.isfinite(line).all() and np.isfinite(pos).all()):return None
    if not 3<=n<=9:return None
    actual=g.finish_position.to_numpy(float)
    if any((actual==k).sum()!=1 for k in (1,2,3)):return None
    podium=tuple(int(cars[np.where(actual==k)[0][0]]) for k in (1,2,3))
    _,lid=np.unique(line,return_inverse=True)
    groups=[np.flatnonzero(lid==i) for i in range(lid.max()+1)]
    if any(set(pos[q])!=set(range(1,len(q)+1)) for q in groups):return None
    size=np.array([len(groups[i]) for i in lid]);role=np.where(size==1,0,np.minimum(pos,3)).astype(int)
    sr=rank(score);line_strength=rank(np.array([score[q].max() for q in groups]))
    ls=line_strength[lid];lead=np.array([q[np.argmin(pos[q])] for q in groups])
    leader_score=score[lead];leader_rank=rank(leader_score)[lid]
    # B per recorded start, missing kept explicit. Only genuine multi-rider leaders
    # are counted as competing line leaders; single-riders remain a separate role.
    starts=g[["first_count","second_count","third_count","outside_count"]].sum(axis=1,min_count=4).to_numpy(float)
    b=g.b_count.to_numpy(float)
    b=np.divide(b,starts,out=np.full(n,np.nan),where=np.isfinite(starts)&(starts>0))
    leaders=lead[size[lead]>1]
    contest=0
    if len(leaders)>=2 and np.isfinite(b[leaders]).all():
        top=leaders[np.argsort(-b[leaders])[:2]]
        # 1=both B/start >= .3, within .15; 2=both high but unequal; 3=not both high
        contest=1 if min(b[top])>=.30 and abs(b[top[0]]-b[top[1]])<=.15 else (2 if min(b[top])>=.30 else 3)
    bgroup=np.where(np.isfinite(b),np.where(b>=.45,3,np.where(b>=.20,2,1)),0).astype(int)
    shape=int("".join(map(str,sorted(map(len,groups),reverse=True))))
    top_line=ls==1
    return dict(cars=cars,n=n,score=score,sr=sr,lid=lid,pos=pos.astype(int),size=size,
      role=role,ls=ls,leader_rank=leader_rank,contest=contest,bgroup=bgroup,shape=shape,
      actual=actual,podium=podium,top_line=top_line,groups=groups,leaders=leaders)
def book_arrays(r,m,book):
    odds=book.get(MARKETS[m],{});comb=[key(k,m) for k in odds]
    prices=np.array(list(odds.values()),dtype=float);n=r["n"];cars=set(r["cars"])
    count=math.comb(n,3) if m=="trio" else n*(n-1)*(n-2)
    if len(comb)!=count or len(set(comb))!=count or any(k is None or not set(k)<=cars for k in comb):return None
    if not np.isfinite(prices).all() or (prices<1).any():return None
    winner=tuple(sorted(r["podium"])) if m=="trio" else r["podium"]
    if winner not in comb:return None
    lookup={c:i for i,c in enumerate(r["cars"])}
    ix=np.array([[lookup[c] for c in k] for k in comb],dtype=int)
    p=1/prices;p/=p.sum()
    return ix,prices,p,comb.index(winner),winner
def structures(r,ix,m):
    sr=r["sr"][ix];role=r["role"][ix];ls=r["ls"][ix];lr=r["leader_rank"][ix]
    lines=r["lid"][ix];b=r["bgroup"][ix];n=r["n"];count=len(ix)
    ab=lines[:,0]==lines[:,1];ac=lines[:,0]==lines[:,2];bc=lines[:,1]==lines[:,2]
    topology=np.where(ab&ac,4,np.where(ab,1,np.where(ac,2,np.where(bc,3,0))))
    if m=="trio":topology=np.where(topology==4,2,np.where(topology>0,1,0))
    top2=(sr<=2).sum(1);top3=(sr<=3).sum(1);low=(sr>=n-1).sum(1)
    top_line=(ls==1).sum(1);top_leader_line=(lr==1).sum(1)
    score_band=np.where(sr<=2,1,np.where(sr>=n-1,3,2))
    leader_count=(role==1).sum(1);single_count=(role==0).sum(1)
    strong_b=(b==3).sum(1)
    out={}
    add(out,"score_ranks",pack(ordered(sr,m)))
    add(out,"rank_bands",pack(ordered(score_band,m)))
    add(out,"rank_displacement_top2_top3_bottom2",pack(np.column_stack([top2,top3,low])))
    add(out,"podium_line_topology",topology)
    add(out,"podium_roles",pack(ordered(role,m)))
    add(out,"line_strength_ranks",pack(ordered(ls,m)))
    add(out,"leader_strength_ranks",pack(ordered(lr,m)))
    add(out,"strongest_line_survivors",top_line)
    add(out,"strongest_leader_line_survivors",top_leader_line)
    add(out,"line_topology_and_top2_bottom2",pack(np.column_stack([topology,top2,low])))
    add(out,"line_topology_and_roles",topology*1000+pack(ordered(role,m)))
    add(out,"strongest_line_survivors_top2_bottom2",pack(np.column_stack([top_line,top2,low])))
    add(out,"top_line_survivors_leaders_singles",pack(np.column_stack([top_line,leader_count,single_count])))
    add(out,"B_strength_and_top_line_survivors",pack(np.column_stack([strong_b,top_line,top2])))
    # role joined to rank, so the event retains WHO over/underperformed;
    # trio order is canonical by the joint role/rank code, not actual finish.
    add(out,"rank_role_joint",pack(ordered(score_band*4+role,m),base=20))
    if m=="trifecta":
        add(out,"winner_rank_role_topology",pack(np.column_stack([sr[:,0],role[:,0],topology])))
        add(out,"winner_line_rank_role_others_top2",pack(np.column_stack([ls[:,0],role[:,0],(sr[:,1:]<=2).sum(1)])))
        add(out,"winner_outside_strongest_line_survivors",pack(np.column_stack([(ls[:,0]!=1).astype(int),top_line,top2])))
    # Context interactions are defined without results or odds. Restricted
    # cross-products (not unrestricted tree cut search).
    for name in ("rank_displacement_top2_top3_bottom2","podium_line_topology","podium_roles","strongest_line_survivors","line_topology_and_top2_bottom2","strongest_line_survivors_top2_bottom2","top_line_survivors_leaders_singles"):
        a=out[name]
        add(out,"field:"+name,n*10000+a)
        add(out,"line_shape:"+name,r["shape"]*10000+a)
        if r["contest"]:
            add(out,"leader_contest:"+name,r["contest"]*10000+a)
    return out
def groups_for_race(r,ix,price,p,win,payout,m,allowed=None):
    ans={}
    for f,code in structures(r,ix,m).items():
        if allowed is not None and f not in allowed:continue
        u,inv=np.unique(code,return_inverse=True)
        t=np.bincount(inv);e=np.bincount(inv,weights=p)
        em=np.bincount(inv,weights=p*price)
        w=inv[win]
        for j,c in enumerate(u):
            c=int(c)
            if allowed is not None and c not in allowed[f]:continue
            hit=int(j==w);paid=payout/100*hit
            ans[(m,f,c)]=np.array([t[j],e[j],hit,paid,1,paid,e[j]*(1-e[j]),em[j]],float)
    return ans
# Pair audit: all four joint states and the marginal-adjusted excess dependence.
# Expected marginals/joint come from the SAME full trio distribution.
# Actual final rank residuals are tracked separately and never used as predictors.
def pair_audit(r,ix,p,win,period_id,store):
    n=r["n"];inc=np.zeros((len(ix),n),float)
    inc[np.arange(len(ix))[:,None],ix]=1.
    marginal=p@inc;joint=inc.T@(inc*p[:,None])
    hit=inc[win];res=(r["sr"]-r["actual"])/(n-1)
    for i in range(n):
        for j in range(i+1,n):
            same=int(r["lid"][i]==r["lid"][j]);ri,rj=sorted((int(r["role"][i]),int(r["role"][j])))
            ranks=sorted((int(r["sr"][i]),int(r["sr"][j])))
            # fixed ordering by score rank then role; directional marginals consistent.
            a,b=(i,j) if (r["sr"][i],r["role"][i])<=(r["sr"][j],r["role"][j]) else (j,i)
            x,y=hit[a],hit[b];pa,pb=marginal[a],marginal[b];pab=joint[a,b]
            obs=np.array([x*y,x*(1-y),(1-x)*y,(1-x)*(1-y)])
            exp=np.array([pab,pa-pab,pb-pab,1-pa-pb+pab])
            val=np.r_[1,obs,exp,x,y,pa,pb,(x-pa)*(y-pb)-(pab-pa*pb),res[a],res[b],res[a]*res[b]]
            k=(same,ri*10+rj,int(ranks[0]<=2)*2+int(ranks[1]<=2),r["contest"])
            store[(period_id,k)]+=val
def pair_summary(v):
    n=v[0];o=v[1:5];e=v[5:9]
    return dict(pairs=int(n),observed_joint_states=o.tolist(),market_expected_joint_states=e.tolist(),
       both_in_lift=float(o[0]/e[0]) if e[0]>0 else None,both_out_lift=float(o[3]/e[3]) if e[3]>0 else None,
       marginal_adjusted_dependence_gap=float(v[13]/n),mean_rank_residual_a=float(v[14]/n),
       mean_rank_residual_b=float(v[15]/n),mean_rank_residual_product=float(v[16]/n))
def combine(seq):
    v=np.zeros(8)
    for x in seq:merge(v,x)
    return v
def daily_ci(days):
    if len(days)<20:return None
    a=np.asarray(list(days.values()),float);rng=np.random.default_rng(SEED)
    out=[]
    for _ in range(3000):
        z=a[rng.integers(0,len(a),len(a))];t=z[:,0].sum();e=z[:,1].sum()
        if t and e:out.append([z[:,3].sum()/t,z[:,2].sum()/e])
    return {"roi":np.quantile(np.array(out)[:,0],[.025,.975]).tolist(),"market_lift":np.quantile(np.array(out)[:,1],[.025,.975]).tolist()} if out else None
def passes(v,minimum=100,hits=15,roi=1.10,lift=1.12):
    a=metrics(v)
    return bool(a["races"]>=minimum and a["observed"]>=hits and a["roi"]>=roi and a["market_lift"]>=lift and a["roi_without_largest"]>1)
def select_discovery(s):
    keys=set(s[0])&set(s[1]);allrows=[];eligible=[]
    for k in keys:
        a,b=s[0][k],s[1][k];v=combine([a,b]);ma,mb=metrics(a),metrics(b)
        if min(a[4],b[4])<50 or min(a[1],b[1])<5:continue
        z=min(ma["diagnostic_z"] or 0,mb["diagnostic_z"] or 0)
        row={"key":k,"early":ma,"2024":mb,"pooled":metrics(v),"min_z":z}
        allrows.append(row)
        if passes(a) and passes(b) and z>2.5:eligible.append(row)
    # Strong, repeated observed-minus-market excess is the primary ordering.
    # Keep no more than two candidates per family, 30 per market; fixed before validation.
    eligible.sort(key=lambda x:(-x["min_z"],-min(x["early"]["market_lift"],x["2024"]["market_lift"]),x["key"]))
    chosen=[];fam=C.Counter();mk=C.Counter()
    for row in eligible:
        m,f,c=row["key"]
        if fam[(m,f)]>=2 or mk[m]>=30:continue
        chosen.append(row);fam[(m,f)]+=1;mk[m]+=1
    allrows.sort(key=lambda x:(-x["min_z"],x["key"]))
    (OUT/"discovery_all_supported.json").write_text(json.dumps(allrows,ensure_ascii=False))
    (OUT/"discovery_candidates.json").write_text(json.dumps(chosen,ensure_ascii=False,indent=2))
    print("DISCOVERY",json.dumps({"supported":len(allrows),"eligible":len(eligible),"chosen":len(chosen),"top_observational":allrows[:6],"chosen_rules":chosen},ensure_ascii=False),flush=True)
    return chosen
def lock_validation(candidates,s):
    chosen=[]
    for row in candidates:
        k=tuple(row["key"]);a=s[2].get(k,np.zeros(8));b=s[3].get(k,np.zeros(8))
        row["validation_q1"]=metrics(a);row["validation_q2"]=metrics(b)
        row["validation_pass"]=bool(passes(a,50,8,1.0,1.0) and passes(b,50,8,1.0,1.0) and passes(combine([a,b]),100,16,1.10,1.12))
        if row["validation_pass"]:chosen.append(row)
    # No fallbacks: failed rules stay rejected, but their test diagnostics are
    # recorded separately to understand failure, never as adoptable results.
    (OUT/"locked_before_test.json").write_text(json.dumps(candidates,ensure_ascii=False,indent=2))
    print("LOCKED",json.dumps({"validation_pass":len(chosen),"evaluated":len(candidates),"rules":chosen},ensure_ascii=False),flush=True)
    return chosen
def allowed_for(rows):
    a=C.defaultdict(lambda:C.defaultdict(set))
    for row in rows:
        m,f,c=row["key"];a[m][f].add(c)
    return a
def main():
    d=raw.load().sort_values(["race_date","race_id","car_no"])
    pay=payouts()
    s=[C.defaultdict(lambda:np.zeros(8)) for _ in range(6)]
    baseline=[C.defaultdict(lambda:np.zeros(8)) for _ in range(6)]
    pair=C.defaultdict(lambda:np.zeros(17));daily=C.defaultdict(lambda:C.defaultdict(lambda:np.zeros(8)))
    candidates=None;locked=None;allowed=None;books={};year=None
    for date,day in d.groupby("race_date",sort=True):
        ds=str(date.date())
        if ds>=CUTS[-1]:break
        pid=period(ds)
        if pid>=2 and candidates is None:
            candidates=select_discovery(s);allowed=allowed_for(candidates)
        if pid>=4 and locked is None:
            locked=lock_validation(candidates,s)
        if date.year!=year:year=date.year;books=load_books(year);print("year",year,"market books",len(books),flush=True)
        for rid,g in day.groupby("race_id",sort=False):
            if rid not in books:continue
            r=race_info(g)
            if r is None:COUNT["inadequate_structure"]+=1;continue
            book=json.loads(books[rid])["odds"]
            for m in MARKETS:
                ba=book_arrays(r,m,book)
                if ba is None:COUNT["invalid_book_"+m]+=1;continue
                ix,price,p,w,win=ba
                if (rid,m) not in pay or pay[(rid,m)][0]!=win:COUNT["missing_or_mismatched_payout_"+m]+=1;continue
                payout=pay[(rid,m)][1];COUNT[f"joined_{m}_p{pid}"]+=1
                merge(baseline[pid][m],np.array([len(ix),1,1,payout/100,1,payout/100,0,(p*price).sum()]))
                if m=="trio":pair_audit(r,ix,p,w,pid,pair)
                if pid>=2 and not allowed.get(m):continue
                vals=groups_for_race(r,ix,price,p,w,payout,m,None if pid<2 else allowed[m])
                for k,v in vals.items():
                    merge(s[pid][k],v)
                    if pid>=4:merge(daily[k][ds],v)
        if date.day==1:print("month",ds,"coverage",sum(v for k,v in COUNT.items() if k.startswith("joined_trio")),flush=True)
    if candidates is None or locked is None:raise RuntimeError("missing validation/test periods")
    results=[]
    for row in candidates:
        k=tuple(row["key"]);a=s[4].get(k,np.zeros(8));b=s[5].get(k,np.zeros(8));v=combine([a,b])
        ci=daily_ci(daily[k]);row.update(test_2025_h2=metrics(a),test_2026_h1=metrics(b),test=metrics(v),daily_cluster_ci95=ci)
        row["historical_pass"]=bool(row["validation_pass"] and passes(a,100,15,1.0,1.0) and passes(b,100,15,1.0,1.0) and passes(v,200,30,1.15,1.15) and ci and ci["roi"][0]>1 and ci["market_lift"][0]>1)
        results.append(row)
    pairs=[]
    for k in sorted({k for pid,k in pair}):
        row={"key":k,"periods":{str(pid):pair_summary(pair[(pid,k)]) for pid in range(6) if pair[(pid,k)][0]>0}}
        pairs.append(row)
    (OUT/"pair_joint_states.json").write_text(json.dumps(pairs,ensure_ascii=False,indent=2))
    report={"coverage":dict(COUNT),"periods":["through_2023","2024","2025_q1","2025_q2","2025_h2","2026_h1"],
      "baseline":[{m:metrics(v) for m,v in a.items()} for a in baseline],"candidates":results,
      "historical_passes":sum(r["historical_pass"] for r in results),
      "limitations":["normalized inverse final odds are a market reference, not true probabilities","final odds not verified before actionable cutoff","previous research used overlapping historical periods; not a genuinely untouched prospective test","race-card as-of not independently certified","observational patterns, not causal or tactical proof","only full trio/trifecta with actual payout matching, no decrypted or girls data","thresholds and structural encoding are research choices, not learned laws","pair observations share races; descriptive only"]}
    (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("OUTCOME_STRUCTURE_RESULT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
