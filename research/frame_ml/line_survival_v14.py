"""V14: decompose line survival into winner line, winner role, partner retention.
Market probabilities are references, not predicted 72-way tickets.
Fit interpretable residual partitions on 2023-24; freeze before later audits.
Conditional diagnosis on realized winner is NEVER counted as a pre-race hit:
apply partitions to all candidate winners and audit joint events separately.
No buying rules or return optimization.
"""
import json,os
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import observe_race_structure_v12 as v12
import train_v1 as v1
import train_odds_v4 as v4
import final_study_v5 as v5
OUT=Path("research/frame_ml/output_v14_line_survival")
OUT.mkdir(parents=True,exist_ok=True)
NAMES=["line_size","line_count","role_position","winner_score_minus_field","leader_score_minus_field",
 "leader_B","leader_B_minus_best_rival","leader_score_minus_best_rival",
 "leader_nige","leader_makuri","partner_score_minus_candidate","partner_top2_rate",
 "partner_sashi","partner_mark","candidate_top2_rate","candidate_win_rate",
 "own_line_mean_score_minus_best_rival","rival_leader_B_gap","rival_leader_score_gap",
 "market_winner_probability","market_line_winner_probability","market_partner_conditional",
 "market_same_line_probability","market_overround"]
def save(a):
    (OUT/"summary.json").write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False))
def data(r,book):
    f=r["f"];v=f["riders"];g=f["groups"];lm=f["line"];a,b=r["finish"][:2]
    o=np.array(book["2shatan"],float).reshape(9,8);raw=1/o;over=raw.sum();p=raw/over
    pw=p.sum(1)
    sm=np.array([lm[x][0]==lm[y][0] for x,y in v1.PAIRS]).reshape(9,8)
    joint=(p*sm).sum(1);q=joint/pw
    lineprob={i:sum(pw[c-1] for c in cs) for i,cs in g.items()}
    lineq={i:sum(joint[c-1] for c in cs)/lineprob[i] for i,cs in g.items()}
    actual=float(lm[a][0]==lm[b][0]);actual_line=lm[a][0]
    decomp=[float(joint.sum()),lineq[actual_line]-joint.sum(),q[a-1]-lineq[actual_line],actual-q[a-1],actual]
    # All features available on pre-race card and final market. Winner is
    # a hypothetical candidate; actual winner used only to label conditional sample.
    fieldmean=np.mean([v[c]["score"] for c in v])
    X=[]
    for c in range(1,10):
        i,pos,size=lm[c];cs=g[i];lead=v[cs[0]];vv=v[c]
        rivals=[v[z[0]] for j,z in g.items() if j!=i]
        partners=[v[t] for t in cs if t!=c]
        best=max(partners,key=lambda z:z["score"]) if partners else vv
        bs=sorted([z["b_count"] for z in rivals],reverse=True)
        ss=sorted([z["score"] for z in rivals],reverse=True)
        othermeans=[np.mean([v[t]["score"] for t in z]) for j,z in g.items() if j!=i]
        X.append([size,len(g),pos,vv["score"]-fieldmean,lead["score"]-fieldmean,
          lead["b_count"],lead["b_count"]-max(bs,default=lead["b_count"]),
          lead["score"]-max(ss,default=lead["score"]),lead["nige_count"],lead["makuri_count"],
          best["score"]-vv["score"],best["top2_rate"],best["sashi_count"],best["mark_count"],
          vv["top2_rate"],vv["win_rate"],np.mean([v[t]["score"] for t in cs])-max(othermeans,default=fieldmean),
          bs[0]-bs[1] if len(bs)>1 else 0,ss[0]-ss[1] if len(ss)>1 else 0,
          pw[c-1],lineprob[i],q[c-1],joint.sum(),over])
    return np.array(X,float),pw,q,joint,joint*over,a-1,actual,np.array(decomp)
def interval(days,num,den):
    u,idx=np.unique(days,return_inverse=True)
    a=np.bincount(idx,weights=num,minlength=len(u));b=np.bincount(idx,weights=den,minlength=len(u))
    rng=np.random.default_rng(42);i=rng.integers(0,len(u),size=(2000,len(u)))
    aa=a[i].sum(1);bb=b[i].sum(1);ok=bb>0
    return [float(x) for x in np.quantile(aa[ok]/bb[ok],[.025,.975])] if ok.any() else None
def describe_leaves(tree,names):
    t=tree.tree_;out={}
    def walk(i,path):
        if t.children_left[i]==t.children_right[i]:out[int(i)]=path;return
        n=names[t.feature[i]];s=float(t.threshold[i])
        walk(t.children_left[i],path+[[n,"<=",s]])
        walk(t.children_right[i],path+[[n,">",s]])
    walk(0,[]);return out
def run():
    v12.CUT="2026-07-01";rows=v12.records()
    raw,cov=v4.archive_join([r for r in rows if r["day"]>="2023-01-01"])
    fixed={"chosen_using_2023":{k:{"transform":"transpose" if k in ("2wakutan","2shatan") else "identity"} for k in v4.MARKETS}}
    books=v5.corrected(raw,fixed);del raw
    rs=sorted([r for r in rows if r["rid"] in books],key=lambda r:(r["day"],r["rid"]))
    official=v5.official_car(rs)
    for r in rs:
        p,cash=v5.truth(r,"2shatan",official)
        assert cash is not None and abs(books[r["rid"]]["2shatan"][v1.PAIRS.index(p)]*100-cash)<=1
    X,pw,q,joint,hurdle,w,hit,dec=[np.array(z) for z in zip(*(data(r,books[r["rid"]]) for r in rs))]
    w=w.astype(int);ii=np.arange(len(rs));days=np.array([r["day"] for r in rs])
    assert X.shape==(len(rs),9,len(NAMES)) and np.isfinite(X).all()
    assert np.allclose(dec[:,:4].sum(1),hit)
    train=days<"2025-01-01"
    # Identify structural differences in conditional retention. Train ONLY on
    # actual winners in discovery. Market is allowed as context. No ROI search.
    residual=hit-q[ii,w]
    tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=180,random_state=42)
    tree.fit(X[ii,w][train],residual[train])
    leaf=tree.apply(X.reshape(-1,len(NAMES))).reshape(-1,9)
    paths=describe_leaves(tree,NAMES)
    # Also compare a structural-only partition with identical capacity.
    nstruct=NAMES.index("market_winner_probability")
    structural=DecisionTreeRegressor(max_depth=3,min_samples_leaf=180,random_state=42)
    structural.fit(X[ii,w,:nstruct][train],residual[train])
    structleaf=structural.apply(X[:,:,:nstruct].reshape(-1,nstruct)).reshape(-1,9)
    report={"status":"RUNNING","coverage":cov,"protocol":{
      "discovery":"2023-24, residual of observed partner retention vs market conditional",
      "evaluation":"2025H1,H2,2026H1; prior research examined these dates, not pristine",
      "decomposition":"market same-line baseline + realized winner-line mix effect + realized winner-within-line mix effect + residual partner retention = realized same-line frequency",
      "diagnostic_warning":"conditioning on known winner is post-outcome diagnostic, not pre-race prediction",
      "joint_audit":"apply frozen partition to all nine hypothetical first-place candidates; actual winner and same-line second required for event",
      "hurdle":"sum reciprocal odds of disjoint car outcomes is required aggregate event probability for equal gross payout coverage; observed/required is diagnostic, not flat-stake ROI",
      "limitations":"published line only; no actual race-position or lead-change observations; final odds only",
      "no_purchase_policy":True},"trees":{"with_market":paths,"structure_only":describe_leaves(structural,NAMES[:nstruct])},"periods":{}}
    save(report)
    periods=[("2023-24",train),("2025H1",(days>="2025-01-01")&(days<"2025-07-01")),
      ("2025H2",(days>="2025-07-01")&(days<"2026-01-01")),("2026H1",days>="2026-01-01")]
    for name,m in periods:
        N=int(m.sum());assert N>300
        d=dec[m];dy=days[m];ones=np.ones(N)
        decomposition={k:100*float(d[:,j].mean()) for j,k in enumerate(["market_baseline_pct","winner_line_mix_pp","winner_role_within_line_mix_pp","partner_retention_residual_pp","actual_same_line_pct"])}
        decomposition["residual95_pp"]=[100*x for x in interval(dy,d[:,3],ones)]
        out={"races":N,"decomposition":decomposition,"partitions":{}}
        for key,ls,ps in [("with_market",leaf,paths),("structure_only",structleaf,describe_leaves(structural,NAMES[:nstruct]))]:
            z=ls[m];actual_leaf=z[np.arange(N),w[m]];res={}
            for lid,path in ps.items():
                b=z==lid;cond=actual_leaf==lid
                obs=hit[m]*cond
                num=b.sum(1)
                mp=(joint[m]*b).sum(1);req=(hurdle[m]*b).sum(1)
                cp=q[m][np.arange(N),w[m]]
                res[str(lid)]={"conditions":path,"candidate_winners":int(num.sum()),
                   "actual_winners_in_group":int(cond.sum()),"actual_joint_hits":int(obs.sum()),
                   "conditional_market_pct":100*float(cp[cond].mean()) if cond.any() else None,
                   "conditional_actual_pct":100*float(hit[m][cond].mean()) if cond.any() else None,
                   "joint_market_expected_hits":float(mp.sum()),"joint_break_even_required_hits":float(req.sum()),
                   "actual_over_market":float(obs.sum()/mp.sum()) if mp.sum()>0 else None,
                   "actual_over_required":float(obs.sum()/req.sum()) if req.sum()>0 else None,
                   "actual_over_required95":interval(dy,obs,req)}
            out["partitions"][key]=res
        report["periods"][name]=out;save(report)
        print("V14_PERIOD",name,json.dumps(out,ensure_ascii=False),flush=True)
    report["status"]="COMPLETE";save(report);print("V14_COMPLETE",flush=True)
if __name__=="__main__":run()
