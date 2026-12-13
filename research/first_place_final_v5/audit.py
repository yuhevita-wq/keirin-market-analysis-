"""Evaluate frozen portfolios: agreement, disagreement, unique winner.
No odds/payouts are used to choose a rider. Validation only for policy comparison.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
# select.py is named after a Python stdlib extension; load by filename to avoid
# shadowing select in subprocess/socket imports.
import importlib.util
spec=importlib.util.spec_from_file_location("v5_selection",Path(__file__).with_name("choose_rules.py"))
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
OUT,SOURCE,END,stats,save=mod.OUT,mod.SOURCE,mod.END,mod.stats,mod.save
def decisions(p,keys,families):
    x=p[p.method.isin(keys)].copy()
    priority={k:i for i,k in enumerate(keys)}
    x["priority"]=x.method.map(priority)
    x["family"]=x.method.map(families)
    # Every distinct family has at most one vote; internally conflicting families abstain.
    unique=x[["race_id","family","car"]].drop_duplicates()
    fc=unique.groupby(["race_id","family"]).car.transform("size")
    vote=unique[fc==1].groupby(["race_id","car"]).family.nunique().rename("family_votes").reset_index()
    counts=x.groupby(["race_id","car"]).method.nunique().rename("rule_votes").reset_index()
    q=counts.merge(vote,on=["race_id","car"],how="left");q.family_votes=q.family_votes.fillna(0).astype(int)
    q["distinct_cars"]=q.groupby("race_id").car.transform("size")
    q["best_family_votes"]=q.groupby("race_id").family_votes.transform("max")
    q["best_rule_votes"]=q.groupby("race_id").rule_votes.transform("max")
    q["top_family_ties"]=(q.family_votes==q.best_family_votes).groupby(q.race_id).transform("sum")
    q["top_rule_ties"]=(q.rule_votes==q.best_rule_votes).groupby(q.race_id).transform("sum")
    dates=x.drop_duplicates("race_id").set_index("race_id").date
    q["date"]=q.race_id.map(dates)
    first=x.sort_values(["priority","race_id","car"]).drop_duplicates("race_id")[["race_id","car","date"]]
    one=q[q.distinct_cars==1]
    multi=q[q.distinct_cars>1]
    plurality=q[(q.family_votes==q.best_family_votes)&(q.top_family_ties==1)&(q.family_votes>0)]
    conflict=plurality[plurality.distinct_cars>1]
    tie_races=set(multi.race_id)-set(conflict.race_id)
    result={
      "priority_any":first,
      "unanimous_any":one,
      "single_rule_only":one[one.rule_votes==1],
      "same_family_multiple":one[(one.rule_votes>=2)&(one.family_votes==1)],
      "unanimous_2families":one[one.family_votes>=2],
      "unanimous_3families":one[one.family_votes>=3],
      "plurality_any":plurality,
      "plurality_2families":plurality[plurality.family_votes>=2],
      "conflict_priority":first[first.race_id.isin(set(multi.race_id))],
      "conflict_family_plurality":conflict,
      "conflict_family_2plus":conflict[conflict.family_votes>=2],
      "conflict_tie_priority":first[first.race_id.isin(tie_races)]
    }
    # Baseline: best single rule in the validation-ranked portfolio.
    result["top_single_rule"]=x[x.method==keys[0]]
    for name,g in result.items():
        assert not g.duplicated("race_id").any(),name
    return result
def main():
    frozen=json.loads((OUT/"frozen_rule_selection.json").read_text())
    p=pd.read_csv(OUT/"frozen_rule_predictions.csv.gz",dtype={"race_id":str})
    u=pd.read_csv(OUT/"universe.csv.gz",dtype={"race_id":str})
    family={r["method"]:r["family"] for r in frozen["rules"]}
    allsel=[]
    for portfolio,keys in frozen["portfolios"].items():
        for policy,g in decisions(p,keys,family).items():
            if g.empty:continue
            cols=["race_id","car","date"]
            allsel.append(g[cols].assign(portfolio=portfolio,policy=policy))
    a=pd.concat(allsel,ignore_index=True)
    assert not a.duplicated(["portfolio","policy","race_id"]).any()
    assert set(a.race_id)<=set(u.race_id)
    # Persist decisions before attaching any outcome or payout.
    path=OUT/"frozen_portfolio_predictions.csv.gz"
    a.to_csv(path,index=False,compression="gzip")
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    outcome=pd.read_csv(OUT/"outcomes.csv.gz",dtype={"race_id":str})
    assert not outcome.duplicated(["race_id","car"]).any()
    pay=pd.read_csv(SOURCE/"matched_payouts.csv.gz",dtype={"race_id":str})
    pay=pay.pivot(index="race_id",columns="ticket",values="odds").reindex(columns=["exacta","trifecta"])
    a=a.merge(outcome,on=["race_id","car"],how="left",validate="many_to_one")
    assert a.y.notna().all()
    a=a.join(pay,on="race_id",validate="many_to_one")
    u["period"]=np.where(u.date<END,"validation","comparison")
    a["period"]=np.where(a.date<END,"validation","comparison")
    a["month"]=a.date.str[:7];u["month"]=u.date.str[:7]
    den=u.groupby("period").size().to_dict()
    monthlyden=u.groupby("month").size().to_dict()
    a=a.merge(u[["race_id","cls","stage","grade"]],on="race_id",validate="many_to_one")
    rows=[];monthly=[];subgroups=[]
    for (portfolio,policy,period),g in a.groupby(["portfolio","policy","period"]):
        rows.append({"portfolio":portfolio,"policy":policy,"period":period,**stats(g,den[period])})
        for month,h in g.groupby("month"):
            monthly.append({"portfolio":portfolio,"policy":policy,"period":period,"month":month,**stats(h,monthlyden[month])})
        for col in ("cls","stage"):
            for val,h in g.groupby(col):
                subgroups.append({"portfolio":portfolio,"policy":policy,"period":period,"cohort":col+":"+str(val),**stats(h,int(((u.period==period)&(u[col]==val)).sum()))})
    A=pd.DataFrame(rows);M=pd.DataFrame(monthly)
    A.to_csv(OUT/"portfolio_results.csv",index=False)
    M.to_csv(OUT/"monthly_results.csv",index=False)
    pd.DataFrame(subgroups).to_csv(OUT/"subgroup_results.csv",index=False)
    # Individual candidate results, including the exact conditions, for adoption review.
    indiv=p.merge(outcome,on=["race_id","car"],validate="many_to_one").join(pay,on="race_id",validate="many_to_one")
    indiv["period"]=np.where(indiv.date<END,"validation","comparison")
    lookup={r["method"]:r for r in frozen["rules"]}
    single=[]
    for k,g in indiv.groupby("method"):
        single.append({**lookup[k],"periods":{period:stats(h,den[period]) for period,h in g.groupby("period")}})
    save("individual_candidates.json",single)
    # Compare only validation performance to nominate policies. Diagnostic
    # subsets (single/conflict only) are NOT candidate operational policies.
    policies=["priority_any","unanimous_any","unanimous_2families","unanimous_3families","plurality_any","plurality_2families","top_single_rule"]
    v=A[(A.period=="validation")&A.policy.isin(policies)&(A.both_hit>=20)&(A.both_matched>=40)].copy()
    fields=["capture","coverage","exacta_paired_median","trifecta_paired_median"]
    ar=v[fields].to_numpy()
    keep=[not np.any(np.all(ar>=x,axis=1)&np.any(ar>x,axis=1)) for x in ar]
    v=v.loc[keep].copy()
    v["balance_rank"]=v[fields].rank(pct=True).min(axis=1)
    nominees=v.sort_values(["balance_rank","both_hit","portfolio","policy"],ascending=[False,False,True,True])
    comparisons=[]
    for r in nominees.itertuples():
        g=A[(A.portfolio==r.portfolio)&(A.policy==r.policy)]
        comparisons.append({"portfolio":r.portfolio,"policy":r.policy,
             "validation_balance_rank":r.balance_rank,
             "periods":{x["period"]:{k:v for k,v in x.items() if k not in ("portfolio","policy","period")} for x in g.to_dict("records")}})
    save("summary.json",{"status":"completed","rule_count":len(frozen["rules"]),"candidate_rules_total":frozen["candidate_rules_total"],
         "screened_rules":frozen["screened_rules"],"stable_rules_before_alias_removal":frozen["stable_rules_before_alias_removal"],
         "stable_unique_rules":frozen["stable_unique_rules"],"exact_alias_groups":frozen["exact_alias_groups"],
         "portfolio_meta":frozen["portfolio_meta"],"prediction_sha256":digest,
         "universe":den,"policy_results":A.to_dict("records"),"validation_nominated_policies":comparisons,
         "note":"No final selection or claim of return/profit. July-October was examined in previous research. No genuinely unseen post-October data available in this branch."})
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    print("COMPLETE",len(single),"rules",len(A),"policy-period results",len(comparisons),"validation nominees",flush=True)
if __name__=="__main__":main()
