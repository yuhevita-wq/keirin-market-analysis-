"""Matched within-rider observational audit + separately locked historical economic test.
Association and causal identification are not interchangeable. No real purchases.
"""
import collections as C
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import train as raw
from edge_discovery import payouts,load_books
from outcome_structure import race_info,book_arrays
OUT=Path("within-rider-output");OUT.mkdir(exist_ok=True)
SEED=20261211
MECHANISMS={"teammate_gap":(1,2,3),"front_gap":(2,3),"rival_pressure":(0,1,2,3)}
COUNT=C.Counter()
# The same rider's announced role and exact race type are matched.
# Neither odds nor outcomes enter the matching algorithm.
def period(ds):
    return 0 if ds<"2024-01-01" else 1 if ds<"2025-01-01" else 2 if ds<"2026-01-01" else 3
def unit_alloc(prices):
    # 100 units (10,000 yen); nearest proportional-to-inverse-price allocation
    # with one unit minimum per selection, using only final market prices.
    n=len(prices)
    if not 1<=n<=100:raise ValueError("invalid event selection size")
    q=(100-n)*(1/prices)/(1/prices).sum()
    w=np.floor(q).astype(int)+1
    order=np.argsort(-(q-np.floor(q)),kind="stable")
    w[order[:100-w.sum()]]+=1
    return w
def collect():
    d=raw.load().sort_values(["race_date","race_id","car_no"])
    pay=payouts();rows=[];books={};year=None
    for date,day in d.groupby("race_date",sort=True):
        ds=str(date.date())
        if ds>="2026-07-01":break
        if year!=date.year:
            year=date.year;books=load_books(year);print("year",year,"books",len(books),flush=True)
        for rid,g in day.groupby("race_id",sort=False):
            if rid not in books:continue
            r=race_info(g)
            if r is None:continue
            book=json.loads(books[rid])["odds"]
            ba={m:book_arrays(r,m,book) for m in ("trio","trifecta")}
            if any(v is None or (rid,m) not in pay or pay[(rid,m)][0]!=v[4] for m,v in ba.items()):continue
            COUNT["joined_races"]+=1
            starts=g[["first_count","second_count","third_count","outside_count"]].sum(axis=1,min_count=4).to_numpy(float)
            b=np.divide(g.b_count.to_numpy(float),starts,out=np.full(len(g),np.nan),where=np.isfinite(starts)&(starts>0))
            scores=r["score"];lid=r["lid"];pos=r["pos"];role=r["role"];n=r["n"]
            leads=np.array([q[np.argmin(pos[q])] for q in r["groups"]])
            for i,row in enumerate(g.itertuples(index=False)):
                if not row.identity or not np.isfinite(b[i]) or not np.isfinite(row.win_rate):continue
                mate=np.flatnonzero((lid==lid[i])&(np.arange(n)!=i))
                front=np.flatnonzero((lid==lid[i])&(pos==pos[i]-1))
                rivals=leads[lid[leads]!=lid[i]]
                expo={}
                if len(mate):expo["teammate_gap"]=float(scores[mate].max()-scores[i])
                if len(front)==1:expo["front_gap"]=float(scores[front[0]]-scores[i])
                if len(rivals)>=2 and np.isfinite(b[rivals]).all():
                    expo["rival_pressure"]=int((b[rivals]>=.30).sum())
                z=dict(rid=rid,day=ds,date_int=date.toordinal(),period=period(ds),identity=row.identity,
                     car=int(row.car_no),field=n,role=int(role[i]),cls=str(row.class_group),
                     race_type=str(row.race_type),track=str(row.track),score=float(scores[i]),
                     sr=int(r["sr"][i]),b=float(b[i]),winrate=float(row.win_rate),
                     finish=float(r["actual"][i]),rank_outcome=float((n-r["actual"][i])/(n-1)))
                for m,(ix,price,p,w,win) in ba.items():
                    sel=np.any(ix==i,axis=1) if m=="trio" else ix[:,0]==i
                    j=np.flatnonzero(sel);hit=bool(sel[w]);q=p[j].sum()
                    units=unit_alloc(price[j]);paid=pay[(rid,m)][1]/100
                    z[m+"_hit"]=int(hit);z[m+"_p"]=float(q)
                    z[m+"_tickets"]=len(j);z[m+"_equal_return"]=float(paid if hit else 0)
                    z[m+"_dutch_return"]=float(paid*units[np.where(j==w)[0][0]] if hit else 0)
                for mechanism,value in expo.items():
                    if role[i] not in MECHANISMS[mechanism]:continue
                    high=value>= (2 if mechanism=="rival_pressure" else 2.)
                    low=value<= (0 if mechanism=="rival_pressure" else -2.)
                    if not (high or low):continue
                    rows.append({**z,"mechanism":mechanism,"side":int(high),"exposure":value})
        if date.day==1:print("month",ds,"joined",COUNT["joined_races"],flush=True)
    return pd.DataFrame(rows)
def match(d):
    records=[]
    for _,g in d.groupby(["identity","cls","field","role","race_type"],sort=True,dropna=False):
        h=g[g.side==1].sort_values(["date_int","rid"]);l=g[g.side==0].sort_values(["date_int","rid"])
        if h.empty or l.empty:continue
        H=h[["date_int","score","sr","b","winrate"]].to_numpy(float)
        L=l[["date_int","score","sr","b","winrate"]].to_numpy(float)
        # win_rate is a source percentage; 15 percentage-point caliper.
        limits=np.array([90.,2.,1.,.15,15.])
        candidates=[]
        for i,x in enumerate(H):
            delta=np.abs(L-x);ok=np.all(delta<=limits,axis=1)&(delta[:,0]>0)
            for j in np.flatnonzero(ok):
                dist=float((delta[j]/limits).sum())
                if h.iloc[i].track!=l.iloc[j].track:dist+=.25
                candidates.append((dist,i,int(j)))
        usedh=set();usedl=set()
        for dist,i,j in sorted(candidates):
            if i in usedh or j in usedl:continue
            usedh.add(i);usedl.add(j)
            a=h.iloc[i];b=l.iloc[j]
            rec={"identity":a.identity,"high_day":a.day,"low_day":b.day,
                 "high_rid":a.rid,"low_rid":b.rid,"distance":dist}
            for col in ["rank_outcome","score","sr","b","winrate","trio_hit","trio_p","trifecta_hit","trifecta_p"]:
                rec["high_"+col]=float(a[col]);rec["low_"+col]=float(b[col]);rec["diff_"+col]=float(a[col]-b[col])
            for m in ("trio","trifecta"):
                rec["diff_"+m+"_residual"]=rec["diff_"+m+"_hit"]-rec["diff_"+m+"_p"]
            records.append(rec)
    return pd.DataFrame(records)
def ci_cluster(d,col,cluster):
    a=d.groupby(cluster)[col].agg(["sum","count"]).to_numpy(float)
    if len(a)<20:return None
    rng=np.random.default_rng(SEED);v=[]
    for _ in range(2000):
        b=a[rng.integers(0,len(a),len(a))].sum(0);v.append(b[0]/b[1])
    return np.quantile(v,[.025,.975]).tolist()
def summarize(d,m,side):
    if d.empty:return {"pairs":0}
    sign=1 if side else -1
    x=d.copy()
    for k in ("hit","p","residual"):
        x["signed_"+k]=sign*x["diff_"+m+"_"+k]
    x["signed_rank"]=sign*x.diff_rank_outcome
    prefix="high_" if side else "low_";other="low_" if side else "high_"
    return dict(pairs=len(x),riders=x.identity.nunique(),target_hit=float(x[prefix+m+"_hit"].mean()),
      comparison_hit=float(x[other+m+"_hit"].mean()),target_market=float(x[prefix+m+"_p"].mean()),
      comparison_market=float(x[other+m+"_p"].mean()),effect=float(x.signed_hit.mean()),
      market_effect=float(x.signed_p.mean()),residual_effect=float(x.signed_residual.mean()),
      rank_effect=float(x.signed_rank.mean()),effect_rider_ci95=ci_cluster(x,"signed_hit","identity"),
      residual_rider_ci95=ci_cluster(x,"signed_residual","identity"),
      balance={k:float(x["diff_"+k].mean()) for k in ("score","sr","b","winrate")})
def policy(d,side,m):
    # Apply to ALL eligible target-side races, independently of matching.
    # One target per race, chosen by exposure extremity then car number.
    z=d[d.side==side].copy()
    if z.empty:return {"races":0}
    z=z.sort_values(["rid","exposure","car"],ascending=[True,not bool(side),True]).drop_duplicates("rid")
    n=len(z);hit=z[m+"_hit"];p=z[m+"_p"]
    eq=z[m+"_equal_return"];tickets=z[m+"_tickets"]
    du=z[m+"_dutch_return"]
    days=z.assign(stake=100,paid=du).groupby("day")[["stake","paid"]].sum().to_numpy(float)
    rng=np.random.default_rng(SEED);v=[]
    if len(days)>=20:
        for _ in range(2000):
            a=days[rng.integers(0,len(days),len(days))].sum(0);v.append(a[1]/a[0])
    return dict(races=n,hits=int(hit.sum()),market_expected=float(p.sum()),actual_hit_rate=float(hit.mean()),
      market_hit_rate=float(p.mean()),market_lift=float(hit.sum()/p.sum()),
      equal_roi=float(eq.sum()/tickets.sum()),equal_stake_yen=int(tickets.sum()*100),
      equal_return_yen=round(eq.sum()*100),dutch_roi=float(du.sum()/(n*100)),
      dutch_stake_yen=n*10000,dutch_return_yen=round(du.sum()*100),
      dutch_roi_without_largest=float((du.sum()-du.max())/(n*100)),
      dutch_day_ci95=np.quantile(v,[.025,.975]).tolist() if v else None)
def association_gate(a):
    return bool(a["pairs"]>=100 and a["riders"]>=30 and a["effect"]>=.05 and
        a["residual_effect"]>=.03 and a["effect_rider_ci95"] and a["effect_rider_ci95"][0]>0 and
        a["residual_rider_ci95"] and a["residual_rider_ci95"][0]>0)
def econ_gate(a,threshold=1.10):
    return bool(a["races"]>=100 and a["hits"]>=20 and a["dutch_roi"]>=threshold and a["dutch_roi_without_largest"]>1)
def main():
    d=collect()
    print("COLLECTED",json.dumps({"rows":len(d),"joined":dict(COUNT),"by_period":d.groupby("period").rid.nunique().to_dict()}),flush=True)
    # Match independent temporal blocks, select from 2021–24 only.
    matched={};allpairs=[]
    for (mech,role,pid),g in d.groupby(["mechanism","role","period"],sort=True):
        p=match(g);matched[(mech,int(role),int(pid))]=p
        if not p.empty:
            p=p.assign(mechanism=mech,role=role,period=pid);allpairs.append(p)
        print("MATCH",mech,int(role),int(pid),len(p),flush=True)
    if allpairs:pd.concat(allpairs).to_csv(OUT/"matched_pairs.csv.gz",index=False)
    results=[];locked=[]
    for (mech,role),g in d.groupby(["mechanism","role"],sort=True):
        for m in ("trio","trifecta"):
            for side in (0,1):
                a=[summarize(matched.get((mech,int(role),pid),pd.DataFrame()),m,side) for pid in (0,1)]
                e=[policy(g[g.period==pid],side,m) for pid in (0,1)]
                row={"mechanism":mech,"role":int(role),"market":m,"target_side":side,"discovery_association":a,"discovery_economic":e}
                row["discovery_pass"]=all(map(association_gate,a)) and all(map(econ_gate,e))
                results.append(row)
                if row["discovery_pass"]:locked.append(row)
    (OUT/"locked_discovery.json").write_text(json.dumps(locked,ensure_ascii=False,indent=2))
    print("DISCOVERY_LOCK",json.dumps({"total":len(results),"locked":locked},ensure_ascii=False),flush=True)
    # Diagnostics for every predeclared contrast; no failed candidate can be promoted.
    for row in results:
        mech=row["mechanism"];role=row["role"];m=row["market"];side=row["target_side"]
        g=d[(d.mechanism==mech)&(d.role==role)]
        for pid,label in [(2,"validation"),(3,"test")]:
            a=summarize(matched.get((mech,role,pid),pd.DataFrame()),m,side);e=policy(g[g.period==pid],side,m)
            row[label+"_association"]=a;row[label+"_economic"]=e
            prior=row["discovery_pass"] if pid==2 else row["validation_pass"]
            row[label+"_pass"]=bool(prior and association_gate(a) and econ_gate(e) and e["dutch_day_ci95"] and e["dutch_day_ci95"][0]>1)
    report={"joined_races":COUNT["joined_races"],"results":results,"passed":sum(x["test_pass"] for x in results),
      "limits":["observational matching cannot prove causation; unmeasured form, tactics, assignment and selection bias remain","rider identity provisional","final market odds used retrospectively, no verified executable pre-close odds","3 event exposure families predeclared, not exhaustive","periods overlap earlier studies, not new prospective data","historical simulations only; rounded equal-payout allocation diagnostic, not live bet","rider-cluster intervals do not fully account for shared races"]}
    (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("WITHIN_RIDER_RESULT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
