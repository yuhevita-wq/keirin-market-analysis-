"""Frozen Haruq ranking on corrected histories and newly selected races.
No fitting, no bankroll, no site change. Compare fixed matched counts and bounded adaptive counts.
"""
from clean_interactions import *
from release_adaptive import count_features,linear
import release_predict as rp
DEST=Path("clean_frozen_comparison_output");DEST.mkdir(exist_ok=True)
def memberships(r):
    f=r["fs"];cars=r["cars"]
    r["A"]={a for a in cars if f[a]["history_top2"]>0.036474499851465225 and a>3 and r["p2"][a]>0.07931389287114143}
    r["C"]={a for a in cars if f[a]["history_top2"]<=0.036474499851465225}
    r["Cclean"]=r["C"]
    r["B"]={ab for ab in combinations(cars,2) if max(ab)>3 and max(f[a]["line_position"] for a in ab)>2.5 and r["ent"]>0.7395333647727966}
    r["D"]={ab for ab in combinations(cars,2) if max(ab)<=3 and min(f[a]["history_n"] for a in ab)>45.5}
def summary(d):
    v=payout_metrics(d.to_dict("records"))
    if len(d):
        v["hit_rate"]=float((d.payout>0).mean());v["mean_points"]=float(d.points.mean())
    return v
def main():
    prior=pd.read_csv("clean/fixed_unit_results.csv.gz",dtype={"rid":str})
    gain=pd.read_csv("clean/race_probability_gain.csv.gz",dtype={"rid":str})
    report0=json.loads(Path("clean/report.json").read_text())
    selected=set(gain.loc[gain.leaf.isin(report0["conditions"]["selected_leaves"]),"rid"])
    races=collect_clean()
    pay=payments(set(races))
    frozen=json.loads(Path("frozen/models.json").read_text())
    cm={k:json.loads(Path("adaptive/count_model_"+k+".json").read_text()) for k in BET}
    rows=[];coverage=Counter()
    for rid,r in races.items():
        s=stage(r["date"])
        if s not in ("validation","test"):continue
        memberships(r);qualified=all(r[k] for k in ("A","B","C","D"))
        coverage[s+"_all"]+=1;coverage[s+"_new"]+=rid in selected;coverage[s+"_old"]+=qualified;coverage[s+"_intersection"]+=qualified and rid in selected
        for kind in BET:
            y=verified(r,kind,pay[rid].get(kind,set()))
            if y is None:continue
            q=rp.market_probabilities(r,kind)
            rank=sorted(((rp.score(frozen["models"][kind],rp.feature(r,t,v,kind)[1]),v,t) for t,v in q.items()),key=lambda z:(-z[0],-z[1],z[2]))
            L,U=BOUNDS[kind];L=min(L,len(rank));U=min(U,len(rank));f=count_features(r,rank)
            k=max(range(L,U+1),key=lambda k:linear(cm[kind],f[k-1]))
            for mode,n in (("haruq_fixed",L),("haruq_adaptive",k)):
                chosen=[t for _,_,t in rank[:n]]
                rows.append(dict(rid=rid,date=r["date"],stage=s,kind=kind,mode=mode,selected=rid in selected,qualified=qualified,points=n,payout=sum(y.get(t,0) for t in chosen),tickets=";".join("-".join(map(str,t)) for t in chosen)))
    d=pd.DataFrame(rows)
    flags=d[["rid","kind","qualified"]].drop_duplicates()
    prior=prior.merge(flags,on=["rid","kind"],how="inner",validate="many_to_one")
    d=pd.concat([d,prior],ignore_index=True)
    report={"coverage":dict(coverage),"bounds":BOUNDS,"results":{},"limitations":["Haruq frozen release from 46148673944 and adaptive count coefficients from 46151348218; live website not inspected.","Old model trained with potentially outcome-dependent missingness; old features recalculated from corrected observed histories. Applying rank outside original all-four qualifying cohort is deliberate extrapolation, not validated production behavior.","New race condition frozen from 46322209246. Fixed minimum counts compare equal stakes; adaptive counts reported separately. No retraining. Final odds, reused historical evaluation, missing actual odds books for three bet types."]}
    print("FROZEN_COMPARE_COVERAGE",json.dumps(report["coverage"]),flush=True)
    for kind in BET:
        item={}
        for (s,mode),z in d[d.kind==kind].groupby(["stage","mode"]):
            item.setdefault(s,{})[mode]={k:summary(v) for k,v in (("all",z),("new_condition",z[z.selected]),("old_four",z[z.qualified]),("intersection",z[z.selected&z.qualified]))}
        report["results"][kind]=item
        print("FROZEN_COMPARE_KIND",kind,json.dumps(item,allow_nan=False),flush=True)
    save(DEST/"report.json",report)
    d.to_csv(DEST/"comparison.csv.gz",index=False,compression="gzip")
    print("FROZEN_COMPARE_DONE",flush=True)
if __name__=="__main__":main()
