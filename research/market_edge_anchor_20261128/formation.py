"""Formation policy learning on the fixed four-condition cohort only."""
from train import load,book,feats,OUT
from itertools import combinations,permutations,product
from collections import defaultdict,Counter
import csv,gzip,json,math,re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
KINDS={"exacta":("2車単",2,True),"quinella":("2車複",2,False),"wide":("ワイド",2,False),"trio":("3連複",3,False),"trifecta":("3連単",3,True)}
def payments(ids):
    out=defaultdict(lambda:defaultdict(set))
    for family in ("2025","2026_h1","a_class_12","a3_challenge","all_classes"):
        for p in Path("data",family).rglob("payouts.csv"):
            with p.open(encoding="utf-8-sig",newline="") as f:
                for x in csv.DictReader(f):
                    rid=x.get("race_id")
                    if rid not in ids or x.get("status","paid") not in ("paid",""):continue
                    label=x.get("ticket_type") or x.get("bet_code") or x.get("bet_type")
                    for kind,(name,k,ordered) in KINDS.items():
                        if label not in (kind,name):continue
                        t=tuple(map(int,re.findall(r"\d+",str(x.get("combination","")))))
                        try:v=int(str(x.get("payout_yen","")).replace(",",""))
                        except ValueError:continue
                        if len(t)==k and len(set(t))==k and v>=100:
                            out[rid][kind].add((t if ordered else tuple(sorted(t)),v))
    return out
def collect():
    cards=load();out={};seen=set()
    for year in (2025,2026):
        with gzip.open(Path("data/odds_only")/f"odds_{year}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                obj=json.loads(line);rid=obj["race_id"]
                if rid not in cards or rid in seen:continue
                g=cards[rid];date=g.race_date.iloc[0]
                if date<"2025-07-01":continue
                cars=tuple(sorted(map(int,g.car)))
                three=book(obj["odds"].get("3連単",{}),cars,3,True);trio=book(obj["odds"].get("3連複",{}),cars,3,False)
                if three is None or trio is None:continue
                seen.add(rid);fs=feats(g,cars)
                p2={a:sum(v for t,v in three.items() if a in t[:2]) for a in cars}
                p3={a:sum(v for t,v in trio.items() if a in t) for a in cars}
                p1={a:sum(v for t,v in three.items() if a==t[0]) for a in cars}
                ent=-sum(p*math.log(p) for p in trio.values())/math.log(len(trio))
                h=lambda a,k:fs[a][k] if np.isfinite(fs[a][k]) else -1
                A={a for a in cars if h(a,"history_top2")>0.036474499851465225 and a>3 and p2[a]>0.07931389287114143}
                C={a for a in cars if h(a,"history_top2")<=0.036474499851465225}
                Cclean={a for a in C if h(a,"history_top2")>=0 and h(a,"history_n")>0}
                B={ab for ab in combinations(cars,2) if max(ab)>3 and max(h(a,"line_position") for a in ab)>2.5 and ent>0.7395333647727966}
                D={ab for ab in combinations(cars,2) if max(ab)<=3 and min(h(a,"history_n") for a in ab)>45.5}
                if not(A and B and C and D):continue
                podium=tuple(int(g.loc[g.pos==i,"car"].iloc[0]) for i in (1,2,3))
                out[rid]=dict(date=date,cars=cars,A=A,B=B,C=C,Cclean=Cclean,D=D,p1=p1,p2=p2,p3=p3,ent=ent,podium=podium,three=three,trio=trio)
    return out
def verified(r,kind,p):
    podium=r["podium"]
    expected={"exacta":{podium[:2]},"quinella":{tuple(sorted(podium[:2]))},"wide":set(combinations(sorted(podium),2)),"trio":{tuple(sorted(podium))},"trifecta":{podium}}[kind]
    d=dict(p)
    return d if set(d)==expected and len(p)==len(expected) else None
def candidates(r,kind):
    cars=r["cars"]; A=r["A"]; B=r["B"]; C=r["C"];D=r["D"];bm=set(a for t in B for a in t)
    prob=r["p2"] if kind in ("exacta","quinella") else r["p3"]
    rank=sorted(cars,key=lambda a:(-prob[a],a))
    pairs=sorted(combinations(cars,2),key=lambda ab:(-sum(prob[a] for a in ab),ab))
    # Role assignment and width are explicit policy actions, not fitted thresholds.
    pools={"A":A,"B_member":bm,"A_and_B":A&bm,"A_or_B":A|bm,"market":set(cars)}
    pairpools={"B_pair":B,"A_pair":{ab for ab in pairs if set(ab)<=A},
       "A_plus_B":{ab for ab in pairs if set(ab)&A and set(ab)&bm},"market":set(pairs)}
    def accept(t,filtermode):
        if filtermode in ("avoid_C","avoid_both") and set(t)&C:return False
        if filtermode in ("avoid_D","avoid_both") and any(set(ab)<=set(t) for ab in D):return False
        return True
    def norm(t):
        return t if KINDS[kind][2] else tuple(sorted(t))
    for filt,width in product(("none","avoid_C","avoid_D","avoid_both"),(2,3,4,9)):
        for pname,pool in pools.items():
            for nanchor in (1,2):
                for shape in (("flow",) if kind!="trifecta" else ("head","reverse","both")):
                    anchors=[a for a in rank if a in pool and not(filt in ("avoid_C","avoid_both") and a in C)][:nanchor]
                    if len(anchors)!=nanchor:continue
                    tickets=set()
                    for a in anchors:
                        others=[b for b in rank if b!=a and accept((a,b),filt)][:width]
                        if kind in ("exacta","quinella","wide"):
                            for b in others:
                                tickets.add(norm((a,b)))
                                if kind=="exacta":tickets.add((b,a))
                        elif kind=="trio":
                            tickets.update(norm((a,*ab)) for ab in combinations(others,2) if accept((a,*ab),filt))
                        else:
                            for b,c in permutations(others,2):
                                if not accept((a,b,c),filt):continue
                                if shape in ("head","both"):tickets.add((a,b,c))
                                if shape in ("reverse","both"):tickets.add((b,a,c))
                    if tickets:yield f"{pname}/{nanchor}anchor/{shape}/{filt}/w{width}",tickets
        if kind in ("trio","trifecta","wide","quinella","exacta"):
            for pname,pool in pairpools.items():
                for npair in (1,2):
                    chosen=[ab for ab in pairs if ab in pool and accept(ab,filt)][:npair]
                    if len(chosen)!=npair:continue
                    tickets=set()
                    for a,b in chosen:
                        if kind in ("wide","quinella","exacta"):
                            tickets.add(norm((a,b)))
                            if kind=="exacta":tickets.add((b,a))
                        else:
                            for c in [c for c in rank if c not in (a,b) and accept((a,b,c),filt)][:width]:
                                if kind=="trio":tickets.add(norm((a,b,c)))
                                else:tickets.update(permutations((a,b,c)))
                    if tickets:yield f"{pname}/{npair}pair/pairflow/{filt}/w{width}",tickets
        if kind=="trio":
            for pname,pool in pools.items():
                axes=[a for a in rank if a in pool and not(filt in ("avoid_C","avoid_both") and a in C)][:3]
                if len(axes)!=3:continue
                others=[a for a in rank if a not in axes and not(filt in ("avoid_C","avoid_both") and a in C)][:width]
                ts={norm((*ab,c)) for ab in combinations(axes,2) for c in (*axes,*others) if c not in ab and accept((*ab,c),filt)}
                if ts:yield f"{pname}/3anchor/atleast2/{filt}/w{width}",ts
def market(r,kind,tickets):
    if kind=="trifecta":return sum(r["three"][t] for t in tickets)
    if kind=="trio":return sum(r["trio"][t] for t in tickets)
    if kind=="wide":return sum(v for t,v in r["trio"].items() if any(set(ab)<=set(t) for ab in tickets))
    if kind=="exacta":return sum(v for t,v in r["three"].items() if t[:2] in tickets)
    return sum(v for t,v in r["three"].items() if tuple(sorted(t[:2])) in tickets)
def period(date):
    return "train" if date<"2026-01-01" else "validation" if date<"2026-04-01" else "test"
def summarize(z,total):
    if not len(z):return dict(races=0,eligible=total,roi=None)
    roi=float(z.gross.mean());stake=int(z.points.sum()*100);pay=float(z.payout.sum())
    return dict(races=len(z),eligible=total,roi=100*roi,point_equal_roi=100*pay/stake,
        hit_rate=float(z.hit.mean()),mean_points=float(z.points.mean()),mean_hit_payout=float(z.loc[z.hit,"payout"].mean()) if z.hit.any() else None,
        templates={str(k):int(v) for k,v in z.template.value_counts().head(12).items()})
def features(z,context):
    x={"template":z["template"],"points":z["points"],"market_mass":z["market_mass"]}
    if context:
        for k in ("n","nA","nB","nC","nD","entropy","market_max"):
            x[k]=z[k];x[z["template"]+":"+k]=z[k]
    return x
def main():
    races=collect();print("COHORT",dict(Counter(period(r["date"]) for r in races.values())),flush=True)
    pay=payments(set(races));allrows=[];coverage=Counter()
    for rid,r in races.items():
        for kind in KINDS:
            pp=verified(r,kind,pay[rid].get(kind,set()))
            if pp is None:coverage[kind+"_missing"]+=1;continue
            coverage[kind+"_valid"]+=1
            for name,ts in candidates(r,kind):
                pts=len(ts);v=sum(pp.get(t,0) for t in ts)
                allrows.append(dict(rid=rid,date=r["date"],period=period(r["date"]),kind=kind,clean=bool(r["Cclean"]),
                  template=name,points=pts,payout=v,gross=v/(100*pts),hit=v>0,market_mass=market(r,kind,ts),
                  n=len(r["cars"]),nA=len(r["A"]),nB=len(r["B"]),nC=len(r["C"]),nD=len(r["D"]),entropy=r["ent"],market_max=max(r["p3"].values()),
                  tickets=";".join("-".join(map(str,t)) for t in sorted(ts))))
    d=pd.DataFrame(allrows);del allrows
    print("COVERAGE",dict(coverage),"candidates",len(d),flush=True)
    report={"cohort":dict(Counter(period(r["date"]) for r in races.values())),"coverage":dict(coverage),"results":{},"limitations":[
        "Five bet types only; two bracket bet types not evaluated. Exacta/quinella/wide market probabilities are proxies from trifecta/trio, official actual payouts required for all.",
        "All four original conditions frozen; clean cohort requires at least one nonmissing C candidate, but original C filters retained for same policy sensitivity.",
        "Small repeated historical cohort and final odds; no live or independent holdout. Equal race stake evaluation uses fractional normalization, point-equal ROI also reported.",
        "Ridge learns actual formation gross, not rider ranks alone. Fixed candidate templates and width/filter choices are engineering assumptions. No site or live betting changes."]}
    decisions=[]
    for mode in ("original","observed_history_only"):
        report["results"][mode]={}
        for kind in KINDS:
            sub=d[(d.kind==kind)&(d.clean if mode!="original" else True)].copy()
            groups={p:sub[sub.period==p] for p in ("train","validation","test")}
            totals={p:int(g.rid.nunique()) for p,g in groups.items()}
            if min(totals.values())<20:report["results"][mode][kind]=dict(eligible=totals,status="insufficient");continue
            # Each race contributes total weight one. Policy choice on validation only.
            tr=groups["train"];w=1/tr.groupby("rid").rid.transform("size").to_numpy()
            options=[]
            for context in (False,True):
                v=DictVectorizer();X=v.fit_transform([features(z,context) for z in tr.to_dict("records")])
                for alpha in (10,100,1000):
                    m=Ridge(alpha=alpha,solver="lsqr").fit(X,tr.gross,sample_weight=w)
                    result={}
                    for p,g in groups.items():
                        z=g.copy();z["score"]=m.predict(v.transform([features(x,context) for x in g.to_dict("records")]))
                        z=z.loc[z.groupby("rid").score.idxmax()].copy()
                        result[p]=z
                    options.append((f"ridge_context{context}_alpha{alpha}",result))
            # Strong simple fixed-template baseline, picked in training, no use of validation/test outcomes.
            agg=tr.groupby("template").agg(n=("rid","nunique"),roi=("gross","mean"))
            agg=agg[agg.n>=.8*totals["train"]]
            if len(agg):
                name=agg.roi.idxmax()
                options.append(("fixed:"+name,{p:g[g.template==name].copy() for p,g in groups.items()}))
            # Prefer validated equal-race gross per eligible race, unfilled races count as zero net.
            def score(opt):
                z=opt[1]["validation"];return float((z.gross-1).sum()/totals["validation"])
            name,chosen=max(options,key=score)
            report["results"][mode][kind]=dict(eligible=totals,selected_policy=name,
               candidate_validation={n:summarize(z["validation"],totals["validation"]) for n,z in options},
               selected={p:summarize(z,totals[p]) for p,z in chosen.items()})
            for p,z in chosen.items():
                z=z.copy();z["mode"]=mode;z["policy"]=name;decisions.append(z)
            print("POLICY",mode,kind,name,report["results"][mode][kind]["selected"],flush=True)
    if decisions:pd.concat(decisions,ignore_index=True).to_csv(OUT/"formation_decisions.csv.gz",index=False,compression="gzip")
    (OUT/"formation_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print("FORMATION_RESULT",json.dumps(report,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=="__main__":main()
