"""Research-only bankroll experiment; no wagers, no deployment.
Final-price retrospective screening, not a live executable strategy.
The two plaintext markets are phase 1; sealed five other markets not claimed.
"""
import gzip, hashlib, json, math, os, re, sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research/deletion_ai"))
from secure_seven_bet_bridge import verified_results, race_day

M=("3連単","3連複")
N=12
STARTS=(1000,5000)
TARGET=100000
POINTS=(2,3,4,5)
THRESH=(0.95,1.00,1.05,1.10,1.20,1.35)
HORIZON=90
AUDIT=json.loads((ROOT/"data/audits/odds_only_export.json").read_text())
OUT=Path(os.environ.get("CAPITAL_OUTPUT","capital-results"))

def rows(year,stats):
    p=ROOT/f"data/odds_only/odds_{year}.jsonl.gz"
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    assert h.hexdigest()==AUDIT["years"][str(year)]["sha256"]
    results,labels=verified_results(year)
    seen=set()
    with gzip.open(p,"rt",encoding="utf8") as f:
        for line in f:
            a=json.loads(line);stats["raw"]+=1
            rid=str(a["race_id"]);day=race_day(rid)
            if rid in seen:raise ValueError("duplicate race")
            seen.add(rid)
            if not day or not day.startswith(str(year)) or (year==2026 and day>"2026-06-30"):
                stats["invalid_date"]+=1;continue
            finish=results.get(rid)
            if finish is None:
                stats["missing_result"]+=1;continue
            try:
                x=a["odds"]
                kt=sorted(x[M[0]]);ku=sorted(x[M[1]])
                pt=np.array([float(x[M[0]][k]) for k in kt])
                pu=np.array([float(x[M[1]][k]) for k in ku])
                if min(pt.min(),pu.min())<1 or not np.isfinite(pt).all() or not np.isfinite(pu).all():raise ValueError()
                ui={k:i for i,k in enumerate(ku)}
                ix=np.array([ui["=".join(sorted(k.split("-")))] for k in kt])
                if len(kt)!=len(ku)*6 or not np.all(np.bincount(ix,minlength=len(ku))==6):raise ValueError()
                y=(kt.index("-".join(map(str,finish))),ku.index("=".join(map(str,sorted(finish)))))
                n=len({v for k in kt for v in k.split("-")})
                if len(ku)!=math.comb(n,3) or len(ku)<max(POINTS):raise ValueError()
                t=str(a.get("race_type",""))
                if re.search("ガールズ|女子|L級",t):raise ValueError()
            except (KeyError,ValueError,IndexError,TypeError):
                stats["invalid_book_or_result"]+=1;continue
            q=1/pt;q/=q.sum()
            u=1/pu;u/=u.sum()
            cross=np.bincount(ix,weights=q,minlength=len(u))
            ct=u[ix]*q/np.maximum(cross[ix],1e-15)
            rtype=(float("予選" in t),float("決勝" in t),float("S級" in t),float("G1" in t or "G2" in t))
            features=[]
            for p0,base,alt in ((pt,q,ct),(pu,u,cross)):
                lp=np.log(base);d=np.clip(np.log(np.maximum(alt,1e-15))-lp,-5,5)
                rel=lp-lp.max()
                z=np.log(p0)/6
                gap=np.full(len(lp),np.log(base.max())+np.log(len(base)))
                cols=[z,z*z,rel/5,d,d*d/5,d*z,rel*gap/5,z*(n-7),
                      z*rtype[0],z*rtype[1],z*rtype[2],z*rtype[3]]
                features.append((p0,lp,np.column_stack(cols)))
            stats["usable"]+=1
            yield day,rid,y,features
    assert stats["raw"]==AUDIT["years"][str(year)]["complete_races"]
    if stats["usable"]<500:raise ValueError("insufficient year coverage")

def probs(lp,X,w):
    s=lp+X@w;s-=s.max()
    p=np.exp(s);return p/p.sum()

def train():
    w=np.zeros((2,N))
    stats={}
    for epoch in range(2):
        g=np.zeros_like(w);count=0;steps=0
        for year in range(2021,2025):
            s=Counter()
            for _,_,y,fs in rows(year,s):
                for j,(_,lp,X) in enumerate(fs):
                    p=probs(lp,X,w[j])
                    g[j]+=X[y[j]]-p@X
                count+=1
                if count==128:
                    steps+=1;w+=0.08*(g/count-0.002*w)/math.sqrt(1+steps/1000)
                    g.fill(0);count=0
            stats[f"{epoch}:{year}"]=dict(s)
            print("TRAIN",epoch,year,s["usable"],flush=True)
        if count:w+=0.08*(g/count-0.002*w)
    return w,stats

def predict_year(year,w):
    stats=Counter();out=[]
    loss=np.zeros((2,2))
    for day,rid,y,fs in rows(year,stats):
        scores=[];pay=[]
        for j,(price,lp,X) in enumerate(fs):
            p=probs(lp,X,w[j])
            loss[j]+=[-lp[y[j]],-math.log(max(p[y[j]],1e-15))]
            ev=p*price
            order=np.argsort(-ev,kind="stable")[:max(POINTS)]
            scores.append(np.cumsum(ev[order])/np.arange(1,len(order)+1))
            pay.append(np.cumsum(np.where(order==y[j],np.rint(price[order]*100),0)).astype(int))
        out.append((day,rid,np.array(scores),np.array(pay)))
    out.sort(key=lambda r:(r[0],r[1]))
    stats["market_vs_model_logloss"]=(loss/stats["usable"]).tolist()
    print("PREDICT",year,stats["usable"],flush=True)
    return out,dict(stats)

def ledger(pred,threshold,k,market):
    # Select a single market by model score, no result-dependent selection.
    # Only final odds are available; estimated payout, not official settlement.
    byday=defaultdict(list);mix=Counter()
    for day,rid,score,pay in pred:
        possible=(0,1) if market=="auto" else (M.index(market),)
        j=max(possible,key=lambda j:score[j,k-1])
        if score[j,k-1]>=threshold:
            byday[day].append((float(score[j,k-1]),rid,k*100,int(pay[j,k-1]),M[j]))
            mix[M[j]]+=1
    for day in byday:
        byday[day].sort(key=lambda x:(-x[0],x[1]))
    return byday,mix

def simulate(books,first,last,initial,k):
    # All purchases on one day reserve cash before any same-day payout.
    # No fabricated intraday chronological order or recycling of unsettled cash.
    cash=initial;peak=initial;dd=0;mincash=initial;stake=paid=hits=nr=0
    day=first;status="not_reached";reach=None
    while day<=last:
        rest=cash;win=0
        for _,_,cost,payout,_ in books.get(day.isoformat(),[]):
            if cost>rest:continue
            rest-=cost;win+=payout;stake+=cost;paid+=payout
            hits+=int(payout>0);nr+=1
        cash=rest+win;mincash=min(mincash,rest)
        peak=max(peak,cash);dd=max(dd,peak-cash)
        if cash>=TARGET:
            status="reached";reach=(day-first).days+1;break
        if cash<k*100:
            status="below_minimum";break
        day+=timedelta(days=1)
    return dict(status=status,ending=cash,stake=stake,payout=paid,races=nr,hits=hits,
                max_drawdown=dd,min_unsettled_cash=mincash,days_to_target=reach)

def assess(books,first,last,initial,k):
    days=[];d=first
    while d+timedelta(days=HORIZON-1)<=last:
        days.append(d);d+=timedelta(days=7)
    if not days:raise ValueError("no complete evaluation windows")
    sims=[simulate(books,d,d+timedelta(days=HORIZON-1),initial,k) for d in days]
    reached=[s for s in sims if s["status"]=="reached"]
    return {"windows":len(sims),"overlap_warning":True,
            "target_rate":len(reached)/len(sims),
            "below_minimum_rate":sum(s["status"]=="below_minimum" for s in sims)/len(sims),
            "median_ending":float(np.median([s["ending"] for s in sims])),
            "median_drawdown":float(np.median([s["max_drawdown"] for s in sims])),
            "median_races":float(np.median([s["races"] for s in sims])),
            "median_days_to_target":float(np.median([s["days_to_target"] for s in reached])) if reached else None,
            "continuous":simulate(books,first,last,initial,k)}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    w,trainstats=train()
    val,vs=predict_year(2025,w);test,ts=predict_year(2026,w)
    results={}
    for initial in STARTS:
        grid=[]
        # 2025 only selects the policy; 2026 is frozen.
        for k in POINTS:
            for t in THRESH:
                for m in ("auto",*M):
                    books,mix=ledger(val,t,k,m)
                    a=assess(books,date(2025,1,1),date(2025,12,31),initial,k)
                    grid.append(dict(k=k,threshold=t,market=m,metrics=a,mix=dict(mix)))
        # Rank by target rate, then fewer ruined paths, then median cash.
        def rank(x):
            a=x["metrics"]
            return (a["target_rate"],-a["below_minimum_rate"],a["median_ending"],-a["median_drawdown"])
        selected=max(grid,key=rank)
        books,mix=ledger(test,selected["threshold"],selected["k"],selected["market"])
        hold=assess(books,date(2026,1,1),date(2026,6,30),initial,selected["k"])
        # No-bet is a meaningful safety benchmark; no positive evidence if it wins.
        results[str(initial)]={"selected_2025":selected,"validation_grid":grid,
          "frozen_2026_h1":hold,"test_market_mix":dict(mix),
          "no_bet_baseline_ending":initial,
          "target_demonstrated":bool(hold["target_rate"]>0 and hold["median_ending"]>initial)}
        print("BANKROLL",initial,json.dumps(hold),flush=True)
    result={"status":"COMPLETE","scope":"phase1_two_plaintext_markets_only",
            "not_live_usable":True,"final_odds_only":True,"payouts_estimated_from_final_odds_not_verified_receipts":True,
            "same_day_cash_reserved_before_payout":True,"no_topups":True,"unit_yen":100,
            "target_yen":TARGET,"points_provisional":[2,3,4,5],"window_days_provisional":HORIZON,
            "train_years":[2021,2022,2023,2024],"validation_year":2025,"test_period":"2026 H1",
            "test_period_used_in_earlier_unrelated_research":True,
            "features":"odds-only conditional softmax trained from scratch; no historical rules or weights",
            "line_and_rider_individual_features_not_joined":True,
            "train_counts":trainstats,"validation_counts":vs,"test_counts":ts,
            "coefficients":w.tolist(),"bankrolls":results,"real_wagers":False}
    (OUT/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
