"""Challenge experiment: compare active historical simulation policies.
No real bets; do not interpret selected policies as live recommendations.
"""
from phase1 import *
import itertools

OUT=Path("capital-challenge-results")
# Candidate families deliberately compared, not presumed profitable.
POWERS=(0.0,0.5,1.0,1.5)
FRACTIONS=(0.01,0.05,0.10,0.25,0.50,1.0)
CAPS=(1,2,4)
def predict(year,w):
    stats=Counter();out=[]
    for day,rid,y,fs in rows(year,stats):
        score=np.empty((len(POWERS),2,max(POINTS)))
        payout=np.zeros_like(score,dtype=np.int64)
        for j,(price,lp,X) in enumerate(fs):
            p=probs(lp,X,w[j])
            ev=p*price
            for i,alpha in enumerate(POWERS):
                utility=p*price**alpha
                order=np.argsort(-utility,kind="stable")[:max(POINTS)]
                score[i,j]=np.cumsum(utility[order])/np.arange(1,len(order)+1)
                payout[i,j]=np.cumsum(np.where(order==y[j],np.rint(price[order]*100),0)).astype(int)
        out.append((day,rid,score,payout))
    out.sort(key=lambda x:(x[0],x[1]))
    return out,dict(stats)

def candidates(pred,i,k,market):
    data=[]
    for day,rid,s,p in pred:
        pool=(0,1) if market=="auto" else (M.index(market),)
        j=max(pool,key=lambda j:s[i,j,k-1])
        data.append((day,float(s[i,j,k-1]),rid,k*100,int(p[i,j,k-1]),M[j]))
    return data

def books(data,cut,cap):
    byday=defaultdict(list)
    for day,s,rid,cost,pay,m in data:
        if s>=cut:byday[day].append((s,rid,cost,pay,m))
    for day in byday:byday[day]=sorted(byday[day],key=lambda x:(-x[0],x[1]))[:cap]
    return byday

def simulate_active(book,first,last,initial,k):
    cash=peak=initial;dd=stake=paid=nr=hits=0;day=first;status="not_reached";reach=None
    while day<=last:
        rest=cash;win=0
        for _,_,cost,pay,_ in book.get(day.isoformat(),[]):
            if rest<cost:continue
            rest-=cost;win+=pay;stake+=cost;paid+=pay;nr+=1;hits+=int(pay>0)
        cash=rest+win;peak=max(peak,cash);dd=max(dd,peak-cash)
        if cash>=TARGET:status="reached";reach=(day-first).days+1;break
        if cash<k*100:status="below_minimum";break
        day+=timedelta(days=1)
    return dict(status=status,ending=cash,peak=peak,stake=stake,payout=paid,races=nr,hits=hits,max_drawdown=dd,days_to_target=reach)

def evaluate(book,year,initial,k):
    first=date(year,1,1);last=date(year,6,30) if year==2026 else date(year,12,31)
    starts=[];d=first
    while d+timedelta(days=HORIZON-1)<=last:
        starts.append(d);d+=timedelta(days=7)
    sims=[simulate_active(book,d,d+timedelta(days=HORIZON-1),initial,k) for d in starts]
    mean=lambda x:float(np.mean(x))
    return dict(windows=len(sims),active_rate=mean([a["races"]>0 for a in sims]),
        target_rate=mean([a["status"]=="reached" for a in sims]),
        below_minimum_rate=mean([a["status"]=="below_minimum" for a in sims]),
        ending_above_start_rate=mean([a["ending"]>initial for a in sims]),
        median_ending=float(np.median([a["ending"] for a in sims])),
        median_peak=float(np.median([a["peak"] for a in sims])),
        median_races=float(np.median([a["races"] for a in sims])),
        progress=mean([min(1,math.log(max(a["peak"],initial)/initial)/math.log(TARGET/initial)) for a in sims]),
        mean_ending=mean([a["ending"] for a in sims]),
        max_ending=max(a["ending"] for a in sims),
        total_simulated_stake=sum(a["stake"] for a in sims),
        total_simulated_payout=sum(a["payout"] for a in sims),
        continuous=simulate_active(book,first,last,initial,k),window_results=sims)

def compact(a):return {k:v for k,v in a.items() if k!="window_results"}
def main():
    OUT.mkdir(exist_ok=True)
    w,trainstats=train()
    val,vs=predict(2025,w);test,ts=predict(2026,w)
    grid={str(s):[] for s in STARTS}
    for i,k,m in itertools.product(range(len(POWERS)),POINTS,("auto",*M)):
        dat=candidates(val,i,k,m)
        scores=np.array([x[1] for x in dat])
        for frac in FRACTIONS:
            cut=float(np.quantile(scores,1-frac))
            for cap in CAPS:
                b=books(dat,cut,cap)
                for s in STARTS:
                    a=evaluate(b,2025,s,k)
                    if a["active_rate"]!=1.0:continue
                    grid[str(s)].append(dict(power_index=i,power=POWERS[i],points=k,market=m,validation_fraction=frac,cut=cut,day_cap=cap,validation=compact(a)))
    results={}
    for s in STARTS:
        g=grid[str(s)]
        if not g:raise RuntimeError("no active validation candidates")
        # Target first, intermediate progress second, losses and survival explicitly reported.
        # Also retain a separate median-ending reference, never select on test.
        def rank(x):
            a=x["validation"];return (a["target_rate"],a["progress"],a["median_ending"],-a["below_minimum_rate"])
        def conservative(x):
            a=x["validation"];return (a["median_ending"],a["ending_above_start_rate"],a["target_rate"])
        selections={"challenge":max(g,key=rank),"active_median_reference":max(g,key=conservative)}
        result={}
        for label,x in selections.items():
            data=candidates(test,x["power_index"],x["points"],x["market"])
            b=books(data,x["cut"],x["day_cap"])
            a=evaluate(b,2026,s,x["points"])
            result[label]=dict(selected_2025=x,frozen_2026_h1=a)
            print("CHALLENGE",s,label,json.dumps(compact(a),ensure_ascii=False),flush=True)
        results[str(s)]={"active_candidates":len(g),"policies":result,"no_bet_reference":s}
    summary={"status":"COMPLETE","real_money":False,"final_odds_only":True,"estimated_payouts":True,"same_day_reserved":True,"test_reused_from_phase1":True,"markets":list(M),"train_counts":trainstats,"val_counts":vs,"test_counts":ts,"target":TARGET,"initial":list(STARTS),"days":HORIZON,"overlapping_windows_not_independent":True,"selection_requires_all_validation_windows_active":True,"results":results,"validation_grid":grid}
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
