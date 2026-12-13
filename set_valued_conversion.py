"""Offline comparison of set-valued decision rules on frozen v2 probabilities.
No deployment. Literature-inspired adaptations, not author implementations.
"""
import argparse,json,math,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import market_formulas as mf
import fifteen_theories as core
import ticket_specific_formulas as ts
import five_new_theories as five

ROOT=Path("v2-replay-results")
MODELS=("market","kliep","aitchison","decision_focused")
LEVELS=(.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99,1.)
ALPHAS=(.1,.2,.3,.4,.5,.6,.7,.8,.9)
BETAS=(.25,.5,1.,2.,4.,8.)
RAPS=((.005,1),(.02,3),(.05,5))
COSTS=(.05,.1,.25,.5,1.,2.)
CAL="2024 H2 conformal calibration"
VAL="2024 H2 policy comparison"

def load_ref(m):
    def read(family):return json.loads((ROOT/f"v2-{family}-summary"/(m+".json")).read_text())
    return read("ticket"),read("five"),read("base")

def rows(m,start,end):
    for row in core.ordered_rows(start,end):
        if m not in row["final_odds"]:continue
        c=core.race_input(row)
        h,pay,mass=core.actual(row,c,m)
        day=row["features"]["race"]["race_date"]
        yield c,h,pay,mass,day

class Frozen:
    def __init__(self,m):
        self.m=m
        self.t,self.f,self.base=load_ref(m)
        assert all(x["archive_races"]==83588 for x in (self.t,self.f,self.base))
        self.acoef=np.asarray(self.t["fit"]["aitchison"]["coef"],np.float32)
        self.kl=np.asarray(self.t["fit"]["kliep"],float)
        self.dcoef=np.asarray(self.f["fit"]["decision_focused"]["coef"],np.float32)
        assert self.f["calibration_mix"]["decision_focused"]==1.
        eq=None;n=0
        # Recover the original KLIEP density-ratio normalizer, not a new fit.
        for c,h,pay,mass,day in rows(m,"2023-01-01","2023-12-31"):
            B=ts.features(c,m)["basis"].astype(float)
            v=B.T@c["p"][m]
            eq=v if eq is None else eq+v;n+=1
        assert n==self.base["period_counts"][mf.PERIODS[1]],(m,n)
        self.eq=np.maximum(eq/n,ts.EPS)
        print("FROZEN",m,n,flush=True)
    def predict(self,c):
        m=self.m;q=c["p"][m];f=ts.features(c,m)
        x,_,_=five.target_features(c,m)
        raw={"market":q,
             "kliep":ts.cap(q*(f["basis"]/self.eq@self.kl),m),
             "aitchison":ts.cap(ts.soft(ts.log(q)+f["aitchison"]@self.acoef),m),
             "decision_focused":five.normp(five.soft(five.log(q)+x@self.dcoef),m)}
        for name in ("kliep","aitchison"):
            w=self.t["calibration_mix"][name];raw[name]=(1-w)*q+w*raw[name]
        for p in raw.values():core.validate(p,m)
        return raw

def order(p):return np.argsort(-p,kind="stable")
def ranks(p):
    r=np.empty(len(p),int);r[order(p)]=np.arange(len(p));return r
def scores(p):
    idx=order(p);r=np.empty(len(p),int);r[idx]=np.arange(1,len(p)+1)
    a=np.empty(len(p));a[idx]=np.cumsum(p[idx])
    out={"lac":1-p,"aps":a}
    for lam,k in RAPS:out[f"raps/{lam}/{k}"]=a+lam*np.maximum(r-k,0)
    return out
def quantile(v,alpha):
    v=np.sort(np.asarray(v,float));k=math.ceil((len(v)+1)*(1-alpha))
    return float(v[k-1]) if k<=len(v) else float("inf")
def hit_curve(idx,p,m,c):
    if m!="wide":return np.minimum(1,np.cumsum(p[idx]))
    # Coherent podium proxy: tilt trifecta distribution by wide marginal ratios.
    # It need not reproduce all marginal probabilities; use actual hit in calibration/evaluation.
    maps=c["maps"][m]
    base=mf.project(c["joint"],m,c["keys"],c["maps"])
    ratio=p/np.maximum(base,1e-12)
    j=mf.normalize(c["joint"]*ratio[maps].mean(1))
    rr=np.empty(len(idx),int);rr[idx]=np.arange(len(idx))
    first=np.min(rr[maps],axis=1)
    return np.minimum(1,np.cumsum(np.bincount(first,weights=j,minlength=len(idx))))
def prefix(idx,k):
    s=np.zeros(len(idx),bool);s[idx[:k]]=True;return s
def reach(curve,t):
    return min(len(curve),int(np.searchsorted(curve,t-1e-12,side="left"))+1)
def greedy_coverage(p,c,m):
    if m!="wide":return order(p)
    maps=c["maps"][m]
    base=mf.project(c["joint"],m,c["keys"],c["maps"])
    j=mf.normalize(c["joint"]*(p/np.maximum(base,1e-12))[maps].mean(1))
    available=np.ones(len(p),bool);uncovered=np.ones(len(j),bool);out=[]
    for _ in range(len(p)):
        gain=np.bincount(maps[uncovered].ravel(),weights=np.repeat(j[uncovered],3),minlength=len(p))
        gain[~available]=-1
        k=int(np.argmax(gain));out.append(k);available[k]=False;uncovered&=~np.any(maps==k,axis=1)
    return np.asarray(out)
def structure_levels(keys,p,m):
    n=int(keys.max())+1;L=keys.shape[1]
    marginal=np.bincount(keys.ravel(),weights=np.repeat(p,L),minlength=n)
    r=ranks(marginal);out={"shared_box":r[keys].max(1)}
    if m in ("3rentan","2shatan","2wakutan"):
        rr=[ranks(np.bincount(keys[:,i],weights=p,minlength=n)) for i in range(L)]
        out["slot_formation"]=np.max(np.column_stack([rr[i][keys[:,i]] for i in range(L)]),axis=1)
        if L==3:
            r23=ranks(np.bincount(keys[:,1:].ravel(),weights=np.repeat(p,2),minlength=n))
            out["head_shared"]=np.maximum(rr[0][keys[:,0]],r23[keys[:,1:]].max(1))
    else:
        rr=np.sort(r[keys],axis=1)
        for a in range(1,L):out[f"axis{a}"]=np.maximum(rr[:,a-1]*2,rr[:,-1])
    return out
def choose_sets(p,c,m,thresholds):
    N=len(p);mass=3 if m=="wide" else 1
    q=c["p"][m];o=c["odds"][m][:,0];idx=order(p)
    curve=hit_curve(idx,p,m,c);sizes=np.arange(1,N+1)
    out={"control/top1":prefix(idx,1),"control/all":np.ones(N,bool),
         "control/ev1":p*mass*o>=1}
    # 1. Bayes set utility: expected F-beta under one/three true labels.
    cumulative=np.cumsum(p[idx]*mass)
    for b in BETAS:
        f=(1+b*b)*cumulative/(b*b*mass+sizes)
        out[f"set_utility/F{b}"]=prefix(idx,int(np.argmax(f))+1)
    # 2--4. Conformal LAC, APS, RAPS, deterministic conservative scores.
    for name,sc in scores(p).items():
        for alpha in ALPHAS:
            out[f"{name}/alpha{alpha}"]=sc<=thresholds[name,alpha]+1e-12
    # Coverage ladders are not the same as conformal calibration.
    for t in LEVELS:out[f"coverage/{t}"]=prefix(idx,reach(curve,t))
    # 5. Structured prediction adaptation: nested sets with tied rank levels.
    keys=np.asarray(c["keys"][m],int)-1
    for name,lev in structure_levels(keys,p,m).items():
        si=np.argsort(lev,kind="stable");cc=hit_curve(si,p,m,c)
        for t in LEVELS:
            k=reach(cc,t);out[f"structured/{name}/{t}"]=lev<=lev[si[k-1]]
    # 6. Greedy maximum coverage; exact marginal gain under the stated proxy.
    gi=greedy_coverage(p,c,m);gc=hit_curve(gi,p,m,c)
    for t in LEVELS:out[f"submodular/{t}"]=prefix(gi,reach(gc,t))
    # 7. Partial reject: set utility compared to abstention utility; no hard cap.
    for b in (.5,1.,2.,4.):
        f=(1+b*b)*cumulative/(b*b*mass+sizes);k=int(np.argmax(f))+1
        for z in (.05,.15,.3,.5):
            out[f"partial_reject/F{b}/{z}"]=prefix(idx,k if f[k-1]>=z else 0)
    # 8. Conformal decision-theoretic adaptation: minimax over the APS uncertainty set,
    # utility=covered outcome minus normalized set size cost; empty action allowed.
    # Wide treats each candidate winning ticket as a potential target (conservative).
    sc=scores(p)["aps"]
    for alpha in (.1,.3,.5):
        s=sc<=thresholds["aps",alpha]+1e-12
        for cost in COSTS:
            out[f"conformal_minimax/{alpha}/{cost}"]=s.copy() if s.any() and 1-cost*s.sum()/N>0 else np.zeros(N,bool)
    return out

def metrics(a,total,hist=None):
    race,tickets,mhits,hits,pay,hr,modelh,mret,trig,miss,sizefrac=a
    roi=pay/tickets if tickets else None
    return {"eligible":int(total),"races":int(race),"participation":float(race/total),
            "tickets":int(tickets),"avg_points":float(tickets/race) if race else None,
            "hit_races":int(hr),"hit_rate":float(hr/race) if race else None,
            "hit_rate_all":float(hr/total),"stake_yen":int(tickets*100),
            "return_yen":int(round(pay*100)),"roi":float(roi) if roi is not None else None,
            "market_lift":float(hits/mhits) if mhits else None,
            "trigami":int(trig),"normalized_size":float(sizefrac/total),
            "point_histogram":dict(hist or {})}
def pareto(items):
    # Validation only: maximize ROI, all-race hit rate and participation,
    # minimize points. Keep all nondominated candidates (ties retained).
    names=[k for k,v in items.items() if v["roi"] is not None]
    if not names:return []
    x=np.array([[items[k]["roi"],items[k]["hit_rate_all"],items[k]["participation"],-items[k]["avg_points"]] for k in names])
    return [k for i,k in enumerate(names) if not np.any(np.all(x>=x[i]-1e-12,axis=1)&np.any(x>x[i]+1e-12,axis=1))]
def risk_front(items,n):
    # 9. Nonmonotonic bounded-loss adaptation, simultaneous Hoeffding screen
    # under iid assumption, NOT a time-series conformal guarantee.
    # loss = weighted miss (incl abstain) + normalized set size, both in [0,1].
    names=[k for k,v in items.items() if v["roi"] is not None]
    bound=math.sqrt(math.log(max(1,len(names)*5)/.05)/(2*n))
    out={}
    for w in (.2,.35,.5,.65,.8):
        risks={k:w*(1-items[k]["hit_rate_all"])+(1-w)*items[k]["normalized_size"] for k in names}
        if risks:
            k=min(risks,key=risks.get)
            out[str(w)]={"policy":k,"validation_loss":risks[k],"iid_upper_bound":min(1,risks[k]+bound)}
    return out
def epsilon_front(items):
    # 10. Epsilon-constraint grid, not the original AUGMECON solver.
    out=[]
    for h in (.01,.05,.1,.2,.3,.5,.7,.9):
        for part in (.1,.25,.5,.75,1.):
            v=[(k,d) for k,d in items.items() if d["roi"] is not None and d["hit_rate_all"]>=h and d["participation"]>=part-1e-9]
            if v:
                k,d=max(v,key=lambda kv:(kv[1]["roi"],-kv[1]["avg_points"]))
                out.append({"hit_min":h,"participation_min":part,"policy":k})
    return out
def smoke():
    p=np.array([.5,.3,.2]);s=scores(p)
    assert np.allclose(s["aps"],[.5,.8,1.])
    assert reach(np.cumsum(p),.75)==2
    assert quantile([.1,.2,.3,.4],.4)==.3
    assert prefix(order(p),2).tolist()==[True,True,False]
    print("SMOKE_OK",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--market",choices=mf.MARKETS);ap.add_argument("--smoke",action="store_true");args=ap.parse_args()
    smoke()
    if args.smoke:return
    m=args.market;f=Frozen(m);cal=defaultdict(list);counts=Counter()
    # Separate chronological calibration and policy-comparison partitions.
    for c,h,pay,mass,day in rows(m,"2024-07-01","2024-09-30"):
        counts[CAL]+=1
        for model,p in f.predict(c).items():
            for name,s in scores(p).items():cal[model,name].append(float(s[h>0].min()))
    thresholds={model:{(name,a):quantile(v,a) for (mod,name),v in cal.items() if mod==model for a in ALPHAS} for model in MODELS}
    stats=defaultdict(lambda:np.zeros(11));hist=defaultdict(Counter);daily=defaultdict(lambda:defaultdict(lambda:np.zeros(2)))
    logloss=defaultdict(float);expected_names={}
    def evaluate(start,end,validation=False):
        for c,h,pay,mass,day in rows(m,start,end):
            period=VAL if validation else mf.PERIODS[mf.period(day)];counts[period]+=1
            q=c["p"][m]*mass;o=c["odds"][m][:,0]
            for model,p in f.predict(c).items():
                logloss[model,period]-=float(h@np.log(np.maximum(p*mass,1e-12))/mass)
                sels=choose_sets(p,c,m,thresholds[model]);names=list(sels)
                if model in expected_names:assert names==expected_names[model]
                else:expected_names[model]=names
                A=np.stack(list(sels.values())).astype(float);n=A.sum(1);hits=A@h;ret=A@pay
                data=np.column_stack([n>0,n,A@q,hits,ret,hits>0,A@(p*mass),A@(q*o),(hits>0)&(ret<n-1e-9),hits==0,n/len(p)])
                for i,name in enumerate(names):
                    key=(model,name,period);stats[key]+=data[i];hist[key][int(n[i])]+=1
                    daily[key][day]+=np.array([n[i],ret[i]])
            if counts[period]%2000==0:print("READ",m,period,counts[period],flush=True)
    evaluate("2024-10-01","2024-12-31",True)
    evaluate("2025-01-01","2026-10-31")
    assert counts[CAL]+counts[VAL]==f.base["period_counts"][mf.PERIODS[2]]-sum(1 for _ in rows(m,"2024-01-01","2024-06-30"))
    for period,n in counts.items():
        if period not in (CAL,VAL):assert n==f.base["period_counts"][period],(m,period,n)
    out={"market":m,"archive_races":83588,"counts":dict(counts),"models":{},"notes":[
        "All policies retained, no minimum ROI or hit rate, no universal point cap",
        "100 yen per ticket, actual payouts; final odds retrospective only",
        "Primary historical periods previously viewed; no new independent holdout",
        "LAC APS RAPS deterministic inclusive scores; wide any-hit adaptation uses minimum true-ticket score; no exchangeability guarantee",
        "Structured sets nested rank families, not exhaustive; submodular wide coverage uses approximate joint",
        "Conformal minimax, nonmonotonic risk and epsilon constraint are explicit adaptations, not exact author code",
        "No policy chosen on evaluation period; validation Pareto and risk choices frozen before interpretation"]}
    for model in MODELS:
        item={"calibration_thresholds":{f"{k}/{a}":v if np.isfinite(v) else None for (k,a),v in thresholds[model].items()},"probability_audit":{},"periods":{}}
        for period,n in counts.items():
            if period==CAL:continue
            item["periods"][period]={}
            ll=logloss[model,period]/n;item["probability_audit"][period]={"logloss":ll}
            if period!=VAL and model!="market":
                ref=f.f if model=="decision_focused" else f.t
                old=ref["methods"][model]["probability"][period]["log_loss"]
                assert abs(ll-old)<2e-5,(m,model,period,ll,old)
                item["probability_audit"][period]["frozen_reference_logloss"]=old
            for name in expected_names[model]:
                key=(model,name,period);v=metrics(stats[key],n,hist[key])
                d=np.array([daily[key][day] for day in sorted(daily[key])])
                net=np.r_[0,np.cumsum((d[:,1]-d[:,0])*100)] if len(d) else np.zeros(1)
                v["daily_max_drawdown_yen"]=int(round(np.max(np.maximum.accumulate(net)-net)))
                item["periods"][period][name]=v
        v=item["periods"][VAL]
        item["validation_pareto"]=pareto(v)
        item["validation_risk"]=risk_front(v,counts[VAL])
        item["validation_epsilon_constraints"]=epsilon_front(v)
        out["models"][model]=item
        print("MODEL",m,model,"policies",len(v),"pareto",len(item["validation_pareto"]),flush=True)
    Path("set-conversion-output").mkdir(exist_ok=True)
    Path("set-conversion-output",m+".json").write_text(json.dumps(out,ensure_ascii=False,allow_nan=False))
    print("DONE",m,dict(counts),flush=True)
if __name__=="__main__":main()
