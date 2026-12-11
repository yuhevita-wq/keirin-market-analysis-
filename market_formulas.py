"""Seven-market retrospective probability research, independent of existing models.
No purchases, no point cap, no test-driven parameter selection.
All complete archive races read; 2023-24 fit, 2025 validation, 2026 chronological evaluations.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import argparse, itertools, json, math, sys, time
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from keirin_data import iter_races,manifest
MARKETS=("2shatan","2shafuku","wide","3renpuku","3rentan","2wakutan","2wakufuku")
NAMES=("power","conditional_logit","ulsif","rulsif","cross_pool","cross_logit")
THRESHOLDS=(0.,1.,1.05,1.1,1.2,1.35,1.5,2.)
PERIODS=("2021-22 diagnostic","2023 fit","2024 fit","2025 H1 validation","2025 H2 validation","2026 H1 evaluation","2026 Jul-Sep evaluation","2026 Oct sparse evaluation")
# 6 formulas x 7 markets x 7 nonzero thresholds x 2 endpoints x 2 test windows.
Z=float(norm.isf(.05/(2*len(NAMES)*len(MARKETS)*(len(THRESHOLDS)-1)*2*2)))
REG=.005
EPS=1e-12
def period(d):
    return int(np.searchsorted(["2023-01-01","2024-01-01","2025-01-01","2025-07-01","2026-01-01","2026-07-01","2026-10-01"],d,side="right"))
def frame(c):return c if c<=3 else (c-4)//2+4
@lru_cache(None)
def geometry(n):
    cars=tuple(range(1,n+1))
    keys={"3rentan":tuple(itertools.permutations(cars,3)),"3renpuku":tuple(itertools.combinations(cars,3)),
          "2shatan":tuple(itertools.permutations(cars,2)),"2shafuku":tuple(itertools.combinations(cars,2)),
          "wide":tuple(itertools.combinations(cars,2))}
    if n==9:
        keys["2wakutan"]=tuple((a,b) for a in range(1,7) for b in range(1,7) if a!=b or a>=4)
        keys["2wakufuku"]=tuple((a,b) for a in range(1,7) for b in range(a,7) if a!=b or a>=4)
    idx={m:{k:i for i,k in enumerate(ks)} for m,ks in keys.items()}
    maps=defaultdict(list)
    for a,b,c in keys["3rentan"]:
        pair=(a,b);trip=tuple(sorted((a,b,c)))
        vals={"3rentan":[(a,b,c)],"3renpuku":[trip],"2shatan":[pair],"2shafuku":[tuple(sorted(pair))],
              "wide":list(itertools.combinations(trip,2))}
        if n==9:
            fs=(frame(a),frame(b));vals.update({"2wakutan":[fs],"2wakufuku":[tuple(sorted(fs))]})
        for m,v in vals.items():maps[m].append([idx[m][x] for x in v])
    return keys,{m:np.asarray(v,dtype=np.int64) for m,v in maps.items()}
def normalize(a):
    a=np.maximum(a,EPS)
    return a/a.sum(axis=-1,keepdims=True)
def cap(a,m):
    # Distribution of a random winning ticket: wide has 3 winners, so <=1/3.
    p=normalize(a)
    if m!="wide":return p
    lim=1/3
    for _ in range(p.shape[-1]):
        fixed=p>=lim
        if not np.any(p>lim+1e-10):break
        free=np.where(fixed,0,p)
        left=np.maximum(0,1-fixed.sum(axis=-1,keepdims=True)*lim)
        p=np.where(fixed,lim,free*left/np.maximum(free.sum(axis=-1,keepdims=True),EPS))
    if np.any(p>lim+1e-6) or not np.allclose(p.sum(-1),1,atol=1e-6):raise ValueError("wide marginal constraint")
    return p
def project(joint,m,keys,maps):
    v=maps[m];k=v.shape[1]
    return np.bincount(v.ravel(),weights=np.repeat(joint/k,k),minlength=len(keys[m]))
def base_probs(row,keys):
    books=row["final_odds"]
    if set(books)!=set(keys):raise ValueError("market mismatch")
    probs={};odds={}
    for m,ks in keys.items():
        names=["-".join(map(str,k)) for k in ks]
        if set(names)!=set(books[m]):raise ValueError("combination mismatch")
        o=np.asarray([books[m][k] for k in names],float)
        if o.shape!=(len(ks),2) or not np.isfinite(o).all() or np.any(o[:,0]<1) or np.any(o[:,1]<o[:,0]):raise ValueError("invalid odds")
        odds[m]=o
        probs[m]=cap(1/np.sqrt(o[:,0]*o[:,1]),m)
    return probs,odds
def cross_features(p,target,keys,maps):
    # For each alternate market, map its book to a common ordered-podium law.
    # Start with trifecta. Reweight by market/projected ratio; wide is overlapping,
    # so geometric mean over the three pair ratios (an approximation, not IPF).
    joint=p["3rentan"];cross=[];available=[]
    for m in MARKETS:
        if m==target or m not in p:
            cross.append(np.zeros(len(p[target])));available.append(0);continue
        if m=="3rentan":adjusted=joint
        else:
            implied=project(joint,m,keys,maps)
            logratio=np.log(np.maximum(p[m],EPS)/np.maximum(implied,EPS))
            adjusted=normalize(joint*np.exp(np.clip(logratio[maps[m]].mean(1),-10,10)))
        q=cap(project(adjusted,target,keys,maps),target)
        cross.append(np.clip(np.log(np.maximum(q,EPS)/np.maximum(p[target],EPS)),-6,6))
        available.append(1)
    return np.stack(cross,axis=1),np.array(available)
def z(v):
    v=np.asarray(v,float);return np.clip((v-v.mean())/max(v.std(),1e-6),-4,4)
def structural(row,ix,ordered):
    es=row["features"]["entries"];n=len(es)
    # Existing card columns only; no finish, payout, or post-race information.
    if [e["car_no"] for e in es]!=list(range(1,n+1)):raise ValueError("entrant order")
    def f(k):return np.asarray([float(e[k]) for e in es])
    total=np.maximum(f("first_count")+f("second_count")+f("third_count")+f("outside_count"),1)
    score=z(f("score"));b=z(f("b_count")/total);s=z(f("s_count")/total)
    speed=z((f("nige_count")+f("makuri_count"))/total);chase=z((f("sashi_count")+f("mark_count"))/total)
    win=z(f("win_rate"));top=z(f("top3_rate"));age=z(f("age"));term=z(f("term"));gear=z(f("gear"))
    lid=f("line_id");pos=f("line_position");sz=f("line_size")
    leaders=pos==1;line_strength=np.asarray([score[lid==v].mean() for v in lid])
    leader_pressure=np.asarray([np.max(b[(lid!=v)&leaders],initial=-4) for v in lid])
    conflict=np.maximum(0,np.minimum(b,leader_pressure))*leaders
    take=lambda v:v[ix]
    first=lambda v:take(v)[:,0] if ordered else take(v).max(1)
    pair=list(itertools.combinations(range(ix.shape[1]),2))
    same=np.mean([lid[ix[:,a]]==lid[ix[:,c]] for a,c in pair],axis=0)
    comp=np.mean([np.abs(b[ix[:,a]]-b[ix[:,c]]) for a,c in pair],axis=0)
    features=[take(score).mean(1),first(score),take(score).min(1),take(b).mean(1),first(b),take(s).mean(1),
              take(speed).mean(1),take(chase).mean(1),take(win).mean(1),take(top).mean(1),
              take(age).mean(1),take(term).mean(1),take(gear).mean(1),take(leaders).mean(1),
              first(leaders.astype(float)),take(pos).mean(1)/3,take(sz).mean(1)/3,
              take(line_strength).mean(1),take(conflict).mean(1),same,comp]
    return np.stack(features,axis=1)
def race_array(row,target):
    es=row["features"]["entries"];n=len(es);keys,maps=geometry(n)
    if target not in keys:return None
    p,odds=base_probs(row,keys);q=p[target];o=odds[target]
    if target.startswith("2waku"):
        # Frame features are averages over eligible ordered/unordered car pairs,
        # not a fictional single rider assigned to a frame.
        carmarket="2shatan" if target=="2wakutan" else "2shafuku"
        ck=keys[carmarket]
        x0=structural(row,np.asarray(ck)-1,carmarket=="2shatan")
        group={k:i for i,k in enumerate(keys[target])}
        i=np.array([group[(frame(a),frame(b)) if target=="2wakutan" else tuple(sorted((frame(a),frame(b))) )] for a,b in ck])
        denom=np.bincount(i,minlength=len(q))
        x=np.stack([np.bincount(i,weights=x0[:,j],minlength=len(q))/denom for j in range(x0.shape[1])],1)
    else:
        x=structural(row,np.asarray(keys[target])-1,target in ("2shatan","3rentan"))
    meta=row["features"]["race"];rt=meta["race_type"];g=meta["meeting_grade"]
    logq=np.clip(np.log(q*len(q))/3,-5,5)
    a3=float("チャレンジ" in rt);sc=float(all(str(e["class"]).startswith("S") for e in es))
    # Context-specific favorite/longshot effects; race-constant terms alone cancel.
    context=np.stack([logq,logq**2/3,logq*a3,logq*sc,logq*(n-7)/2,logq*float(g.startswith("G")),
                      logq*float("決勝" in rt),logq*float("予選" in rt),logq*x[:,19],x[:,0]*x[:,19]],1)
    cross,avail=cross_features(p,target,keys,maps)
    full=np.concatenate([context,x,cross],1).astype(np.float32)
    names=["-".join(map(str,k)) for k in keys[target]]
    pay=row["labels"]["payout_yen"][target]
    y=np.array([float(pay.get(k,0))/100 for k in names],np.float32)
    hits=(y>0).astype(np.float32);mass=3 if target=="wide" else 1
    if hits.sum()!=mass:raise ValueError("winning outcomes mismatch")
    return q.astype(np.float32),o[:,0].astype(np.float32),o[:,1].astype(np.float32),full,hits,y,avail.astype(np.float32)
def load(target):
    groups=defaultdict(list);counts=Counter();total=0;start=time.monotonic()
    for row in iter_races():
        total+=1
        day=row["features"]["race"]["race_date"];a=race_array(row,target)
        if a is not None:
            n=len(row["features"]["entries"]);groups[(n,period(day))].append((day,*a));counts[period(day)]+=1
        if total%10000==0:print("READ",target,total,"eligible",sum(counts.values()),"elapsed",round(time.monotonic()-start,1),flush=True)
    m=manifest()
    if total!=m["complete_races"] or sum(counts.values())!=m["market_counts"][target]:raise ValueError("incomplete dataset read")
    result={}
    for key,rows in sorted(groups.items()):
        result[key]={"day":np.asarray([r[0] for r in rows]),**{k:np.stack([r[i+1] for r in rows]) for i,k in enumerate(("q","lo","hi","x","h","pay","avail"))}}
        groups[key].clear()
    return result,dict(counts)
def batches(data,periods,bs=256):
    for (n,p),g in sorted(data.items()):
        if p not in periods:continue
        for i in range(0,len(g["q"]),bs):yield p,{k:v[i:i+bs] for k,v in g.items()}
def softmax(v):
    v=v-v.max(1,keepdims=True);v=np.exp(v);return v/v.sum(1,keepdims=True)
def get_x(g,d):return g["x"][...,:d]
def fit_logit(data,dimension,mass):
    n=sum(len(g["q"]) for (s,p),g in data.items() if p in (1,2))
    if not n:raise ValueError("empty training")
    def obj(beta):
        loss=0.;grad=np.zeros(dimension)
        b=beta.astype(np.float32)
        for _,g in batches(data,(1,2)):
            x=get_x(g,dimension);y=g["h"]/mass
            s=np.log(np.maximum(g["q"],EPS))+np.einsum("bkd,d->bk",x,b,optimize=True)
            pred=softmax(s)
            loss-=np.sum(y*np.log(np.maximum(pred,EPS)),dtype=np.float64)
            grad+=np.einsum("bk,bkd->d",pred-y,x,optimize=True,dtype=np.float64)
        return loss/n+REG*(beta@beta)/2,grad/n+REG*beta
    res=minimize(obj,np.zeros(dimension),jac=True,method="L-BFGS-B",options={"maxiter":50,"ftol":1e-8,"gtol":1e-5})
    if not np.isfinite(res.x).all() or not np.isfinite(res.fun):raise ValueError("nonfinite fit")
    return res.x.astype(np.float32),{"coef":res.x.tolist(),"iterations":int(res.nit),"converged":bool(res.success),"message":str(res.message),"objective":float(res.fun),"train_races":n}
def phi(g):
    # Finite overlapping nonlinear basis, not a table of selected outcomes.
    x=np.tanh(g["x"][...,:31]).astype(np.float32)
    return np.concatenate([np.ones(x.shape[:-1]+(1,),np.float32),x,x[...,:10]**2,
       (x[...,10]*x[...,29])[...,None],(x[...,13]*x[...,28])[...,None],
       (x[...,0]*x[...,29])[...,None],(x[...,0]*x[...,28])[...,None]],-1)
def fit_ratios(data,mass):
    Aq=Ay=h=None;n=0
    for _,g in batches(data,(1,2)):
        x=phi(g).reshape(-1,phi(g).shape[-1]).astype(np.float64)
        q=g["q"].ravel().astype(np.float64);y=(g["h"]/mass).ravel().astype(np.float64)
        ax=x.T@(x*q[:,None]);ay=x.T@(x*y[:,None]);hy=x.T@y
        Aq=ax if Aq is None else Aq+ax;Ay=ay if Ay is None else Ay+ay;h=hy if h is None else h+hy
        n+=len(g["q"])
    if not n:raise ValueError("empty ratio training")
    Aq/=n;Ay/=n;h/=n
    models={};diag={}
    prior=np.zeros(len(h));prior[0]=1
    for name,alpha in (("ulsif",0.),("rulsif",.2)):
        # Minimize 1/2 E_mixture[(phi theta)^2] - E_observed[phi theta] + ridge toward ratio 1.
        a=(1-alpha)*Aq+alpha*Ay
        beta=np.linalg.solve(a+REG*np.eye(len(h)),h+REG*prior)
        models[name]=(beta.astype(np.float32),alpha)
        diag[name]={"alpha":alpha,"basis_dimension":len(h),"coef":beta.tolist(),"regularization":REG,"train_races":n}
    return models,diag
def prediction(name,g,model,target):
    q=g["q"]
    if name=="market":return q
    if name=="cross_pool":
        cross=g["x"][...,31:];denom=1+g["avail"].sum(1,keepdims=True)
        return cap(softmax(np.log(np.maximum(q,EPS))+cross.sum(2)/denom),target)
    if name in ("power","conditional_logit","cross_logit"):
        b=model[name]
        return cap(softmax(np.log(np.maximum(q,EPS))+np.einsum("bkd,d->bk",get_x(g,len(b)),b,optimize=True)),target)
    beta,alpha=model[name]
    h=np.einsum("bkd,d->bk",phi(g),beta,optimize=True)
    if alpha:
        h=np.clip(h,1e-5,(1-1e-4)/alpha);r=(1-alpha)*h/(1-alpha*h)
    else:r=np.maximum(h,1e-5)
    # Nonnegative finite ratio; normalize within race. Report the clipping as adaptation.
    return cap(q*np.clip(r,1e-5,100),target)
def summarize(a,total):
    # columns: races, tickets, market winning tickets, actual winning tickets,
    # actual return units, hit races, model winning tickets, market return proxy
    n,t,e,h,y,hr,model_e,market_ret=a.sum(0)
    if t==0:return {"races":0,"eligible_races":total,"participation":0.,"tickets":0,"hits":0,"roi":None,"lift":None}
    roi=y/t;lift=h/e if e else None
    def ci(num,den,value):
        if value is None or len(a)<2 or den.sum()<=0:return None
        se=np.sqrt(len(a)/(len(a)-1)*np.sum((num-value*den)**2))/den.sum()
        return [float(value-Z*se),float(value+Z*se)]
    return {"races":int(n),"eligible_races":total,"participation":float(n/total),"tickets":int(t),"tickets_per_race":float(t/n),
            "hits":int(h),"hit_races":int(hr),"race_hit_rate":float(hr/n),"market_expected_winning_tickets":float(e),
            "model_expected_winning_tickets":float(model_e),"actual_ticket_hit_rate":float(h/t),"market_ticket_hit_rate":float(e/t),
            "lift":float(lift) if lift is not None else None,"roi":float(roi),"stake_yen":int(t*100),"return_yen":int(round(y*100)),
            "market_expected_roi_lower_quote_proxy":float(market_ret/t),"roi_simultaneous_approx_ci":ci(a[:,4],a[:,1],roi),
            "lift_simultaneous_approx_ci":ci(a[:,3],a[:,2],lift),"active_days":int(np.count_nonzero(a[:,1]))}
def evaluate(data,name,model,target,counts):
    mass=3 if target=="wide" else 1
    daily=defaultdict(lambda:defaultdict(lambda:np.zeros((len(THRESHOLDS),8))))
    score=defaultdict(lambda:np.zeros(6));monthly=defaultdict(lambda:np.zeros((len(THRESHOLDS),8)));monthtotal=Counter()
    for p,g in batches(data,range(len(PERIODS))):
        q=g["q"]*mass;pred=prediction(name,g,model,target)*mass;h=g["h"]
        if not np.isfinite(pred).all() or np.any(pred>1+1e-5) or not np.allclose(pred.sum(1),mass,atol=1e-5):raise ValueError("invalid prediction")
        score[p]+=np.array([len(q),-np.sum(h*np.log(np.maximum(pred,EPS)))/mass,-np.sum(h*np.log(np.maximum(q,EPS)))/mass,
                            np.sum((h-pred)**2),np.sum((h-q)**2),np.sum(g["q"]*g["pay"])])
        ev=pred*g["lo"] # wide lower quote only; actual payout determines simulated return.
        for i,day in enumerate(g["day"]):monthtotal[str(day)[:7]]+=1
        for j,t in enumerate(THRESHOLDS):
            selected=ev>=t
            n=selected.sum(1);hit=(h*selected).sum(1)
            a=np.stack([n>0,n,(q*selected).sum(1),hit,(g["pay"]*selected).sum(1),hit>0,(pred*selected).sum(1),(q*g["lo"]*selected).sum(1)],1)
            for day,v in zip(g["day"],a):
                daily[p][str(day)][j]+=v;monthly[str(day)[:7]][j]+=v
    result={}
    for p in sorted(counts):
        a=np.stack(list(daily[p].values()));s=score[p]
        result[PERIODS[p]]={"probability":{"races":int(s[0]),"log_loss":float(s[1]/s[0]),"market_log_loss":float(s[2]/s[0]),
           "brier_sum_per_race":float(s[3]/s[0]),"market_brier_sum_per_race":float(s[4]/s[0]),
           "market_probability_weighted_actual_payout_ratio":float(s[5]/s[0])},
           "curves":{str(t):summarize(a[:,j,:],counts[p]) for j,t in enumerate(THRESHOLDS)}}
    monthly_out={mo:{str(t):summarize(a[j:j+1],monthtotal[mo]) for j,t in enumerate(THRESHOLDS)} for mo,a in sorted(monthly.items())}
    return result,monthly_out
def qualify(result):
    # No tune on evaluation. Report all fixed thresholds; require two
    # validation halves and two evaluation segments, plus simultaneous bounds.
    valid=[];passed=[]
    for t in THRESHOLDS[1:]:
        a=[result[p]["curves"][str(t)] for p in PERIODS[3:7] if p in result]
        if len(a)!=4:continue
        if all(x["roi"] is not None and x["roi"]>1 and x["lift"] is not None and x["lift"]>1 for x in a[:2]):
            valid.append(t)
            if all(x["roi"] is not None and x["roi"]>1 and x["lift"] is not None and x["lift"]>1 and x.get("roi_simultaneous_approx_ci") and x["roi_simultaneous_approx_ci"][0]>1 and x.get("lift_simultaneous_approx_ci") and x["lift_simultaneous_approx_ci"][0]>1 for x in a[2:]):passed.append(t)
    return valid,passed
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--market",choices=MARKETS,required=True);target=ap.parse_args().market
    data,counts=load(target);mass=3 if target=="wide" else 1
    print("LOADED",target,json.dumps({PERIODS[k]:v for k,v in counts.items()}),flush=True)
    model={};diagnostics={}
    for name,d in (("power",1),("conditional_logit",31),("cross_logit",38)):
        model[name],diagnostics[name]=fit_logit(data,d,mass)
        print("FIT",target,name,json.dumps({k:v for k,v in diagnostics[name].items() if k!="coef"}),flush=True)
    rr,dd=fit_ratios(data,mass);model.update(rr);diagnostics.update(dd)
    diagnostics["cross_pool"]={"fit":False,"weights":"equal geometric pool of own and available projected alternate books"}
    out={"market":target,"archive_races":manifest()["complete_races"],"eligible_races":sum(counts.values()),"period_counts":{PERIODS[k]:v for k,v in counts.items()},
         "thresholds":THRESHOLDS,"simultaneous_normal_z":Z,"fit":diagnostics,"results":{},
         "limitations":["final odds; no live execution","historical evaluation already overlaps previous research","2021-22 severe coverage bias: diagnostic only, no fitting","2026 October sparse: reported, not promotion gate","wide midpoint inverse odds normalized to sum 3 and capped; proxy, not true market probabilities; lower quote for selection and actual payout for return","wide overlapping events are normalized random-winning-ticket composite log loss","cross-market projection via trifecta and one-step reweighting; not exact joint calibration","ratio finite basis and clipped estimates are adaptations","fixed thresholds for analysis only; no point cap, no wager deployment","day-cluster normal intervals with conservative multiplicity adjustment; not exact confidence under temporal dependence","all results use existing complete-data definition and remaining coverage bias"]}
    for name in ("market",)+NAMES:
        r,monthly=evaluate(data,name,model,target,counts)
        valid,passed=qualify(r)
        if name in ("power","conditional_logit","cross_logit") and not diagnostics[name]["converged"]:passed=[]
        out["results"][name]={"periods":r,"monthly":monthly,"validation_thresholds":valid,"evaluation_pass_thresholds":passed}
        print("RESULT",target,name,json.dumps({"validation_thresholds":valid,"evaluation_pass_thresholds":passed,"periods":{p:{"probability":a["probability"],"curves":a["curves"]} for p,a in r.items() if p in PERIODS[3:]}},ensure_ascii=False),flush=True)
    Path("formula-output").mkdir(exist_ok=True)
    Path("formula-output",target+".json").write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
    print("DONE",target,flush=True)
if __name__=="__main__":main()
