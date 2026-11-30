"""Learn wide ticket generation, not race selection.
Every evaluated race gets exactly two distinct wide tickets sharing one rider.
The former rank-3 anchor is an approximate reference, not certified live parity.
All input histories end before the race date; official payouts are labels only.
"""
import os,sys,json,math
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
sys.path.insert(0,os.environ['RUNNER_TEMP'])
from train import prepare,published_inputs,load,winning_keys

def build(cache):
    prepare(cache);lines,pay=published_inputs(cache)
    rows=[];races=[];coverage=dict(seen=0,missing_line=0,missing_payout=0,missing_history=0)
    for rid,day,cars,x,g,outcome,counts,hits in load(cache,lines):
        if day<'2025-04-01' or day>'2026-10-31':continue
        coverage['seen']+=1
        if min(g)<0:coverage['missing_line']+=1;continue
        official=pay.get(rid,{}).get('wide',{})
        if set(official)!=winning_keys(cars,outcome)['wide']:
            coverage['missing_payout']+=1;continue
        counts=np.rint(np.expm1(x[:,5])).astype(int)
        if min(counts)<1:coverage['missing_history']+=1;continue
        n=len(cars);raw=x[:,:3].sum(axis=1)
        rate=(raw*counts+20*3/n)/(counts+20)
        rank=sorted(range(n),key=lambda i:(-rate[i],cars[i]))
        rate=rate[rank];raw=raw[rank];x=x[rank];g=g[rank];counts=counts[rank];cars=[cars[i] for i in rank]
        groups=sorted([sum(g==k) for k in set(g)],reverse=True)
        start=len(rows)
        for i,j in combinations(range(n),2):
            key='-'.join(map(str,sorted([cars[i],cars[j]])))
            simple=[n,i+1,j+1,rate[i],rate[j],rate[i]-rate[j],rate[i]*rate[j],
                    rate[0]-rate[i],rate[0]-rate[j],rate.std(),rate[0]-rate[1],
                    rate[1]-rate[2],rate[2]-rate[3]]
            full=[len(groups),max(groups),groups.count(1),g[i]==g[j],
                  counts[i],counts[j],raw[i],raw[j],
                  sum(rate[g==g[i]]),sum(rate[g==g[j]]),
                  sum(rate[g==g[i]])-rate[i],sum(rate[g==g[j]])-rate[j],
                  int(rid[:2]),int(rid[-2:])]
            full.extend(x[i]);full.extend(x[j]);full.extend(x[i]-x[j])
            for k in range(x.shape[1]):
                full.extend([np.mean(x[:,k]),np.std(x[:,k]),np.max(x[:,k])])
            rows.append([*simple,*full,official.get(key,0)/100])
        races.append((rid,day,n,start,len(rows),cars))
    arr=np.asarray(rows,dtype=np.float32)
    return arr,races,coverage

def clf():
    return HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=15,min_samples_leaf=150,l2_regularization=15,random_state=42)
def reg():
    return HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=15,min_samples_leaf=150,l2_regularization=15,random_state=42)
def pair_index(n):return {p:k for k,p in enumerate(combinations(range(n),2))}
def formation_idx(n,axis,b,c):
    ix=pair_index(n)
    return ix[tuple(sorted((axis,b)))],ix[tuple(sorted((axis,c)))]
FORMS={}
for n in range(5,10):
    fs=[(a,b,c) for a in range(n) for b,c in combinations([i for i in range(n) if i!=a],2)]
    FORMS[n]=(fs,np.asarray([formation_idx(n,*f) for f in fs]))
def select(scores,n):
    fs,idx=FORMS[n];k=int(np.argmax(scores[idx].sum(axis=1)))
    return fs[k],idx[k]
def results(arr,races,scores=None,fixed=None):
    rows=[]
    for rid,day,n,a,b,cars in races:
        if fixed is not None:
            f=fixed;idx=formation_idx(n,*f)
        else:
            f,idx=select(scores[a:b],n)
        ret=arr[a:b,-1][list(idx)]
        axis,opp1,opp2=f
        rows.append(dict(race_id=rid,date=day,month=day[:7],axis_rank=axis+1,
                         opponent_ranks=f'{opp1+1},{opp2+1}',axis_car=cars[axis],
                         ticket1='-'.join(map(str,sorted([cars[axis],cars[opp1]]))),
                         ticket2='-'.join(map(str,sorted([cars[axis],cars[opp2]]))),
                         payout=int(round(float(ret.sum())*100)),hits=int((ret>0).sum())))
    return pd.DataFrame(rows)
def stats(d):
    n=len(d);s=200*n;p=int(d.payout.sum())
    return dict(races=n,stake=s,payout=p,profit=p-s,roi=100*p/s if s else None,
        hit_races=int((d.hits>0).sum()),hit_rate=100*float((d.hits>0).mean()) if n else None,
        double_hit_races=int((d.hits==2).sum()),profit_without_max=p-s-int(d.payout.max()) if n else 0,
        axis_rank_counts={str(k):int(v) for k,v in d.axis_rank.value_counts().items()})
def month_stats(d):return {k:stats(v) for k,v in d.groupby('month')}
def fit_scores(arr,train_end,simple):
    x=arr[:,:13] if simple else arr[:,:-1]
    y=arr[:,-1]
    tr=x[:train_end];target=y[:train_end]
    hit=clf().fit(tr,target>0)
    p=hit.predict_proba(x)[:,1]
    pay=reg().fit(tr[target>0],target[target>0])
    conditional=np.maximum(pay.predict(x),0)
    direct=reg().fit(tr,target).predict(x)
    return {'hit':p,'two_stage':p*conditional,'direct_return':direct}
def compare_delta(base,other):
    q=base[['race_id','date','payout']].merge(other[['race_id','payout']],on='race_id',validate='one_to_one')
    assert len(q)==len(base)==len(other)
    q['delta']=q.payout_y-q.payout_x
    days=q.groupby('date').delta.sum().to_numpy()
    rng=np.random.default_rng(123)
    boot=np.array([rng.choice(days,len(days),replace=True).sum() for _ in range(1000)])
    return dict(delta_profit=int(q.delta.sum()),day_bootstrap_95=[float(v) for v in np.quantile(boot,[.025,.975])])
def main():
    cache=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    arr,races,cov=build(cache);assert len(races)>0
    train=[r for r in races if r[1]<'2026-01-01']
    val=[r for r in races if '2026-01-01'<=r[1]<'2026-05-01']
    test=[r for r in races if '2026-05-01'<=r[1]]
    assert min(len(train),len(val),len(test))>=500
    assert train[-1][1]<val[0][1]<=val[-1][1]<test[0][1]
    print('coverage',cov,'train',len(train),'validation',len(val),'test',len(test),'pairs',len(arr),flush=True)
    # Fixed formations: fit the rank pattern on train only. Keep the original as control.
    # All ranks restricted to top five for a common cohort, not for adaptive models.
    forms=FORMS[5][0]
    simple_rank=[]
    for f in forms:
        d=results(arr,train,fixed=f);s=stats(d)
        simple_rank.append((s['profit'],f))
    chosen_rank=max(simple_rank,key=lambda x:x[0])[1]
    variants={'original_rank3':('fixed',(2,0,1)),
              'rank1_reference':('fixed',(0,1,2)),
              'rank2_reference':('fixed',(1,0,2)),
              'learned_fixed_rank':('fixed',chosen_rank)}
    for kind in ['simple','full']:
        for name,scores in fit_scores(arr,train[-1][4],kind=='simple').items():
            variants[kind+'_'+name]=('adaptive',scores)
    vstats={};tstats={};trows={}
    for name,(kind,value) in variants.items():
        kw={'fixed':value} if kind=='fixed' else {'scores':value}
        vd=results(arr,val,**kw);td=results(arr,test,**kw)
        vstats[name]=stats(vd);tstats[name]=stats(td);trows[name]=td
        td.to_csv(out/(name+'.csv'),index=False)
    # One winner locked on validation only; do not choose it using the test.
    chosen=max(vstats,key=lambda k:vstats[k]['profit'])
    base=trows['original_rank3']
    report=dict(status='wide_generation_research_not_exact_live_laboq',coverage=cov,
        train_races=len(train),validation_races=len(val),test_races=len(test),pair_rows=len(arr),
        features={'simple':13,'full':arr.shape[1]-1},
        original_approximation='same-class top3 with 20 field-average pseudo-starts',
        real_wide_odds_features=False,selection='every race 2 shared-axis tickets, no purchase gate',
        learned_fixed_rank=[i+1 for i in chosen_rank],selected_on_validation=chosen,
        validation=vstats,test=tstats,
        test_deltas={k:compare_delta(base,v) for k,v in trows.items()},
        selected_monthly=month_stats(trows[chosen]),baseline_monthly=month_stats(base))
    (out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
