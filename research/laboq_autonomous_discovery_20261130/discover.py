"""Direct empirical policy learning: choose abstain or a frozen wide formation.
The split objective is observed monetary reward, not a guessed winning score.
All usable pre-race fields considered; action-dependent fields pivoted by generator.
Train/validation/test chronological; this is a reused historical test, not fresh proof.
"""
import os,sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
sys.path.insert(0,os.environ['RUNNER_TEMP'])
from train_gate import records,NAMES

ACTIONS=['skip']+NAMES
def matrix(d):
    cols=[k for k in d if k.startswith(('b_','c_','m_','d_','s_','g_'))]
    shared=[c for c in cols if c.startswith(('b_','c_','m_','d_'))]
    specific=[c for c in cols if c not in shared]
    base=d[d.model==NAMES[0]].set_index('race_id').sort_index()
    x=base[shared].copy()
    for name in NAMES:
        z=d[d.model==name].set_index('race_id').reindex(x.index)
        assert z.date.eq(base.date).all()
        x=pd.concat([x,z[specific].add_prefix(name+'__')],axis=1)
    # Missingness explicit; categorical features encoded using train categories later.
    out=pd.DataFrame(index=x.index)
    out['date']=base.date
    out['month']=base.month
    for name in NAMES:
        z=d[d.model==name].set_index('race_id').reindex(x.index)
        for k in ['payout','hits','ticket1','ticket2']:
            out[name+'_'+k]=z[k]
    order=np.lexsort((out.index.to_numpy(),out.date.to_numpy()))
    x=x.iloc[order];out=out.iloc[order]
    y=np.column_stack([np.zeros(len(out))]+[out[n+'_payout'].to_numpy()/200-1 for n in NAMES])
    return x,out,y

def encode(x,train):
    # No target encoding and no outcome data. Categories from fitting window only.
    data={}
    for k in x:
        if k.startswith('c_'):
            known=x.iloc[train][k].value_counts().index
            for value in known:
                data[k+'='+str(value)]=x[k].eq(value).to_numpy(dtype=np.float32)
        else:
            v=pd.to_numeric(x[k],errors='coerce').to_numpy(dtype=np.float32)
            if np.isfinite(v[train]).any():
                data[k]=np.where(np.isfinite(v),v,-999)
    z=pd.DataFrame(data,index=x.index)
    keep=z.iloc[train].nunique()>1
    return z.loc[:,keep]

class PolicyTree:
    """Greedy multi-action policy tree, splitting on empirical policy value.
    All actions including skip have observed counterfactual payoff (replay).
    Split search scans observed training quantiles of every feature.
    Leaf action maximizes pooled realized reward with shrinkage toward zero
    and penalty estimated from independent calendar blocks.
    """
    def __init__(self,depth,minleaf,penalty,shrink,allowed):
        self.depth=depth;self.minleaf=minleaf;self.penalty=penalty
        self.shrink=shrink;self.allowed=allowed
    def values(self,sums,counts,squares):
        counts=np.asarray(counts)
        c=np.maximum(counts,1)[...,None]
        mu=sums/c
        var=np.maximum(squares/c-mu**2,0)
        # Penalize uncertainty in observed returns, not specific odds or ranks.
        return sums*c/(c+self.shrink)-self.penalty*np.sqrt(var*c)
    def fit(self,x,y):
        self.x=x.to_numpy(dtype=np.float32);self.names=list(x.columns);self.y=y[:,self.allowed]
        self.y2=self.y**2
        self.root=self.grow(np.arange(len(x)),0)
        del self.x,self.y,self.y2
        return self
    def grow(self,idx,depth):
        yy=self.y[idx];ss=yy.sum(axis=0);sq=self.y2[idx].sum(axis=0);n=len(idx)
        val=self.values(ss,n,sq)
        a=int(np.argmax(val))
        node={'n':int(n),'action':int(self.allowed[a]),'train_reward':float(ss[a]),'depth':depth}
        if depth>=self.depth or n<2*self.minleaf:return node
        best=None;bestgain=0.
        for k in range(self.x.shape[1]):
            v=self.x[idx,k]
            if v.min()==v.max():continue
            order=np.argsort(v,kind='stable');sv=v[order]
            # All distinct split boundaries for discrete fields; otherwise
            # up to 32 empirical quantile boundaries, not hand-authored conditions.
            valid=np.flatnonzero(sv[1:]>sv[:-1])+1
            valid=valid[(valid>=self.minleaf)&(valid<=n-self.minleaf)]
            if not len(valid):continue
            if len(valid)>32:valid=valid[np.unique(np.linspace(0,len(valid)-1,32).astype(int))]
            cum=np.cumsum(yy[order],axis=0)[valid-1];csq=np.cumsum(self.y2[idx[order]],axis=0)[valid-1]
            left=self.values(cum,valid,csq)
            right=self.values(ss-cum,n-valid,sq-csq)
            gain=left.max(axis=1)+right.max(axis=1)-val[a]
            j=int(np.argmax(gain))
            if gain[j]>bestgain+1e-9:
                bestgain=float(gain[j]);p=valid[j]
                best=(k,float((float(sv[p-1])+float(sv[p]))/2))
        if best is None:return node
        k,t=best;left=idx[self.x[idx,k]<=t];right=idx[self.x[idx,k]>t]
        if min(len(left),len(right))<self.minleaf:return node
        node.update(feature=self.names[k],threshold=t,gain=bestgain,left=self.grow(left,depth+1),right=self.grow(right,depth+1))
        return node
    def predict(self,x):
        z=np.zeros(len(x),dtype=np.int8)
        def walk(node,idx):
            if 'feature' not in node:
                z[idx]=node['action'];return
            mask=x[node['feature']].to_numpy()[idx]<=node['threshold']
            walk(node['left'],idx[mask]);walk(node['right'],idx[~mask])
        walk(self.root,np.arange(len(x)))
        return z

def summary(out,y,a):
    r=y[np.arange(len(y)),a]
    take=a>0;n=int(take.sum());profit=int(round(r.sum()*200));stake=200*n
    payouts=np.rint((r[take]+1)*200).astype(int)
    hits=0
    for j,name in enumerate(NAMES,1):
        hits+=int((out.loc[a==j,name+'_hits']>0).sum())
    return dict(races=len(a),buy=n,profit=profit,stake=stake,payout=stake+profit,
        roi=100*(stake+profit)/stake if stake else None,
        hit_races=hits,hit_rate=100*hits/n if n else None,
        action_counts={ACTIONS[j]:int((a==j).sum()) for j in range(4)},
        profit_without_largest_payout=profit-int(payouts.max()) if n else 0)
def monthly(out,y,a):
    return {m:summary(out.iloc[np.flatnonzero(mask)],y[mask],a[mask]) for m in out.month.unique() for mask in [out.month.eq(m).to_numpy()]}
def flatten_rules(node,path=None):
    path=[] if path is None else path
    if 'feature' not in node:
        return [dict(conditions=path,action=ACTIONS[node['action']],train_races=node['n'],train_profit_yen=round(node['train_reward']*200))]
    k,t=node['feature'],node['threshold']
    return flatten_rules(node['left'],path+[dict(feature=k,op='<=',value=t)])+flatten_rules(node['right'],path+[dict(feature=k,op='>',value=t)])
def main():
    cache=Path(sys.argv[1]);outdir=Path(sys.argv[2]);outdir.mkdir(parents=True,exist_ok=True)
    d,cov=records(cache);x,out,y=matrix(d)
    tr=np.flatnonzero(out.date<'2026-05-01')
    va=np.flatnonzero((out.date>='2026-05-01')&(out.date<'2026-07-01'))
    te=np.flatnonzero(out.date>='2026-07-01')
    assert min(len(tr),len(va),len(te))>=500
    x=encode(x,tr)
    # Candidate complexity is a research design choice, not manually selected race criteria.
    # Compare action-specific and multi-action policies with abstention always available.
    scopes={n:[0,j] for j,n in enumerate(NAMES,1)}
    scopes['joint']=[0,1,2,3]
    report=dict(status='direct_policy_discovery_reused_historical_test',coverage=cov,
      feature_count=x.shape[1],train_races=len(tr),validation_races=len(va),test_races=len(te),
      objective='direct observed net monetary reward, with skip as zero reward',
      wide_timed_odds=False,scopes={})
    for scope,allowed in scopes.items():
        trials=[];fitted=[]
        for depth in [1,2,3,4]:
            for fraction in [.015,.04,.08]:
                leaf=max(30,round(len(tr)*fraction))
                for penalty,shrink in [(0,0),(1,30),(2,60)]:
                    tree=PolicyTree(depth,leaf,penalty,shrink,allowed).fit(x.iloc[tr],y[tr])
                    a=tree.predict(x.iloc[va]);m=summary(out.iloc[va],y[va],a)
                    trial=dict(depth=depth,minleaf=leaf,penalty=penalty,shrink=shrink,validation=m)
                    trials.append(trial);fitted.append(tree)
        # No arbitrary prediction cutoff: policy itself selects abstention.
        # Select only by earlier validation net reward, compare against skip.
        j=max(range(len(trials)),key=lambda i:(trials[i]['validation']['profit'],-trials[i]['depth']))
        best=trials[j];tree=fitted[j]
        if best['validation']['profit']<=0:
            a=np.zeros(len(te),dtype=int);rules=[];status='skip_selected'
        else:
            a=tree.predict(x.iloc[te]);rules=flatten_rules(tree.root);status='candidate'
        result=dict(status=status,selected=best,discovered_rules=rules,
            test=summary(out.iloc[te],y[te],a),test_monthly=monthly(out.iloc[te],y[te],a),
            all_trials=trials)
        report['scopes'][scope]=result
        ledger=out.iloc[te].copy();ledger['action']=[ACTIONS[i] for i in a]
        ledger['realized_profit']=np.rint(y[te][np.arange(len(te)),a]*200).astype(int)
        ledger.to_csv(outdir/(scope+'_decisions.csv'))
        print(scope,json.dumps({k:v for k,v in result.items() if k not in ['all_trials','discovered_rules']},ensure_ascii=False),flush=True)
    (outdir/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    compact={**report,'scopes':{k:{a:b for a,b in v.items() if a!='all_trials'} for k,v in report['scopes'].items()}}
    print(json.dumps(compact,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
