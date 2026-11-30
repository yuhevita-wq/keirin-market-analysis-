"""Second-stage race gate on frozen learned wide generators.
Historical replay only: earlier test periods have been inspected in previous work.
No live wide quotes available. Use official payouts only as labels.
"""
import os,sys,json,math,re,gzip
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier,RandomForestRegressor
from sklearn.linear_model import Ridge
sys.path.insert(0,os.environ['RUNNER_TEMP'])
import train_generation as gen
import rich_gate as rich
NAMES=['hit','two_stage','direct_return']
def stats(d,mask):
    t=d.loc[mask];n=len(t);s=n*200;p=int(t.payout.sum())
    return dict(races=n,stake=s,payout=p,profit=p-s,roi=100*p/s if s else None,
       hit_races=int((t.hits>0).sum()),hit_rate=100*float((t.hits>0).mean()) if n else None,
       double_hit_races=int((t.hits==2).sum()),profit_without_max=p-s-int(t.payout.max()) if n else 0)
def records(cache):
    arr,races,cov=gen.build(cache)
    train=[r for r in races if r[1]<'2026-01-01']
    assert len(train)>=500 and train[-1][1]<'2026-01-01'
    scores=gen.fit_scores(arr,train[-1][4],False)
    future=[r for r in races if r[1]>='2026-01-01']
    market,mcov=rich.build(cache)
    market=market.drop(columns=['payout','stake','tickets'],errors='ignore')
    assert market.race_id.is_unique
    market_ids=set(market.race_id)
    rows=[]
    for rid,day,n,a,b,cars in future:
        if rid not in market_ids:continue
        f={};chosen={}
        for name in NAMES:
            form,idx=gen.select(scores[name][a:b],n)
            chosen[name]=(form,idx)
            for model in NAMES:
                z=scores[model][a:b]
                total=np.sort(z[gen.FORMS[n][1]].sum(axis=1))[::-1]
                f['g_'+name+'_'+model+'_selected_sum']=float(z[idx].sum())
                f['g_'+model+'_best_margin']=float(total[0]-total[1])
                f['g_'+model+'_mean']=float(z.mean())
                f['g_'+model+'_std']=float(z.std())
            f['g_'+name+'_axis']=int(form[0])+1
        for name,(form,idx) in chosen.items():
            axis,j,k=map(int,form)
            keys=[tuple(sorted((cars[axis],cars[j]))),tuple(sorted((cars[axis],cars[k])))]
            ret=arr[a:b,-1][idx]
            x=arr[a:b,:-1][idx]
            row=dict(race_id=rid,date=day,month=day[:7],model=name,
                axis_rank=axis+1,ticket1='-'.join(map(str,keys[0])),ticket2='-'.join(map(str,keys[1])),
                payout=int(round(float(ret.sum())*100)),hits=int((ret>0).sum()),**f)
            for i in range(x.shape[1]):
                row['g_pair_mean'+str(i)]=float(x[:,i].mean())
                row['g_pair_diff'+str(i)]=float(abs(x[0,i]-x[1,i]))
            for other,(form2,idx2) in chosen.items():
                row['g_agreement_'+other]=len(set(idx)&set(idx2))
                row['g_axis_agreement_'+other]=int(axis==form2[0])
            rows.append(row)
    d=pd.DataFrame(rows).merge(market,on=['race_id','date','month'],validate='many_to_one')
    assert len(d)>0
    # Add selected-pair-specific support from each available timed market,
    # not final odds and not a synthetic wide price.
    lookup={rid:g[['model','ticket1','ticket2']].to_dict('records') for rid,g in d.groupby('race_id')}
    extra=[]
    seen=set()
    for f in sorted((cache/'timed').glob('*/*.json.gz')):
        with gzip.open(f,'rt') as stream:
            records=json.load(stream)
        for r in records.values():
            off=r.get('official',{});src=off.get('source')
            url=r.get('official_url') or (src.get('url','') if isinstance(src,dict) else '')
            match=re.search(r'/racedetail/(\d{16})/',url)
            if not match or match[1] not in lookup or match[1] in seen or not off.get('deadline'):continue
            rid=match[1]
            deadline=datetime.fromisoformat(off['deadline'])
            books={p:rich.quotes(r,p,deadline,5) for p in rich.POOLS}
            if not all(books.values()):continue
            seen.add(rid)
            for a in lookup[rid]:
                row={'race_id':rid,'model':a['model']}
                for pool,book in books.items():
                    weights=[(set(map(int,k.split('-'))),1/v) for k,v in book.items()]
                    norm=sum(v for _,v in weights)
                    for key in ['ticket1','ticket2']:
                        pair=set(map(int,a[key].split('-')))
                        w=[v for k,v in weights if pair<=k]
                        row['s_'+pool+'_'+key+'_mass']=sum(w)/norm
                        row['s_'+pool+'_'+key+'_minprice']=1/max(w) if w else np.nan
                extra.append(row)
    if extra:
        d=d.merge(pd.DataFrame(extra),on=['race_id','model'],how='left',validate='one_to_one')
    for k in d:
        if k.startswith('c_'):d[k]=d[k].fillna('unknown').astype(str)
    assert d.groupby('race_id').size().eq(3).all()
    return d,dict(generator_fit=len(train),generator_coverage=cov,market_coverage=mcov,
       common_races=d.race_id.nunique(),pair_market_join=len(seen))

def preprocess(cols):
    cat=[c for c in cols if c.startswith('c_')];num=[c for c in cols if c not in cat]
    return ColumnTransformer([('n',make_pipeline(SimpleImputer(strategy='constant',fill_value=-999),StandardScaler()),num),
      ('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
def reg(name):
    if name=='ridge':return Ridge(alpha=100)
    if name=='rf':return RandomForestRegressor(n_estimators=160,max_depth=5,min_samples_leaf=60,n_jobs=2,random_state=42)
    return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=12,min_samples_leaf=60,l2_regularization=20,random_state=42)
def predict(tr,other,cols,method):
    y=tr.payout.to_numpy()/200
    if method=='two_stage':
        hit=make_pipeline(preprocess(cols),HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,min_samples_leaf=60,l2_regularization=20,random_state=42))
        hit.fit(tr[cols],y>0)
        pay=make_pipeline(preprocess(cols),reg('hist')).fit(tr.loc[y>0,cols],y[y>0])
        return hit.predict_proba(other[cols])[:,1]*np.maximum(pay.predict(other[cols]),0)-1
    return make_pipeline(preprocess(cols),reg(method)).fit(tr[cols],y-1).predict(other[cols])

def choose(d,method):
    z=d[d.method==method].copy()
    # One model / one pair of tickets per race. No double purchases.
    return z.sort_values(['race_id','score','model'],ascending=[True,False,True]).drop_duplicates('race_id')

def eval_scope(v,t,scope):
    if scope!='joint':
        v=v[v.model==scope];t=t[t.model==scope]
    candidates=[];fixed=[]
    for method in sorted(v.method.unique()):
        va=choose(v,method);te=choose(t,method)
        assert va.race_id.is_unique and te.race_id.is_unique
        levels=np.unique(np.r_[0.,np.quantile(va.score,np.r_[np.linspace(0,.95,20),.97,.99])])
        for threshold in levels:
            m=stats(va,va.score>=threshold)
            if m['races']>=30:
                candidates.append((m['profit'],m['profit_without_max'],method,float(threshold),m))
        for fraction in [.05,.10,.20,.30,.50]:
            q=float(np.quantile(va.score,1-fraction))
            fixed.append(dict(method=method,validation_target_fraction=fraction,threshold=q,
                validation=stats(va,va.score>=q),test=stats(te,te.score>=q)))
    # Compare full profit objective to no-purchase; max payout robustness on validation only.
    ok=[a for a in candidates if a[0]>0 and a[1]>0]
    if not ok:
        z=choose(t,sorted(t.method.unique())[0]);z['buy']=False
        result={'status':'no_validated_positive_policy','test':stats(z,z.buy)}
    else:
        p,robust,method,threshold,val=max(ok,key=lambda a:a[0])
        z=choose(t,method);z['buy']=z.score>=threshold
        result=dict(status='validated_candidate',method=method,threshold=threshold,validation=val,test=stats(z,z.buy))
    result['fixed_coverage_diagnostics']=fixed
    result['test_monthly']={k:stats(g,g.buy) for k,g in z.groupby('month')}
    return result,z

def main():
    cache=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    d,cov=records(cache)
    train=d[d.date<'2026-05-01'];val=d[(d.date>='2026-05-01')&(d.date<'2026-07-01')];test=d[d.date>='2026-07-01']
    assert min(len(train),len(val),len(test))>=900
    assert train.date.max()<val.date.min()<=val.date.max()<test.date.min()
    report=dict(status='historical_second_stage_replay_not_fresh_holdout',coverage=cov,
        race_counts={k:v.race_id.nunique() for k,v in [('train',train),('validation',val),('test',test)]},
        date_ranges={k:[v.date.min(),v.date.max()] for k,v in [('train',train),('validation',val),('test',test)]},
        wide_timed_odds=False,objective='net profit, fixed 200 yen, at most one formation per race',
        all_buy={name:stats(test[test.model==name],np.ones(len(test[test.model==name]),bool)) for name in NAMES},
        policies={})
    v=[];t=[]
    for name in NAMES:
        tr=train[train.model==name];va=val[val.model==name];te=test[test.model==name]
        for family,prefix in [('base',('b_','c_','g_')),('market',('m_','d_','s_','g_')),('full',('b_','c_','g_','m_','d_','s_'))]:
            cols=[k for k in d if k.startswith(prefix) and tr[k].notna().any()]
            for kind in ['ridge','rf','hist','two_stage']:
                method=family+'_'+kind
                joined=pd.concat([va,te]);scores=predict(tr,joined,cols,kind)
                for frame,values,dest in [(va,scores[:len(va)],v),(te,scores[len(va):],t)]:
                    z=frame[['race_id','date','month','model','payout','hits','ticket1','ticket2']].copy()
                    z['method']=method;z['score']=values;dest.append(z)
                print(name,method,'features',len(cols),flush=True)
    v=pd.concat(v,ignore_index=True);t=pd.concat(t,ignore_index=True)
    for scope in NAMES+['joint']:
        result,z=eval_scope(v,t,scope)
        report['policies'][scope]=result
        z.to_csv(out/(scope+'_decisions.csv'),index=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    compact={**report,'policies':{k:{a:b for a,b in v.items() if a!='fixed_coverage_diagnostics'} for k,v in report['policies'].items()}}
    print(json.dumps(compact,indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
