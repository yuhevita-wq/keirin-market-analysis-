"""Wide fixed provisional rank-3 anchor replay, rich pre-race gate.
Cross-market timed odds are NOT wide quotes. All returns official.
Compare feature groups on same complete matched universe, monthly expanding
train, 2 prior months validation, next month test. No post-cutoff input.
"""
import os,sys,json,math,re,gzip,subprocess,sqlite3
from pathlib import Path
from datetime import datetime,timedelta
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor
from sklearn.linear_model import Ridge,LogisticRegression
sys.path.insert(0,os.environ['RUNNER_TEMP'])
from train import prepare,published_inputs,load,winning_keys
from train_purchase import canonical
POOLS=['umaren','umatan','trio']
def archive(root):
    for month in range(1,11):
        m=f'{month:02d}'; d=root/m;d.mkdir(parents=True,exist_ok=True)
        p=subprocess.run(['gh','release','download',f'path-odds-2026-{m}','--pattern','2026-*.json.gz','--dir',str(d),'--skip-existing'],capture_output=True,text=True)
        if p.returncode: print('archive_download_warning',m,p.stderr[-500:],flush=True)
        for file in sorted(d.glob('*.json.gz')):
            with gzip.open(file,'rt') as f:
                yield from json.load(f).values()
def quotes(r,p,deadline,minutes):
    target=deadline-timedelta(minutes=minutes)
    frames={}
    for frame in r.get('pools',{}).get(p,{}).get('frames',[]):
        label=frame.get('label','')
        if frame.get('final') or not re.fullmatch(r'\d{2}:\d{2}',label):continue
        h,m=map(int,label.split(':'))
        if h>23 or m>59:continue
        dt=deadline.replace(hour=h,minute=m,second=0,microsecond=0)
        if 0<=(target-dt).total_seconds()<=120:
            frames.setdefault(dt,[]).append(frame.get('odds',{}))
    if not frames or len(frames[max(frames)])!=1:return {}
    return {canonical(p,k):float(v) for k,v in frames[max(frames)][0].items()
            if isinstance(v,(int,float)) and math.isfinite(v) and v>=1}
def metadata(cache):
    result={}
    # Only whitelisted pre-race columns; never select result-related columns.
    wanted=['race_type','race_name','grade','race_class','class','meeting_day','day_no',
            'race_no','venue','venue_name','bank_length','track_length','start_time']
    for market in ['F1','F2']:
        for year in [2025,2026]:
            dbpath=cache/f'{market}-{year}.sqlite'
            with sqlite3.connect(dbpath) as db:
                cols={x[1] for x in db.execute('pragma table_info(races)')}
                chosen=[k for k in wanted if k in cols]
                print('race_schema',market,year,chosen,flush=True)
                sql='SELECT race_id'+''.join(', "'+k+'"' for k in chosen)+' FROM races'
                for row in db.execute(sql):
                    result[row[0]]={'c_grade':market,**{'c_'+k:str(v) for k,v in zip(chosen,row[1:]) if v is not None}}
    return result
def base_rows(cache):
    prepare(cache);lines,pay=published_inputs(cache);meta=metadata(cache)
    result={}
    for rid,day,cars,x,groups,outcome,counts,hits in load(cache,lines):
        if not day.startswith('2026-') or min(groups)<0:continue
        n=len(cars);counts=np.rint(np.expm1(x[:,5])).astype(int)
        if min(counts)<1:continue
        official=pay.get(rid,{}).get('wide',{})
        if set(official)!=winning_keys(cars,outcome)['wide']:continue
        rate=(x[:,:3].sum(axis=1)*counts+20*3/n)/(counts+20)
        rank=sorted(range(n),key=lambda i:(-rate[i],cars[i]));a,b,c=rank[:3]
        pair=lambda i,j:'-'.join(map(str,sorted((cars[i],cars[j]))))
        tickets=[pair(a,c),pair(b,c)]
        sizes=sorted([int((groups==g).sum()) for g in set(groups)],reverse=True)
        f={'b_field':n,'b_lines':len(sizes),'b_largest_line':max(sizes),
           'b_solo':sizes.count(1),'b_ab_same':int(groups[a]==groups[b]),
           'b_ac_same':int(groups[a]==groups[c]),'b_bc_same':int(groups[b]==groups[c])}
        for j,i in enumerate(rank):
            f[f'b_rate_rank{j+1}']=rate[i]
            f[f'b_hist_rank{j+1}']=counts[i]
            for k,v in enumerate(x[i]):f[f'b_r{j+1}_x{k}']=v
            if j+1<n:f[f'b_gap{j+1}']=rate[i]-rate[rank[j+1]]
        for k in range(x.shape[1]):
            for nm,fn in [('mean',np.mean),('std',np.std),('min',np.min),('max',np.max)]:
                f[f'b_x{k}_{nm}']=fn(x[:,k])
        line_rates=sorted([sum(rate[groups==g]) for g in set(groups)],reverse=True)
        for j,v in enumerate(line_rates):f[f'b_line_strength{j}']=v
        f['b_line_strength_gap']=line_rates[0]-line_rates[1] if len(line_rates)>1 else 0
        for j,i in enumerate([a,b,c]):
            f[f'b_line_strength_rank{j+1}']=sum(rate[groups==groups[i]])
            f[f'b_line_other_rank{j+1}']=sum(rate[groups==groups[i]])-rate[i]
        result[rid]=(day,cars,rank,groups,f,meta.get(rid,{}),tickets,sum(official.get(k,0) for k in tickets))
    return result
def market_features(book,p,cars,rank,groups):
    if not book:return {}
    n=len(cars);a,b,c=[cars[i] for i in rank[:3]]
    prefix='m_'+p+'_'
    inv={tuple(map(int,k.split('-'))):1/v for k,v in book.items()}
    valid={k:v for k,v in inv.items() if len(set(k))==len(k) and set(k)<=set(cars)}
    if not valid:return {}
    total=sum(valid.values()); q={k:v/total for k,v in valid.items()}
    prob=np.array(sorted(q.values(),reverse=True)); odds=np.array(list(book.values()))
    expected=n*(n-1) if p=='umatan' else math.comb(n,3 if p=='trio' else 2)
    f={prefix+'coverage':len(valid)/expected,prefix+'inv_sum':total,
       prefix+'entropy':-sum(prob*np.log(prob)),prefix+'top1':prob[0],
       prefix+'top3':sum(prob[:3]),prefix+'top5':sum(prob[:5]),
       prefix+'min_odds':odds.min(),prefix+'median_odds':np.median(odds)}
    for j,i in enumerate(rank):
        car=cars[i]
        f[prefix+f'rider{j+1}_mass']=sum(v for k,v in q.items() if car in k)
        if p=='umatan':
            f[prefix+f'rider{j+1}_head']=sum(v for k,v in q.items() if k[0]==car)
            f[prefix+f'rider{j+1}_second']=sum(v for k,v in q.items() if k[1]==car)
    for key,i,j in [('ab',a,b),('ac',a,c),('bc',b,c)]:
        f[prefix+key+'_mass']=sum(v for k,v in q.items() if i in k and j in k)
        if p!='trio':
            f[prefix+key+'_odds_min']=min([1/v for k,v in valid.items() if i in k and j in k],default=np.nan)
    f[prefix+'all_abc_mass']=sum(v for k,v in q.items() if set([a,b,c])<=set(k))
    g={car:int(groups[i]) for i,car in enumerate(cars)}
    f[prefix+'same_line_mass']=sum(v for k,v in q.items() if len(set(g[i] for i in k))==1)
    return f
def build(cache):
    base=base_rows(cache);seen=set();rows=[];cov={'base_races':len(base),'archive_records':0,'matched':0,'complete_three_markets':0}
    for r in archive(cache/'timed'):
        cov['archive_records']+=1
        off=r.get('official',{});src=off.get('source')
        url=r.get('official_url') or (src.get('url','') if isinstance(src,dict) else '')
        match=re.search(r'/racedetail/(\d{16})/',url)
        if not match or match[1] not in base or match[1] in seen or not off.get('deadline'):continue
        rid=match[1];day,cars,rank,groups,b,meta,tickets,payout=base[rid]
        if day!=r.get('race_date') or cars!=r.get('cars') or int(rid[-2:])!=int(r.get('race_no',-1)):continue
        seen.add(rid);cov['matched']+=1
        deadline=datetime.fromisoformat(off['deadline'])
        features={}
        for pool in POOLS:
            q5=quotes(r,pool,deadline,5)
            if not q5:break
            f5=market_features(q5,pool,cars,rank,groups)
            if not f5:break
            features.update(f5)
            f10=market_features(quotes(r,pool,deadline,10),pool,cars,rank,groups)
            for k,v in f10.items():
                if k in f5:features['d_'+k]=f5[k]-v
        else:
            cov['complete_three_markets']+=1
            rows.append(dict(race_id=rid,date=day,month=day[:7],stake=200,payout=payout,
                       tickets=';'.join(tickets),**b,**meta,**features,
                       c_venue_code=rid[:2],b_race_no=int(rid[-2:]),b_hour=deadline.hour))
    return pd.DataFrame(rows),cov
def metrics(d,mask):
    t=d.loc[mask];s=int(t.stake.sum());p=int(t.payout.sum())
    return dict(races=len(t),stake=s,payout=p,profit=p-s,roi=100*p/s if s else None,
                hits=int((t.payout>0).sum()),profit_without_max=p-s-int(t.payout.max()) if len(t) else 0)
def fit(d,cols,name):
    cat=[c for c in cols if c.startswith('c_')];num=[c for c in cols if c not in cat]
    pre=ColumnTransformer([('n',make_pipeline(SimpleImputer(strategy='constant',fill_value=-999),StandardScaler()),num),
        ('c',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
    m={'hist':HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=15,random_state=42),
       'rf':RandomForestRegressor(n_estimators=120,max_depth=6,min_samples_leaf=50,n_jobs=2,random_state=42),
       'ridge':Ridge(alpha=100)}[name]
    return make_pipeline(pre,m).fit(d[cols],(d.payout-d.stake)/d.stake)
def evaluate(d,mode):
    months=sorted(d.month.unique());reports=[];ledger=[]
    for i in range(4,len(months)):
        mo=months[i];tr=d[d.month<months[i-2]];va=d[d.month.isin(months[i-2:i])];te=d[d.month==mo].copy()
        if len(tr)<500 or len(va)<300 or len(te)<100:continue
        allowed={'base':('b_','c_'),'market':('m_','d_'),'full':('b_','c_','m_','d_')}[mode]
        cols=[k for k in d if k.startswith(allowed) and tr[k].notna().any()]
        best=(0,None,None);models={};validation=[]
        for name in ['hist','rf','ridge']:
            m=fit(tr,cols,name);models[name]=m;s=m.predict(va[cols])
            for t in np.unique(np.r_[0.,np.quantile(s,np.r_[np.linspace(0,.95,20),.97,.99])]):
                v=metrics(va,s>=t)
                if v['races']>=30 and v['profit_without_max']>0 and v['profit']>best[0]:
                    best=(v['profit'],name,float(t))
            # report top score calibration independent of chosen policy
            validation.append({'model':name,'top10pct':metrics(va,s>=np.quantile(s,.9))})
        te['buy']=False;te['score']=np.nan
        if best[1]:
            te['score']=models[best[1]].predict(te[cols]);te['buy']=te.score>=best[2]
        reports.append(dict(month=mo,train=len(tr),validation=len(va),features=len(cols),model=best[1],threshold=best[2],validation_profit=best[0],
            all_buy=metrics(te,np.ones(len(te),bool)),gate=metrics(te,te.buy),validation_top_decile=validation))
        ledger.append(te[['race_id','date','stake','payout','tickets','buy','score']])
    if not ledger:return {'status':'insufficient_temporal_coverage','months':months},pd.DataFrame()
    z=pd.concat(ledger)
    return dict(monthly=reports,all_buy=metrics(z,np.ones(len(z),bool)),gate=metrics(z,z.buy)),z
def main():
    cache=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    d,cov=build(cache);assert len(d)>0,'no matched records'
    for k in d:
        if k.startswith('c_'):d[k]=d[k].fillna('unknown').astype(str)
    print('coverage',cov,'monthly',d.month.value_counts().sort_index().to_dict(),flush=True)
    report={'status':'partial_wide_replay_not_exact_current_laboq','coverage':cov,
        'months':d.month.value_counts().sort_index().to_dict(),
        'feature_count':sum(k.startswith(('b_','c_','m_','d_')) for k in d),
        'odds':'cross-market pre-cutoff only, no wide odds','models':{}}
    for mode in ['base','market','full']:
        report['models'][mode],z=evaluate(d,mode)
        z.to_csv(out/f'{mode}_decisions.csv',index=False)
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
