"""HARUQ FORMATION ATLAS: independent sequential podium model + OOF formation calibration.
Uses every readable eligible men's race 2021-2026. Closing odds only for retrospective
formation scoring. No private key, no production deployment, no wager execution.
"""
from pathlib import Path
from collections import Counter
import argparse,gzip,itertools,json,math,unicodedata
import numpy as np,pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss,brier_score_loss

A=argparse.ArgumentParser()
A.add_argument('--root',type=Path,default=Path('.'));A.add_argument('--history',type=Path,default=Path('history'))
A.add_argument('--out',type=Path,default=Path('formation-atlas-results'))
A.add_argument('--threads',type=int,default=4)
args=A.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
audit=Counter()
key=['race_id','car_no']
cols=set(key+['race_date','track','meeting_grade','race_type','player_name','prefecture','term','class','style','line_id','line_position','line_size','line_role','finish_position'])
def read(path):
    return pd.read_csv(path,dtype=str,usecols=lambda c:c in cols,encoding='utf-8-sig')
def paired(e,r):
    a,b=read(e),read(r)
    a=a.drop_duplicates();b=b.drop_duplicates()
    bad_dups=set(a.loc[a.duplicated(key,keep=False),'race_id'])|set(b.loc[b.duplicated(key,keep=False),'race_id'])
    audit['conflicting_roster_duplicates']+=len(bad_dups)
    a=a[~a.race_id.isin(bad_dups)];b=b[~b.race_id.isin(bad_dups)]
    if 'finish_position' in a:a=a.drop(columns='finish_position')
    z=a.merge(b[key+['finish_position']],on=key,how='outer',indicator=True,validate='one_to_one')
    bad=set(z.loc[z._merge!='both','race_id'])
    audit['roster_mismatch']+=len(bad)
    return z.loc[~z.race_id.isin(bad)].drop(columns='_merge')
parts=[]
for e in sorted((args.history/'data/rider_history_extended/batches').glob('*/entries.csv')):
    parts.append(paired(e,e.with_name('results.csv')))
for p in sorted((args.root/'data/rider_condition_2025_202610_full').glob('rider_races_*.csv.gz')):
    parts.append(read(p))
for e in sorted((args.root/'data/haruq_atlas/readable').glob('20*/*/entries.csv.gz')):
    parts.append(paired(e,e.with_name('results.csv.gz')))
if not parts:raise RuntimeError('No historical data')
d=pd.concat(parts,ignore_index=True)
audit['source_rows']=len(d);audit['source_races']=d.race_id.nunique()
d['date']=pd.to_datetime(d.race_date,errors='coerce')
d['car_no']=pd.to_numeric(d.car_no,errors='coerce')
d['finish']=pd.to_numeric(d.finish_position,errors='coerce')
d=d[d.date.between('2021-01-01','2026-12-31') & d.car_no.between(1,9)].copy()
d=d.drop_duplicates()
bad_dups=set(d.loc[d.duplicated(key,keep=False),'race_id']);audit['conflicting_cross_source_races']=len(bad_dups);d=d[~d.race_id.isin(bad_dups)].copy()
isgirl=d.race_type.fillna('').str.contains('ガールズ|女子|Ｌ級|L級')|d['class'].fillna('').str.startswith('L')
bad=set(d.loc[isgirl,'race_id']);audit['girls_excluded']=len(bad);d=d.loc[~d.race_id.isin(bad)].copy()
good=d.groupby('race_id').agg(n=('car_no','size'),dates=('date','nunique'))
pod=d[d.finish.isin([1,2,3])].groupby(['race_id','finish']).size().unstack(fill_value=0).reindex(columns=[1,2,3],fill_value=0)
valid=set(good.index[good.n.between(5,9)&(good.dates==1)])&set(pod.index[(pod==1).all(axis=1)])
audit['invalid_podium_or_field']=d.race_id.nunique()-len(valid)
d=d[d.race_id.isin(valid)].copy()
# Historical identity is explicitly provisional. Do not join unknown identities.
def norm(s): return unicodedata.normalize('NFKC',str(s)).replace(' ','').replace('　','')
d['identity']=[norm(n)+'|'+norm(p)+'|'+norm(t) if pd.notna(n) and pd.notna(p) and pd.notna(t) else '' for n,p,t in zip(d.player_name,d.prefecture,d.term)]
d['win']=(d.finish==1).astype(int);d['top3']=d.finish.isin([1,2,3]).astype(int)
d['field']=d.groupby('race_id').car_no.transform('size')
d['relative_finish']=((d.finish.fillna(d.field)-1)/(d.field-1)).clip(0,1)
# Day aggregate followed by shifted rolling windows prevents same-day/future leakage.
h=d[d.identity!=''].groupby(['identity','date']).agg(runs=('win','size'),wins=('win','sum'),top3s=('top3','sum'),rank_sum=('relative_finish','sum')).reset_index().sort_values(['identity','date'])
for c in ['runs','wins','top3s','rank_sum']:
    h['prior_'+c]=h.groupby('identity')[c].cumsum()-h[c]
    h['recent_'+c]=h.groupby('identity')[c].transform(lambda z:z.shift(1).rolling(20,min_periods=1).sum())
d=d.merge(h.drop(columns=['runs','wins','top3s','rank_sum']),on=['identity','date'],how='left',validate='many_to_one')
for pref in ['prior','recent']:
    for c in ['wins','top3s','rank_sum']:
        d[pref+'_'+c+'_rate']=d[pref+'_'+c]/d[pref+'_runs'].replace(0,np.nan)
d['line_position']=pd.to_numeric(d.line_position,errors='coerce')
d['line_size']=pd.to_numeric(d.line_size,errors='coerce')
d['term']=pd.to_numeric(d.term,errors='coerce')
d['line_id_num']=pd.to_numeric(d.line_id,errors='coerce')
d['class_code']=d['class'].map({'S1':5,'S2':4,'SS':6,'A1':3,'A2':2,'A3':1})
d['style_code']=d['style'].map({'逃':1,'両':2,'追':3})
d['track_code']=pd.to_numeric(d.race_id.str[:2],errors='coerce')
d['phase_code']=0
for pat,c in [('予選',1),('準決勝',2),('決勝',3),('選抜',4),('特選',5),('一般|敗者',6),('特別選抜',7),('グランプリ|ＧＰ|GP',8)]:
    sel=d.race_type.fillna('').str.contains(pat,regex=True)
    # Match longer stage strings first where overlap exists.
    if pat=='決勝':sel &= ~d.race_type.fillna('').str.contains('準決勝')
    d.loc[sel,'phase_code']=c
d['grade_code']=d.meeting_grade.map({'F2':1,'F1':2,'G3':3,'G2':4,'G1':5,'GP':6})
base=['field','term','class_code','style_code','track_code','phase_code','grade_code','line_position','line_size','prior_runs','recent_runs']+[f'{p}_{c}_rate' for p in ['prior','recent'] for c in ['wins','top3s','rank_sum']]
for c in ['prior_wins_rate','recent_wins_rate','prior_top3s_rate','recent_top3s_rate','prior_rank_sum_rate','class_code','line_size']:
    d[c+'_rel']=d[c]-d.groupby('race_id')[c].transform('mean')
    base.append(c+'_rel')
d=d.sort_values(['date','race_id','car_no']).reset_index(drop=True)
# Store padded race tensors. Race IDs aren't predictive inputs.
groups=d.groupby('race_id',sort=False);meta=[];X=[];line=[];cars=[];labels=[]
for rid,g in groups:
    n=len(g);a=np.full((9,len(base)),np.nan,np.float32);a[:n]=g[base].to_numpy(np.float32)
    l=np.full(9,np.nan,np.float32);l[:n]=g.line_id_num.to_numpy(np.float32)
    ca=np.zeros(9,np.int8);ca[:n]=g.car_no.to_numpy(np.int8)
    ys=[int(np.flatnonzero(g.finish.to_numpy()==i)[0]) for i in [1,2,3]]
    meta.append((rid,g.date.iloc[0].strftime('%Y-%m-%d'),str(g.race_type.iloc[0]),str(g.meeting_grade.iloc[0]),n))
    X.append(a);line.append(l);cars.append(ca);labels.append(ys)
X=np.asarray(X);line=np.asarray(line);cars=np.asarray(cars);labels=np.asarray(labels)
meta=pd.DataFrame(meta,columns=['race_id','date','race_type','grade','n'])
meta['year']=meta.date.str[:4].astype(int)
meta.groupby('year').size().rename('eligible_races').to_csv(out/'race_population.csv')
json.dump(dict(audit),open(out/'input_audit.json','w'),indent=2,ensure_ascii=False)
print('Eligible population:',meta.groupby('year').size().to_dict(),flush=True)
def design(r,i,prev):
    f=[X[r,i]]
    for j in prev:
        relation=np.where(np.isfinite(line[r,i])&np.isfinite(line[r,j]),(line[r,i]==line[r,j]).astype(float),np.nan)
        f.extend([X[r,j],X[r,i]-X[r,j],relation[:,None]])
    return np.hstack(f).astype(np.float32)
def softmax(v,sizes):
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    mx=np.maximum.reduceat(v,starts); e=np.exp(v-np.repeat(mx,sizes))
    return e/np.repeat(np.add.reduceat(e,starts),sizes)
def train_stage(indices,stage):
    r=np.repeat(indices,meta.n.to_numpy()[indices]);i=np.concatenate([np.arange(n) for n in meta.n.to_numpy()[indices]])
    prev=[labels[r,j] for j in range(stage)]
    keep=np.ones(len(r),bool)
    for j in prev:keep&=i!=j
    r=r[keep];i=i[keep];prev=[j[keep] for j in prev]
    y=(i==labels[r,stage]).astype(np.float32);sizes=meta.n.to_numpy()[indices]-stage
    feat=design(r,i,prev)
    assert len(y)==sum(sizes) and y.sum()==len(indices)
    def objective(pred,data):
        p=softmax(pred,sizes);return p-y,np.maximum(p*(1-p),1e-5)
    train=lgb.Dataset(feat,label=y,group=sizes)
    return lgb.train(dict(objective=objective,learning_rate=.045,num_leaves=31,min_data_in_leaf=150,lambda_l2=12,feature_fraction=.8,verbosity=-1,num_threads=args.threads,seed=2027),train,num_boost_round=220)
def infer(indices,models):
    # Batched predictions over every admissible conditional sequence; no teacher forcing.
    maps={n:[np.array(list(itertools.permutations(range(n),k)),np.int8) for k in [1,2,3]] for n in range(5,10)}
    for n in range(5,10):
        seq=indices[meta.n.to_numpy()[indices]==n]
        for start in range(0,len(seq),256):
            ri=seq[start:start+256];pred=[]
            for stage in range(3):
                a=maps[n][stage];r=np.repeat(ri,len(a));j=np.tile(a,(len(ri),1))
                v=models[stage].predict(design(r,j[:,-1],[j[:,k] for k in range(stage)]),raw_score=True,num_threads=args.threads)
                pred.append(softmax(v,np.full(len(v)//(n-stage),n-stage)).reshape(len(ri),-1))
            pairs={tuple(t):i for i,t in enumerate(maps[n][1])}
            tr=maps[n][2];p=pred[0][:,tr[:,0]]*pred[1][:,[pairs[tuple(t[:2])] for t in tr]]*pred[2]
            assert np.max(np.abs(p.sum(axis=1)-1))<1e-6
            for i,r in enumerate(ri):yield r,tr,p[i]
def load_odds(year):
    path=args.root/f'data/odds_only/odds_{year}.jsonl.gz'
    if not path.exists():return {}
    with gzip.open(path,'rt') as f:
        return {x['race_id']:x['odds']['3連単'] for line in f if (x:=json.loads(line))}
def load_results(year):
    path=args.root/f'data/result_universe_v2/combined/results_{year}.jsonl.gz'
    if not path.exists():return {}
    with gzip.open(path,'rt') as f:return {x['race_id']:x['finish_order'] for line in f if (x:=json.loads(line))}
def candidates(n,tr,p,odds,line_ids):
    # Every singleton and every positional probability-ranked prefix; verified lines
    # also supply candidate slot sets. Explore the Cartesian product, not a fixed family list.
    grid=np.zeros((n,n,n));inv=np.zeros_like(grid);size=np.zeros_like(grid)
    grid[tuple(tr.T)]=p;inv[tuple(tr.T)]=1/odds;size[tuple(tr.T)]=1
    pools=[]
    for k in range(3):
        m=grid.sum(axis=tuple(i for i in range(3) if i!=k))
        order=np.argsort(-m,kind='stable')
        ss={tuple([i]) for i in range(n)}|{tuple(sorted(order[:j])) for j in range(1,n+1)}
        for l in np.unique(line_ids[np.isfinite(line_ids)]):
            ids=np.flatnonzero(line_ids==l)
            if len(ids):ss.add(tuple(ids))
        a=np.zeros((len(ss),n));slots=sorted(ss)
        for j,s in enumerate(slots):a[j,list(s)]=1
        pools.append((slots,a))
    arr=[x[1] for x in pools]
    mats=[np.einsum('ai,bj,ck,ijk->abc',*arr,v,optimize=True).ravel() for v in (grid,inv,size)]
    mass,den,count=mats;count=np.rint(count).astype(int)
    ok=np.flatnonzero((count>0)&(den>0))
    co=np.divide(1,den,out=np.zeros_like(den),where=den>0);ev=mass*co
    # Preserve probability-vs-price frontier and best raw EV for every reachable point count.
    # No fixed bet count; redundant ticket sets deduplicate before scoring.
    keep=set();best=-1
    for i in ok[np.lexsort((-co[ok],-mass[ok]))]:
        if co[i]>best:keep.add(i);best=co[i]
    order=ok[np.argsort(-ev[ok],kind='stable')]
    seen_counts=set()
    for i in order:
        if count[i] not in seen_counts:keep.add(i);seen_counts.add(count[i])
    shapes=tuple(len(x[0]) for x in pools);seen=set()
    market_norm=inv.sum()
    for i in sorted(keep):
        a,b,c=np.unravel_index(i,shapes)
        slots=[pools[k][0][j] for k,j in enumerate([a,b,c])]
        mask=np.isin(tr[:,0],slots[0])&np.isin(tr[:,1],slots[1])&np.isin(tr[:,2],slots[2])
        sig=np.packbits(mask).tobytes()
        if sig in seen:continue
        seen.add(sig)
        yield slots,mask,float(mass[i]),float(co[i]),int(count[i]),float(den[i]/market_norm),len(ok)
allrows=[];splits=[];coverage=[];jointrows=[]
for year in range(2022,2027):
    train=np.flatnonzero(meta.year.to_numpy()<year);test=np.flatnonzero(meta.year.to_numpy()==year)
    if not len(train) or not len(test):continue
    print('Training year',year,'past races',len(train),'OOF races',len(test),flush=True)
    models=[train_stage(train,k) for k in range(3)]
    for k,m in enumerate(models):m.save_model(str(out/f'core-baseline-{year}-stage{k+1}.txt'))
    odds=load_odds(year);truth=load_results(year);nll=[];matches=Counter();rows=[]
    for r,tr,p in infer(test,models):
        rid=meta.race_id.iloc[r];n=int(meta.n.iloc[r]);actual=labels[r]
        yhit=np.all(tr==actual,axis=1);assert yhit.sum()==1
        nll.append(-math.log(max(float(p[yhit][0]),1e-12)))
        if rid not in odds:matches['no_complete_odds']+=1;continue
        if rid not in truth:matches['no_verified_result']+=1;continue
        actual_cars=list(map(int,cars[r,actual]))
        if list(map(int,truth[rid][:3]))!=actual_cars:matches['result_conflict']+=1;continue
        key=['-'.join(map(str,cars[r,t])) for t in tr]
        prices=odds[rid]
        if set(prices)!=set(key):matches['odds_roster_mismatch']+=1;continue
        o=np.array([prices[t] for t in key],float)
        if not np.isfinite(o).all() or np.any(o<=0):matches['bad_prices']+=1;continue
        matches['exact_join']+=1
        winner=int(np.flatnonzero(yhit)[0])
        for slots,mask,prob,co,pts,mkt,searchsize in candidates(n,tr,p,o,line[r,:n]):
            hit=int(mask[winner]);ticket='-'.join(''.join(str(int(cars[r,j])) for j in slot) for slot in slots)
            rows.append((rid,meta.date.iloc[r],year,meta.race_type.iloc[r],meta.grade.iloc[r],n,pts,*map(len,slots),prob,co,mkt,searchsize,int(hit),co*hit,float(o[winner]/pts)*hit,ticket))
    splits.append(dict(year=year,train=len(train),oof=len(test),joint_nll=np.mean(nll),market_races=len(odds),**matches))
    if rows:
        frame=pd.DataFrame(rows,columns=['id','date','year','race_type','grade','n','pts','h','s','t','prob','co','market','searchsize','hit','return_multiple','flat_return','formation'])
        frame.to_csv(out/f'oof_formation_{year}.csv.gz',index=False)
        for col in ['prob','co','market','return_multiple','flat_return']:frame[col]=frame[col].astype('float32')
        for col in ['n','pts','h','s','t','searchsize','hit','year']:frame[col]=pd.to_numeric(frame[col],downcast='integer')
        allrows.append(frame.drop(columns='formation'))
    pd.DataFrame(splits).to_csv(out/'year_splits.csv',index=False)
    print(splits[-1],flush=True)
if not allrows:raise RuntimeError('No exact joined full odds and OOF probability')
f=pd.concat(allrows,ignore_index=True)
f['logco']=np.log(f.co);f['logp']=np.log(f.prob.clip(1e-8));f['logm']=np.log(f.market.clip(1e-8));f['raw_ev']=f.prob*f.co
f['raw_rank']=f.groupby('id').raw_ev.rank(ascending=False,method='min')
for c in ['race_type','grade']:f[c]=f[c].astype('category')
features=['race_type','grade','n','pts','h','s','t','logco','logp','logm','raw_ev','raw_rank','searchsize']
train=f.year<=2024;val=f.year==2025;test=f.year==2026
if not train.any() or not val.any() or not test.any():raise RuntimeError('Missing chronological calibration splits')
results=[];outputs={'raw':f.prob.to_numpy(),'market':f.market.to_numpy()}
for leaves in [7,15,31]:
    for emphasis in [0,5]:
        w=1+emphasis*((f.raw_ev>=1)&(f.raw_rank<=5)).astype(float)
        model=lgb.LGBMClassifier(n_estimators=200,num_leaves=leaves,min_child_samples=200,learning_rate=.035,reg_lambda=12,n_jobs=args.threads,verbosity=-1,random_state=2027)
        model.fit(f.loc[train,features],f.loc[train,'hit'],sample_weight=w[train])
        name=f'gbdt_l{leaves}_w{emphasis}';outputs[name]=model.predict_proba(f[features])[:,1]
        model.booster_.save_model(str(out/(name+'.txt')))
        print('calibrator',name,flush=True)
def metric(mask,q):
    # The candidate risk region is fixed using old raw EV before fitting correction.
    risk=mask&(f.raw_ev>=1)&(f.raw_rank<=5)
    return float(log_loss(f.loc[risk,'hit'],q[risk],labels=[0,1])) if risk.any() else math.inf
chosen=min((k for k in outputs if k.startswith('gbdt')),key=lambda k:metric(val,outputs[k]))
for name,q in outputs.items():
    for split,m in [('train',train),('validation',val),('test',test)]:
        x=f.loc[m,['id','date','co','hit','return_multiple','flat_return','n','grade','race_type']].copy()
        x['p']=q[m];x['ev']=x.p*x.co
        x=x.sort_values(['ev','id'],ascending=[False,True]).drop_duplicates('id')
        x=x[x.ev>=1.4]
        results.append(dict(model=name,split=split,risk_nll=metric(m,q),all_logloss=log_loss(f.loc[m,'hit'],q[m],labels=[0,1]),selected=len(x),estimated_hits=x.p.sum(),actual_hits=x.hit.sum(),expected_roi=x.ev.mean(),actual_roi=x.return_multiple.mean(),flat_roi=x.flat_return.mean()))
pd.DataFrame(results).to_csv(out/'formation_evaluation.csv',index=False)
f['calibrated']=outputs[chosen]
f['calibrated_ev']=f.calibrated*f.co
f['raw_ev_band']=pd.cut(f.raw_ev,[0,.75,1,1.2,1.4,1.6,2,3,np.inf],right=False)
f['co_band']=pd.cut(f.co,[0,3,5,10,20,50,100,np.inf],right=False)
for dim in [['raw_ev_band'],['co_band'],['grade','race_type','n']]:
    f.loc[test].groupby(dim,observed=True).agg(candidates=('id','size'),races=('id','nunique'),hits=('hit','sum'),raw_expected=('prob','sum'),calibrated_expected=('calibrated','sum')).reset_index().to_csv(out/('audit_'+'_'.join(dim)+'.csv'),index=False)
json.dump(dict(selected_on_2025_risk_nll=chosen,not_deployed=True,closing_odds_only=True,returns_are_reference_closing_odds_not_verified_official_payout=True,coverage='Actual joined population only; later 2026 full price grid unavailable in readable archive',probability_model='Independent historical baseline; not production CORE weights'),open(out/'decision.json','w'),indent=2,ensure_ascii=False)
print('Done. No production changes.',flush=True)
