"""Two distinct categorical outcome models, no closing odds in predictive features."""
from pathlib import Path
from collections import Counter
import argparse,gzip,itertools,json,math,unicodedata
import numpy as np,pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss,brier_score_loss
from import_atlas import load,CARD
from interaction import pair_history,static
from forms import outcomes
from prices import Prices

A=argparse.ArgumentParser()
A.add_argument('--root',type=Path,default=Path('.'));A.add_argument('--history',type=Path,default=Path('history'))
A.add_argument('--out',type=Path,default=Path('formation-atlas-results'))
A.add_argument('--threads',type=int,default=4)
A.add_argument('--kind',choices=['exacta','trio'],required=True)
args=A.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
audit=Counter()
d=load(args.root,args.history,out)
kind=args.kind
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
# Card values are historical captures, so never use the same-day card statistics.
# Only lagged cards earlier than the race date provide numerical form features.
for c in CARD:d[c]=pd.to_numeric(d[c],errors='coerce')
lag=d[d.identity!=''].sort_values(['identity','date','race_id']).groupby(['identity','date'])[CARD].last().reset_index()
lag=lag.sort_values(['identity','date'])
for c in CARD:
    lag['lag_'+c]=lag.groupby('identity')[c].transform(lambda v:v.ffill().shift(1))
d=d.merge(lag[['identity','date']+['lag_'+c for c in CARD]],on=['identity','date'],how='left',validate='many_to_one')
# Prior ability conditioned on bank and role, not current finishing result.
for label,group in [('bank',['identity','track']),('role',['identity','line_position'])]:
    hh=d[(d.identity!='')].groupby(group+['date'],dropna=False).agg(n=('win','size'),w=('win','sum'),t=('top3','sum')).reset_index().sort_values(group+['date'])
    for c in ['n','w','t']:hh['p'+c]=hh.groupby(group,dropna=False)[c].cumsum()-hh[c]
    hh[label+'_prior_n']=hh.pn
    hh[label+'_prior_win']=hh.pw/hh.pn.replace(0,np.nan)
    hh[label+'_prior_top3']=hh.pt/hh.pn.replace(0,np.nan)
    d=d.merge(hh[group+['date',label+'_prior_n',label+'_prior_win',label+'_prior_top3']],on=group+['date'],how='left',validate='many_to_one')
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
base += ['lag_'+c for c in CARD]+[k+'_'+j for k in ['bank','role'] for j in ['prior_n','prior_win','prior_top3']]
for c in ['prior_wins_rate','recent_wins_rate','prior_top3s_rate','recent_top3s_rate','prior_rank_sum_rate','class_code','line_size']:
    d[c+'_rel']=d[c]-d.groupby('race_id')[c].transform('mean')
    base.append(c+'_rel')
d=d.sort_values(['date','race_id','car_no']).reset_index(drop=True)
# Store padded race tensors. Race IDs aren't predictive inputs.
d['identity_id']=pd.factorize(d.identity)[0]+1
d.loc[d.identity=='','identity_id']=0
groups=d.groupby('race_id',sort=False);meta=[];X=[];line=[];cars=[];labels=[];ids=[];allrank=[]
for rid,g in groups:
    n=len(g);a=np.full((9,len(base)),np.nan,np.float32);a[:n]=g[base].to_numpy(np.float32)
    l=np.full(9,np.nan,np.float32);l[:n]=g.line_id_num.to_numpy(np.float32)
    ca=np.zeros(9,np.int8);ca[:n]=g.car_no.to_numpy(np.int8)
    ys=[int(np.flatnonzero(g.finish.to_numpy()==i)[0]) for i in [1,2,3]]
    meta.append((rid,g.date.iloc[0].strftime('%Y-%m-%d'),str(g.race_type.iloc[0]),str(g.meeting_grade.iloc[0]),n))
    ii=np.zeros(9,np.int32);ii[:n]=g.identity_id.to_numpy(np.int32)
    rr=np.full(9,np.nan,np.float32);rr[:n]=g.finish.to_numpy(np.float32)
    X.append(a);line.append(l);cars.append(ca);labels.append(ys);ids.append(ii);allrank.append(rr)
X=np.asarray(X);line=np.asarray(line);cars=np.asarray(cars);labels=np.asarray(labels)
meta=pd.DataFrame(meta,columns=['race_id','date','race_type','grade','n'])
meta['year']=meta.date.str[:4].astype(int)
meta.groupby('year').size().rename('eligible_races').to_csv(out/'race_population.csv')
json.dump(dict(audit),open(out/'input_audit.json','w'),indent=2,ensure_ascii=False)
print('Eligible population:',meta.groupby('year').size().to_dict(),flush=True)
# Use CORE's relational feature families, with original race histories reconstructed
# chronologically instead of using future-trained v1.1 weights in old years.
pair=pair_history(np.asarray(ids),line,np.asarray(allrank),meta.date.to_numpy(),cars)
sel=[base.index(k) for k in ['class_code','prior_wins_rate','recent_wins_rate','prior_top3s_rate','recent_top3s_rate','prior_rank_sum_rate','lag_score','lag_b_count','lag_nige_count','lag_makuri_count','lag_sashi_count','lag_mark_count']]
compact=[base.index(k) for k in ['prior_runs','recent_runs','prior_wins_rate','recent_wins_rate','prior_top3s_rate','recent_top3s_rate','prior_rank_sum_rate','lag_score','lag_b_count','lag_nige_count','lag_makuri_count','lag_sashi_count','lag_mark_count','class_code','style_code','line_position','line_size','bank_prior_win','bank_prior_top3','role_prior_win','role_prior_top3']]
Z=X[:,:,compact]
ctx=X[:,0,[base.index(k) for k in ['field','track_code','phase_code','grade_code']]]
print('CORE pair interaction shape',pair.shape,flush=True)
del d,ids,allrank,groups

# Fixed-size per outcome feature design. Directed pair and symmetric unordered trio
# are separately trained; trio is NOT a sum of six estimated trifecta probabilities.
from scipy.special import logsumexp
import warnings
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
warnings.filterwarnings('ignore',message='Mean of empty slice')
def design(r,k):
    z=Z[r[:,None],k];ln=line[r[:,None],k]
    same=np.isfinite(ln[:,:,None])&np.isfinite(ln[:,None,:])
    eq=np.where(same,(ln[:,:,None]==ln[:,None,:]).astype(np.float32),np.nan)
    # Each rider's own-line support and other head relative strength from prior card/history.
    field=Z[r];fl=line[r];valid=cars[r]>0
    def stats(kj):
        l=line[r,kj];known=np.isfinite(l[:,None])&np.isfinite(fl)&valid
        ow=known&(l[:,None]==fl);ow[np.arange(len(r)),kj]=False
        other=known&(l[:,None]!=fl)
        # Opponent lead score and same-line support, independent of current outcome.
        cols=[3,5,7,8,13]
        fv=field[:,:,cols]
        own=np.nanmean(np.where(ow[:,:,None],fv,np.nan),axis=1)
        opp=np.nanmax(np.where((other&(field[:,:,15]==1))[:,:,None],fv,np.nan),axis=1)
        return np.c_[own,opp,own-opp]
    c=[stats(k[:,j]) for j in range(k.shape[1])]
    if kind=='exacta':
        a,b=k.T;ph=pair[r,a,b]
        v=np.c_[ctx[r],z[:,0],z[:,1],z[:,0]-z[:,1],c[0],c[1],eq[:,0,1],ph]
    else:
        cc=np.stack(c,axis=1);ps=[]
        for a,b in combinations(range(3),2):
            x=pair[r,k[:,a],k[:,b]].copy()
            x[:,2]=np.abs(x[:,2]-.5);x[:,5]=np.abs(x[:,5]-.5)
            ps.append(x)
        ph=np.stack(ps,1)
        v=np.c_[ctx[r],np.nanmean(z,1),np.nanmin(z,1),np.nanmax(z,1),np.nanmean(cc,1),
                np.nansum(eq[:,[0,0,1],[1,2,2]],axis=1),np.isfinite(eq[:,[0,0,1],[1,2,2]]).sum(1),
                np.nanmean(ph,1),np.nanmax(ph,1)]
    return v.astype(np.float32)

from itertools import combinations
def softmax(v,sizes):
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    mx=np.maximum.reduceat(v,starts);e=np.exp(v-np.repeat(mx,sizes))
    return e/np.repeat(np.add.reduceat(e,starts),sizes)
def arrays(indices):
    sizes=np.array([len(outcomes(int(meta.n.iloc[r]),kind)) for r in indices],int)
    offsets=np.r_[0,np.cumsum(sizes)]
    first=indices[:1];sample=design(np.repeat(first,sizes[0]),outcomes(int(meta.n.iloc[first[0]]),kind))
    feat=np.empty((offsets[-1],sample.shape[1]),np.float32);y=np.zeros(offsets[-1],np.float32)
    for n in range(5,10):
        pos=np.flatnonzero(meta.n.to_numpy()[indices]==n);k=outcomes(n,kind)
        for j in range(0,len(pos),128):
            a=pos[j:j+128];r=indices[a];ri=np.repeat(r,len(k));kk=np.tile(k,(len(r),1))
            o=(offsets[a,None]+np.arange(len(k))).ravel()
            feat[o]=design(ri,kk)
            true=labels[r,:2] if kind=='exacta' else np.sort(labels[r,:3],axis=1)
            hit=np.all(k[None]==true[:,None],2)
            assert (hit.sum(1)==1).all()
            y[o]=hit.ravel()
    return feat,y,sizes
def fit(indices,leaves=15,rounds=160):
    x,y,sizes=arrays(indices)
    def objective(pred,ds):
        p=softmax(pred,sizes)
        return p-y,np.maximum(p*(1-p),1e-5)
    ds=lgb.Dataset(x,label=y,free_raw_data=True)
    return lgb.train(dict(objective=objective,metric='None',learning_rate=.05,num_leaves=leaves,max_depth=6,min_data_in_leaf=250,lambda_l2=20,max_bin=31,feature_fraction=.8,verbosity=-1,max_delta_step=2,num_threads=args.threads,force_col_wise=True,seed=2027),ds,num_boost_round=rounds)
def infer(indices,model):
    for n in range(5,10):
        rr=indices[meta.n.to_numpy()[indices]==n];k=outcomes(n,kind)
        for i in range(0,len(rr),256):
            r=rr[i:i+256];ri=np.repeat(r,len(k));kk=np.tile(k,(len(r),1))
            q=softmax(model.predict(design(ri,kk),raw_score=True,num_threads=args.threads),np.full(len(r),len(k)))
            assert np.isfinite(q).all() and np.allclose(q.reshape(len(r),-1).sum(1),1)
            for j,p in zip(r,q.reshape(len(r),-1)):yield j,p
# Record each year's genuinely earlier-year-trained probability distribution.
records=[];audits=[];src=Prices(args.root,kind)
try:
 for year in range(2022,2027):
    past=np.flatnonzero(meta.year.to_numpy()<year);test=np.flatnonzero(meta.year.to_numpy()==year)
    if not len(past) or not len(test):continue
    print('FIT',kind,year,len(past),len(test),flush=True)
    model=fit(past);model.save_model(str(out/f'{kind}-oof-{year}.txt'))
    want={meta.race_id.iloc[r]:(meta.date.iloc[r],tuple(map(int,cars[r,:int(meta.n.iloc[r])])),tuple(map(int,cars[r,labels[r]]))) for r in test if meta.date.iloc[r]<='2026-06-30'}
    books=src.load(year,want);print('PRICE JOIN',year,len(books),flush=True)
    nll=[];nll_price=[];part=[]
    for r,p in infer(test,model):
        n=int(meta.n.iloc[r]);k=outcomes(n,kind)
        actual=labels[r,:2] if kind=='exacta' else np.sort(labels[r,:3])
        hit=int(np.flatnonzero((k==actual).all(1))[0]);nll.append(-np.log(max(float(p[hit]),1e-15)))
        rid=meta.race_id.iloc[r]
        # Keep probabilities independently of whether odds exist; private matched books in RAM only.
        if meta.date.iloc[r]<='2026-06-30':
            if rid in books:nll_price.append(nll[-1])
            part.append((meta.date.iloc[r],str(meta.race_type.iloc[r]),str(meta.grade.iloc[r]),n,p.astype(np.float32),books.get(rid),hit,line[r,:n].copy()))
    records.extend(part)
    audits.append(dict(year=year,training_races=len(past),oof_races=len(test),with_complete_prices=len(books),nll=float(np.mean(nll)),joined_nll=float(np.mean(nll_price)) if nll_price else None))
    pd.DataFrame(audits).to_csv(out/'yearly_probability_audit.csv',index=False)
    print(audits[-1],flush=True)
finally:
 src.close()
 json.dump(dict(src.audit),open(out/'price_audit.json','w'),indent=2)
# Final odds are separate: only historical analysis; no live or automatic purchase.
from audit import run
run(records,out,kind,args.threads)
