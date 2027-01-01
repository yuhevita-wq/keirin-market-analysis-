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
from strength import features as strength_features,NAMES as STR_NAMES
from itertools import permutations,combinations

A=argparse.ArgumentParser()
A.add_argument('--root',type=Path,default=Path('.'));A.add_argument('--history',type=Path,default=Path('history'))
A.add_argument('--out',type=Path,default=Path('formation-atlas-results'))
A.add_argument('--threads',type=int,default=4)
A.add_argument('--kind',choices=['exacta','trio'],required=True)
A.add_argument('--frozen',type=Path,required=True)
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
d.loc[d.score<=0,'score']=np.nan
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
Z=X[:,:,compact].copy()
ctx=X[:,0,[base.index(k) for k in ['field','track_code','phase_code','grade_code']]]
RATING=strength_features(np.asarray(ids),cars,np.asarray(allrank),meta.date.to_numpy(),ctx[:,1],X[:,:,base.index('line_position')],ctx[:,3],ctx[:,2])
print('CORE pair interaction and dynamic strengths',pair.shape,RATING.shape,flush=True)
del d,ids,allrank,groups,h,lag,hh

# Build features before the model sees any odds or any label from its target date.
from scipy.special import expit
import warnings,gc
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
warnings.filterwarnings('ignore',message='Mean of empty slice')
# Keep lagged card / history features and add fast/slow strength adjusted for actual opponents.
cols=['rating_slow','rating_fast','rating_gap','days_since','last5_top2','last5_rank','last5_surprise','last15_win','last15_second','last15_third','last15_top2','last15_top3','last15_rank','last15_opponent','last15_surprise','last45_top2','last45_rank','prior_grade_top2','prior_grade_top3','prior_phase_win','prior_phase_top3']
Z=np.concatenate([Z,RATING[:,:,[STR_NAMES.index(k) for k in cols]]],axis=2)
# Explicit within-field ranks and differences plus line support and opponent head
# strength using selected features; missing history stays NaN, not lowest rank.
relcols=[2,3,4,5,6,7,13,21,22,23,27,30,32,33,35,37]
linecols=[3,5,7,8,13,21,22,30]
zrel=Z[:,:,relcols];rel=np.empty_like(zrel);rnk=np.empty_like(zrel)
linefeat=[]
for start in range(0,len(Z),1024):
    sl=slice(start,start+1024);z=zrel[sl];valid=cars[sl]>0
    rel[sl]=z-np.nanmean(z,axis=1,keepdims=True)
    q=z[:,:,None,:];other=z[:,None,:,:]
    known=np.isfinite(q)&np.isfinite(other)&valid[:,None,:,None]
    rnk[sl]=np.where(np.isfinite(z),np.sum(known&(other>q),axis=2)/np.maximum(known.sum(2)-1,1),np.nan)
    zz=Z[sl][:,:,linecols];ln=line[sl];pos=Z[sl,:,15]
    kn=np.isfinite(ln[:,:,None])&np.isfinite(ln[:,None,:])&valid[:,:,None]&valid[:,None,:]
    same=kn&(ln[:,:,None]==ln[:,None,:]);own=same&~np.eye(9,dtype=bool)[None];op=kn&~same
    def avg(mask):
        a=np.where(mask[:,:,:,None],zz[:,None,:,:],np.nan);return np.nanmean(a,axis=2)
    head=avg(same&(pos[:,None,:]==1));support=avg(own)
    oth=np.nanmax(np.where((op&(pos[:,None,:]==1))[:,:,:,None],zz[:,None,:,:],np.nan),axis=2)
    v=np.concatenate([head,support,oth,head-oth],axis=2)
    # Include relative roles, line composition and field line competition.
    extra=np.stack([own.sum(2),op.sum(2),(op&(pos[:,None,:]==1)).sum(2)],axis=2).astype(np.float32)
    extra[~np.isfinite(ln)]=np.nan;linefeat.append(np.concatenate([v,extra],axis=2))
LF=np.concatenate(linefeat);del linefeat,RATING,X
# Select compact feature sets for outcome scoring; preserve relative strengths.
R=np.concatenate([Z,rel,rnk,LF],axis=2).astype(np.float32)
# Context includes strength dispersion, line counts, and track/class/stage.
fieldstats=np.nanstd(Z[:,:,[7,21,22,30,33]],axis=1)
linecount=np.array([len(set(l[np.isfinite(l)])) if np.isfinite(l).any() else np.nan for l in line],np.float32)
ctx=np.c_[ctx,fieldstats,linecount]
del LF,rel,rnk,zrel;gc.collect()
print('Rider and interaction feature shapes',Z.shape,R.shape,ctx.shape,flush=True)

def softmax(v,sizes):
    st=np.r_[0,np.cumsum(sizes)[:-1]]
    mx=np.maximum.reduceat(v,st);e=np.exp(v-np.repeat(mx,sizes))
    return e/np.repeat(np.add.reduceat(e,st),sizes)
# Direct outcome features: ordered pairs keep direction; triples are permutation-invariant.
def direct(r,k):
    z=Z[r[:,None],k];l=line[r[:,None],k];rr=R[r[:,None],k]
    # Select contextual differences and line-support features in addition to personal form.
    ix=np.r_[np.arange(0,Z.shape[-1]),np.arange(Z.shape[-1],Z.shape[-1]+32,2),np.arange(Z.shape[-1]+32,R.shape[-1],3)]
    rr=rr[:,:,ix]
    if kind=='exacta':
        a,b=k.T
        same=np.where(np.isfinite(l).all(1),(l[:,0]==l[:,1]).astype(float),np.nan)
        return np.c_[ctx[r],rr[:,0],rr[:,1],z[:,0,relcols]-z[:,1,relcols],same,pair[r,a,b]].astype(np.float32)
    ph=[];same=[]
    for a,b in combinations(range(3),2):
        t=pair[r,k[:,a],k[:,b]].copy()
        t[:,2]=np.abs(t[:,2]-.5);t[:,5]=np.abs(t[:,5]-.5);ph.append(t)
        same.append(np.where(np.isfinite(l[:,a])&np.isfinite(l[:,b]),l[:,a]==l[:,b],np.nan))
    ps=np.stack(ph,1);same=np.stack(same,1)
    # Min/max for most predictive strength fields, mean for other context; compare to full field.
    return np.c_[ctx[r],np.nanmean(rr,1),np.nanmin(z,1),np.nanmax(z,1),
        np.nansum(same,1),np.isfinite(same).sum(1),np.nanmean(ps,1),np.nanmax(ps,1)].astype(np.float32)
def conditional(r,i,prev):
    parts=[ctx[r],R[r,i]]
    for j in prev:
        relation=np.where(np.isfinite(line[r,i])&np.isfinite(line[r,j]),(line[r,i]==line[r,j]).astype(float),np.nan)
        # Both directional historical pair evidence and relative ability.
        parts += [Z[r,j],Z[r,i]-Z[r,j],relation[:,None],pair[r,i,j],pair[r,j,i]]
    return np.hstack(parts).astype(np.float32)
def direct_arrays(indices):
    sizes=np.array([len(outcomes(int(n),kind)) for n in meta.n.to_numpy()[indices]])
    offsets=np.r_[0,np.cumsum(sizes)]
    sample=direct(np.repeat(indices[0],sizes[0]),outcomes(int(meta.n.iloc[indices[0]]),kind))
    feat=np.empty((offsets[-1],sample.shape[1]),np.float32);y=np.zeros(offsets[-1],np.float32)
    for n in range(5,10):
        pos=np.flatnonzero(meta.n.to_numpy()[indices]==n);k=outcomes(n,kind)
        for j in range(0,len(pos),128):
            a=pos[j:j+128];r=indices[a];ri=np.repeat(r,len(k));kk=np.tile(k,(len(r),1));o=(offsets[a,None]+np.arange(len(k))).ravel()
            feat[o]=direct(ri,kk)
            true=labels[r,:2] if kind=='exacta' else np.sort(labels[r,:3],axis=1)
            hit=(k[None]==true[:,None]).all(2);assert (hit.sum(1)==1).all()
            y[o]=hit.ravel()
    return feat,y,sizes
def fitgroup(x,y,sizes,configs):
    def objective(pred,ds):
        p=softmax(pred,sizes);return p-y,np.maximum(p*(1-p),1e-6)
    ds=lgb.Dataset(x,label=y,free_raw_data=True,params={'max_bin':31})
    ds.construct();del x;gc.collect()
    models={}
    for name,leaves,rounds in configs:
        models[name]=lgb.train(dict(objective=objective,metric='None',learning_rate=.04,num_leaves=leaves,max_depth=8,min_data_in_leaf=200,lambda_l2=18,max_bin=31,feature_fraction=.8,verbosity=-1,max_delta_step=1.5,num_threads=args.threads,force_col_wise=True,seed=2027),ds,num_boost_round=rounds)
    return models
def fitdirect(indices):
    return fitgroup(*direct_arrays(indices),[('direct31',31,300),('direct63',63,300)])
def fitcond(indices,stage):
    n=meta.n.to_numpy()[indices];r=np.repeat(indices,n);i=np.concatenate([np.arange(k) for k in n])
    prev=[labels[r,j] for j in range(stage)];keep=np.ones(len(r),bool)
    for j in prev:keep&=i!=j
    r=r[keep];i=i[keep];prev=[v[keep] for v in prev]
    y=(i==labels[r,stage]).astype(np.float32);s=n-stage
    assert len(y)==sum(s) and y.sum()==len(indices)
    return fitgroup(conditional(r,i,prev),y,s,[('seq',31,280)])['seq']
def inf(indices,dm,sm):
    for n in range(5,10):
        rr=indices[meta.n.to_numpy()[indices]==n];key=outcomes(n,kind)
        seq=[np.array(list(permutations(range(n),j)),np.int8) for j in range(1,len(sm)+1)]
        if kind=='trio':
            t=seq[2];ix={tuple(k):i for i,k in enumerate(key)}
            permindex=np.array([ix[tuple(sorted(k))] for k in t])
        for st in range(0,len(rr),128):
            r=rr[st:st+128];ri=np.repeat(r,len(key));kk=np.tile(key,(len(r),1))
            feat=direct(ri,kk);pred={}
            for nm,m in dm.items():
                for rounds in [120,300]:
                    p=softmax(m.predict(feat,raw_score=True,num_iteration=rounds,num_threads=args.threads),np.full(len(r),len(key))).reshape(len(r),-1)
                    pred[f'{nm}_{rounds}']=p
            ps=[]
            for stage,m in enumerate(sm):
                k=seq[stage];ri=np.repeat(r,len(k));kk=np.tile(k,(len(r),1))
                v=m.predict(conditional(ri,kk[:,-1],[kk[:,j] for j in range(stage)]),raw_score=True,num_threads=args.threads)
                ps.append(softmax(v,np.full(len(v)//(n-stage),n-stage)).reshape(len(r),-1))
            if kind=='exacta':p=ps[0][:,key[:,0]]*ps[1]
            else:
                pairs={tuple(k):i for i,k in enumerate(seq[1])}
                order=ps[0][:,t[:,0]]*ps[1][:,[pairs[tuple(k[:2])] for k in t]]*ps[2]
                p=np.zeros((len(r),len(key)))
                for j,k in enumerate(permindex):p[:,k]+=order[:,j]
            pred['sequential']=p
            assert all(np.isfinite(v).all() and np.allclose(v.sum(1),1,atol=1e-6) for v in pred.values())
            for j,rid in enumerate(r):yield rid,{nm:v[j].astype(np.float32) for nm,v in pred.items()}
# 2021 initial training, 2022–2024 strictly forward OOF for ensemble & calibration,
# 2025 H1 selects the predictor based ONLY on actual outcome probability accuracy.
records=[];diag=[]
for year in range(2022,2027):
    past=np.flatnonzero(meta.year.to_numpy()<year);test=np.flatnonzero(meta.year.to_numpy()==year)
    if not len(past) or not len(test):continue
    print('Independent model fit',kind,year,len(past),len(test),flush=True)
    dm=fitdirect(past);print('Direct fit complete',year,flush=True)
    sm=[fitcond(past,j) for j in range(2 if kind=='exacta' else 3)]
    for nm,m in dm.items():m.save_model(str(out/f'{nm}_{year}.txt'))
    for j,m in enumerate(sm):m.save_model(str(out/f'seq_{j+1}_{year}.txt'))
    nll=Counter()
    for r,p in inf(test,dm,sm):
        n=int(meta.n.iloc[r]);k=outcomes(n,kind);truth=labels[r,:2] if kind=='exacta' else np.sort(labels[r,:3])
        hit=int(np.flatnonzero((k==truth).all(1))[0])
        for name,v in p.items():nll[name]+=-np.log(max(float(v[hit]),1e-15))
        records.append(dict(id=meta.race_id.iloc[r],day=meta.date.iloc[r],grade=meta.grade.iloc[r],phase=meta.race_type.iloc[r],n=n,cars=tuple(map(int,cars[r,:n])),finish=tuple(map(int,cars[r,labels[r]])),hit=hit,line=line[r,:n].copy(),p=p))
    for m,v in nll.items():diag.append(dict(year=year,model=m,training=len(past),races=len(test),nll=v/len(test)))
    pd.DataFrame(diag).to_csv(out/'independent_oof.csv',index=False)
    print('Independent OOF',year,{m:v/len(test) for m,v in nll.items()},flush=True)
    del dm,sm;gc.collect()
# Price access is not allowed until independent predictor is fully frozen.
del Z,R,pair,ctx;gc.collect()
from independent_audit import fit_independent
import pickle,hashlib,os
assert not os.environ.get('KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM'), 'market access must not be passed to training'
frozen=fit_independent(records,out,kind)
args.frozen.parent.mkdir(parents=True,exist_ok=True)
with gzip.open(args.frozen,'wb',compresslevel=3) as f:pickle.dump((frozen,records),f,protocol=pickle.HIGHEST_PROTOCOL)
os.chmod(args.frozen,0o600)
sha=hashlib.sha256(args.frozen.read_bytes()).hexdigest()
(out/'frozen_predictions_sha256.txt').write_text(sha+'\n')
print('ODDS-FREE TRAINING COMPLETE; frozen predictions checksum',sha,flush=True)
