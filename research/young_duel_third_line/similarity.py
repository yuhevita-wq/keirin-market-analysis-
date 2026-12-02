"""V2: test similarity independently of measured strength, not claim causality."""
import json, math, collections
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
import joblib
import train as v1

OUT=Path('artifacts/young_similarity_third_line')
OUT.mkdir(parents=True,exist_ok=True)
RNG=np.random.default_rng(20261202)
STRENGTH=['score','win_rate','top2_rate','top3_rate']
TACTICS=['b_count_per_start','s_count_per_start','nige_count_per_start','makuri_count_per_start','sashi_count_per_start','mark_count_per_start']
METHODS=['nige_count','makuri_count','sashi_count','mark_count']
GROUPS=['different_strength_different_style','similar_strength_different_style','different_strength_similar_style','similar_strength_similar_style']
def mean(v):
    v=np.array(v,dtype=float); return float(np.mean(v)) if np.all(np.isfinite(v)) else np.nan
def method(x):
    a=np.array([x[k] for k in METHODS],float)
    return a/a.sum() if np.all(np.isfinite(a)) and np.all(a>=0) and a.sum()>0 else np.full(4,np.nan)
def vec(r):
    a,b,c=[v1.rider(r,l[0]) for l in r['lines']]
    x={}; strength={}; tactic={}
    for k in ['age','term','start_count']+STRENGTH+TACTICS:
        x['pair_mean_'+k]=mean([a[k],b[k]])
        x['third_'+k]=c[k]
    for k in STRENGTH:strength['strength_gap_'+k]=abs(a[k]-b[k])
    for k in TACTICS:tactic['tactic_gap_'+k]=abs(a[k]-b[k])
    am,bm,cm=map(method,(a,b,c))
    for i,k in enumerate(METHODS):
        x['pair_method_mean_'+k]=mean([am[i],bm[i]])
        x['third_method_'+k]=cm[i]
        tactic['method_gap_'+k]=abs(am[i]-bm[i])
        tactic['method_overlap_'+k]=min(am[i],bm[i]) if np.isfinite(am[i]+bm[i]) else np.nan
    tactic['method_total_variation']=float(np.abs(am-bm).sum()/2)
    tactic['b_overlap']=min(a['b_count_per_start'],b['b_count_per_start'])
    tactic['b_product']=a['b_count_per_start']*b['b_count_per_start']
    tactic['escape_overlap']=min(am[0],bm[0]) if np.isfinite(am[0]+bm[0]) else np.nan
    x['pair_age_max']=max(a['age'],b['age'])
    x['pair_age_gap']=abs(a['age']-b['age'])
    x['pair_term_gap']=abs(a['term']-b['term'])
    x['third_size']=len(r['lines'][2]); x['pair_size_min']=min(map(len,r['lines'][:2]));x['pair_size_max']=max(map(len,r['lines'][:2]))
    x['cars']=len(r['riders']);x['day']=int(r['id'][10:12]);x['race_no']=int(r['id'][-2:])
    # Symmetric control: line followers' absolute/relative strength, not individual A/B gaps.
    for pos in (1,2,3):
        for k in STRENGTH+['age','style_escape','style_both']:
            q=[v1.rider(r,l[pos])[k] for l in r['lines'][:2] if len(l)>pos]
            x[f'pair_follower{pos}_{k}']=mean(q) if q else np.nan
            x[f'third_follower{pos}_{k}']=v1.rider(r,r['lines'][2][pos])[k] if len(r['lines'][2])>pos else np.nan
    for i in range(1,100):x[f'track_{i}']=int(int(r['id'][:2])==i)
    for k,p in [('challenge','チャレンジ'),('final','決勝'),('semi','準決'),('qual','予選'),('special','特選')]:x[k]=int(p in r['type'])
    for k,p in [('sclass','S'),('aclass','A')]:x[k]=int(p in r['class'].upper())
    return x,strength,tactic
def fit(x,y):
    if len(np.unique(y))<2:raise ValueError('constant labels')
    return HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=40,learning_rate=.06,l2_regularization=3,random_state=7).fit(x,y)
def metric(y,p):
    if len(y)==0:return {}
    d=v1.scores(y,p);d['logloss']=float(log_loss(y,p,labels=[0,1]));return d
def group_labels(ds,dt,cut_s,cut_t):
    return (ds<=cut_s).astype(int)+2*(dt<=cut_t).astype(int)
def n_eff(w):
    return float(w.sum()**2/np.dot(w,w)) if np.dot(w,w)>0 else 0.
def shapes(r):
    o=r['order']; m=r['map']; ls=[m[n][0] for n in o]; p=[m[n][1] for n in o]
    youth=[l[0] for l in r['lines'][:2]]
    return {'third_head_wins':int(ls[0]==2 and p[0]==0),'third_second_wins':int(ls[0]==2 and p[0]==1),
        'third_one_two':int(ls[:2]==[2,2]),'third_sweep':int(ls==[2,2,2]),
        'young_one_top3':int(sum(n in o for n in youth)==1),'young_both_top3':int(all(n in o for n in youth)),
        'young_neither_top3':int(not any(n in o for n in youth)),
        'young_follower_top3':int(any(i<2 and j>0 for i,j in zip(ls,p))),
        'third_1_and_youth_both_out':int(ls[0]==2 and not any(n in o for n in youth))}
def adjusted(d,prop,group,y,baseline,ids):
    # Generalized overlap weights: target common overlap across all four groups.
    valid=np.all(prop>=.025,axis=1); p=prop[valid]; g=group[valid]; y=y[valid]; base=baseline[valid]; ids=np.asarray(ids)[valid]
    if not len(y):return {'overlap_n':0,'groups':{}}
    h=1/(1/p).sum(axis=1); w=h/p[np.arange(len(g)),g]
    gr={}; arr=np.zeros((4,3))
    for j in range(4):
        ix=g==j; ww=w[ix]
        if not ix.any():continue
        gr[GROUPS[j]]={'n':int(ix.sum()),'effective_n':n_eff(ww),'raw_rate':float(y[ix].mean()),'adjusted_rate':float(np.average(y[ix],weights=ww)),'baseline_expected':float(np.average(base[ix],weights=ww)),'residual':float(np.average(y[ix]-base[ix],weights=ww))}
    # Cluster bootstrap by meeting key, not independent race resampling.
    _,cluster=np.unique(ids,return_inverse=True); M=cluster.max()+1
    numer=np.zeros((M,4));denom=np.zeros((M,4))
    np.add.at(numer,(cluster,g),w*y);np.add.at(denom,(cluster,g),w)
    contrasts=[]
    for _ in range(400):
        draw=RNG.integers(M,size=M); n=numer[draw].sum(0); den=denom[draw].sum(0)
        if (den>0).all():
            v=n/den;contrasts.append([v[3]-v[0],v[3]-v[1],v[3]-v[2],v[3]-v[2]-v[1]+v[0]])
    names=['both_vs_neither','both_vs_strength_only','both_vs_tactics_only','interaction_difference_in_differences']
    ci={}
    if len(gr)==4:
        rates=[gr[k]['adjusted_rate'] for k in GROUPS]
        vals=[rates[3]-rates[0],rates[3]-rates[1],rates[3]-rates[2],rates[3]-rates[2]-rates[1]+rates[0]]
        for j,k in enumerate(names):
            ci[k]={'difference':float(vals[j]),'cluster_bootstrap_95ci':np.quantile(np.array(contrasts)[:,j],[.025,.975]).tolist() if contrasts else None}
    # Weighted standardized differences for observable covariate balance.
    balance={}
    for k in ['pair_mean_score','third_score','pair_mean_win_rate','third_win_rate','pair_mean_b_count_per_start','third_b_count_per_start','pair_age_max','third_age','third_size','pair_size_max']:
        a=d[k].to_numpy()[valid]; means=[]
        for j in range(4):
            ix=(g==j)&np.isfinite(a)
            means.append(float(np.average(a[ix],weights=w[ix])) if ix.any() else None)
        sd=np.nanstd(a)
        balance[k]={'weighted_means':means,'max_standardized_gap':float((max(means)-min(means))/sd) if all(v is not None for v in means) and sd>0 else None}
    return {'overlap_n':int(valid.sum()),'before_overlap_n':len(valid),'groups':gr,'contrasts':ci,'balance':balance}
def main():
    races=v1.load(); n0=len(races)
    bs=[]; ss=[]; ts=[]; rs=[]
    for r in races:
        b,s,t=vec(r)
        # Restrict study to valid similarity measures, no zero-as-missing.
        if not all(np.isfinite(list(s.values())+list(t.values()))):continue
        bs.append(b);ss.append(s);ts.append(t);rs.append(r)
    B=pd.DataFrame(bs);S=pd.DataFrame(ss);T=pd.DataFrame(ts)
    y=np.array([r['win'] for r in rs]); splits=np.array([v1.split(r) for r in rs]); age=B['pair_age_max'].to_numpy()
    ids=[r['id'] for r in rs]; train=splits=='train'
    # Define scale and cuts using training only. Primary youth domain <=28, alternatives prespecified.
    ref=train&(age<=28)
    if ref.sum()<100:raise RuntimeError('insufficient young training records')
    scale=S[ref].quantile(.75)-S[ref].quantile(.25); scale=scale.mask(scale<=0,1)
    ds=(S/scale).mean(axis=1).to_numpy()
    tcols=['tactic_gap_b_count_per_start','tactic_gap_s_count_per_start','method_total_variation']
    tscale=T.loc[ref,tcols].quantile(.75)-T.loc[ref,tcols].quantile(.25);tscale=tscale.mask(tscale<=0,1)
    dt=(T[tcols]/tscale).mean(axis=1).to_numpy()
    cut_s=float(np.median(ds[ref]));cut_t=float(np.median(dt[ref]))
    g=group_labels(ds,dt,cut_s,cut_t)
    S=S.assign(strength_distance=ds);T=T.assign(tactics_distance=dt)
    T['both_high_b_and_similar']=T['b_overlap']/(1+dt)
    I=pd.DataFrame({'similarity_product':1/((1+ds)*(1+dt)),'similarity_group':g,'similarity_x_b_overlap':T['b_overlap'].to_numpy()/((1+ds)*(1+dt))})
    datasets={'controls':B,'strength':pd.concat([B,S],axis=1),'tactics':pd.concat([B,T],axis=1),'joint':pd.concat([B,S,T,I],axis=1)}
    report={'scope':'third is remaining line after two youngest heads, all 3-line races; primary youth <=28 is provisional','source_races':n0,'complete_similarity_races':len(rs),'audit':dict(v1.audit),'thresholds':{'strength_scale':scale.to_dict(),'tactics_scale':tscale.to_dict(),'strength_cut':cut_s,'tactics_cut':cut_t,'training_reference_n':int(ref.sum())},'models':{},'strata':{},'conditional_shapes':{},'limitations':['Associations only, not proof of simultaneous duel or causation.','Prior test period already observed; this is exploratory replication, not virgin test.','Historical capture time and odds not independently audited; no return evaluation.','Age cutoffs provisional; excluded incomplete tactical histories.','Overlap adjustment requires balance and does not control unmeasured differences.']}
    models={};pred={}
    for k,X in datasets.items():
        m=fit(X.loc[train],y[train]);models[k]=m;pred[k]=m.predict_proba(X)[:,1];report['models'][k]={}
        for s in ('train','validation','test'):
            for lim in (25,28,30,100):
                ix=(splits==s)&(age<=lim)
                report['models'][k][f'{s}_age{lim}']=metric(y[ix],pred[k][ix])
    # Overlap propensity fit in <=28 training, no outcome feature.
    pm=fit(B.loc[ref],g[ref]); assert list(pm.classes_)==list(range(4))
    report['strata']['primary_age28']={}
    for s in ('train','validation','test'):
        ix=(splits==s)&(age<=28)
        p=pm.predict_proba(B.loc[ix])
        report['strata']['primary_age28'][s]=adjusted(B.loc[ix],p,g[ix],y[ix],pred['controls'][ix], [r['id'][:10] for r,i in zip(rs,ix) if i])
    # Unadjusted age-stratified frequencies and results after third wins.
    sh=[shapes(r) for r in rs]; sh=pd.DataFrame(sh)
    for s in ('train','validation','test'):
        report['conditional_shapes'][s]={}
        for lim in (25,28,30,100):
            age_ix=(splits==s)&(age<=lim)
            for j,key in enumerate(GROUPS):
                ix=age_ix&(g==j); win=ix&(y==1)
                n=int(ix.sum());nw=int(win.sum())
                counts=dict(collections.Counter(v1.shape(r,r['order']) for r,i in zip(rs,win) if i))
                report['conditional_shapes'][s][f'age{lim}_{key}']={'n':n,'third_wins':nw,'third_win_rate':nw/n if n else None,'shape_counts':counts,'conditional_counts':{k:int(sh.loc[win,k].sum()) for k in sh.columns},'accident_wins':sum(r['accident'] for r,i in zip(rs,win) if i)}
    # Learn conditional finish morphology, compare control-only and interaction model.
    report['shape_models']={};shape_models={}
    for label in ('third_head_wins','third_one_two','young_one_top3','young_both_top3','young_neither_top3','young_follower_top3'):
        yy=sh[label].to_numpy(); tr=train&(y==1)
        if len(np.unique(yy[tr]))<2:continue
        report['shape_models'][label]={};shape_models[label]={}
        for k in ('controls','joint'):
            X=datasets[k];m=fit(X.loc[tr],yy[tr]);shape_models[label][k]=m
            report['shape_models'][label][k]={}
            for s in ('validation','test'):
                for lim in (28,100):
                    ix=(splits==s)&(y==1)&(age<=lim)
                    if ix.any():report['shape_models'][label][k][f'{s}_age{lim}']=metric(yy[ix],m.predict_proba(X.loc[ix])[:,1])
    # Preserve race-level probabilities, no threshold selected on test.
    pd.DataFrame({'race_id':ids,'split':splits,'age_max':age,'strength_distance':ds,'tactics_distance':dt,'group':g,'third_win':y,**{k:v for k,v in pred.items()}}).to_csv(OUT/'race_predictions.csv',index=False)
    joblib.dump({'models':models,'propensity':pm,'shape_models':shape_models,'columns':{k:list(v.columns) for k,v in datasets.items()},'thresholds':report['thresholds']},OUT/'models.joblib')
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    compact={'complete_similarity_races':len(rs),'models':{k:{s:v for s,v in x.items() if s in ('validation_age28','test_age28','test_age100')} for k,x in report['models'].items()},'strata':report['strata'],'test_shapes':{k:v for k,v in report['conditional_shapes']['test'].items() if k.startswith('age28_')}}
    print(json.dumps(compact,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
