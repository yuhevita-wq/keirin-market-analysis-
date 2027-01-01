"""Independent probability calibration, separate market residuals, then selected-formation audit.
All per-race odds & rows remain ephemeral; only aggregates and model parameters are retained.
Threshold 1.4 is inherited from HARUQ; no point caps, no hit-rate optimization.
"""
from pathlib import Path
from collections import Counter
import json,itertools
import numpy as np,pandas as pd
from scipy.optimize import minimize
import lightgbm as lgb
from forms import choose

def soft(v,sizes):
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    mx=np.maximum.reduceat(v,starts)
    e=np.exp(v-np.repeat(mx,sizes));return e/np.repeat(np.add.reduceat(e,starts),sizes)
def matrix(records,priced=True):
    rows=[r for r in records if (r[5] is not None or not priced)]
    sizes=np.array([len(r[4]) for r in rows])
    p=np.concatenate([r[4] for r in rows]).astype(float)
    y=np.zeros(len(p));starts=np.r_[0,np.cumsum(sizes)[:-1]]
    y[starts+np.array([r[6] for r in rows])]=1
    dates=np.array([r[0] for r in rows]);groups=np.repeat(np.arange(len(rows)),sizes)
    o=np.concatenate([r[5] for r in rows]).astype(float) if priced else None
    return rows,sizes,p,y,dates,groups,o
def loss(p,y):
    return float(-np.log(np.maximum(p[y==1],1e-15)).mean())
def riskloss(p,y,market,sizes):
    # NLL controls proper probability scoring; high projected edge receives an explicit
    # one-sided reliability penalty on the selected tail, not a hit frequency target.
    edge=p/np.maximum(market,1e-15)
    risk=edge>=1.3
    extra=max(0.,float((p[risk]-y[risk]).sum()))/len(sizes)
    return loss(p,y)+extra
def fit_temperature(rows):
    _,s,p,y,_,_,_=matrix(rows,False)
    obj=lambda t:loss(soft(np.log(np.maximum(p,1e-15))*t[0],s),y)
    res=minimize(obj,[1.],bounds=[(.15,4.)],method='L-BFGS-B')
    if not res.success:raise RuntimeError('temperature calibration failed')
    return float(res.x[0])
def merc_features(rows,sizes,p,m,o):
    # Price features never enter the independent model. This is a separate correction.
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    pp=np.log(np.maximum(p,1e-15));mm=np.log(np.maximum(m,1e-15))
    entropy=-np.add.reduceat(p*pp,starts);me=-np.add.reduceat(m*mm,starts)
    phase=np.array([next((i for i,t in enumerate(['準決','決勝','予選','特選','選抜','一般','GP','グランプリ']) if t in r[1]),8) for r in rows])
    grades=np.array([{'F2':1,'F1':2,'G3':3,'G2':4,'G1':5,'GP':6}.get(r[2],0) for r in rows])
    return np.c_[pp,mm,pp-mm,np.log(o),np.repeat([r[3] for r in rows],sizes),np.repeat(phase,sizes),np.repeat(grades,sizes),np.repeat(entropy,sizes),np.repeat(me,sizes)].astype(np.float32)
def fit_market(rows,temp,threads,out):
    _,s,p,y,d,g,o=matrix(rows)
    p=soft(np.log(np.maximum(p,1e-15))*temp,s);m=soft(-np.log(o),s)
    f=merc_features(rows,s,p,m,o)
    tr=(d<'2025-01-01');va=(d>='2025-01-01')&(d<'2025-07-01')
    if tr.sum()<1000 or va.sum()<500:raise ValueError('insufficient chronological price calibration')
    ti=tr[g];vi=va[g];ts=s[tr];vs=s[va]
    lp=np.log(np.maximum(p,1e-15));lm=np.log(np.maximum(m,1e-15))
    def opt(x):
        v=soft(x[0]*lp[ti]+x[1]*lm[ti],ts)
        return loss(v,y[ti])+0.002*np.sum(np.square(x))
    b=minimize(opt,[.4,.6],bounds=[(0,4),(0,4)],method='L-BFGS-B').x
    models={'independent':p,'market_only':m,'loglinear':soft(b[0]*lp+b[1]*lm,s)}
    configs={}
    for leaves,rounds in itertools.product([7,15],[60,140]):
        def objective(pred,ds):
            q=soft(pred,ts);return q-y[ti],np.maximum(q*(1-q),1e-6)
        data=lgb.Dataset(f[ti],label=y[ti],init_score=lm[ti],free_raw_data=True)
        model=lgb.train(dict(objective=objective,metric='None',learning_rate=.035,num_leaves=leaves,max_depth=4,min_data_in_leaf=400,lambda_l2=25,max_delta_step=1.5,max_bin=31,force_col_wise=True,num_threads=threads,verbosity=-1,seed=837),data,num_boost_round=rounds)
        name=f'offset_{leaves}_{rounds}'
        models[name]=soft(lm+model.predict(f,raw_score=True,num_threads=threads),s);configs[name]=model
    scores=[dict(model=k,nll=loss(q[vi],y[vi]),risk_loss=riskloss(q[vi],y[vi],m[vi],vs)) for k,q in models.items()]
    best=min(scores,key=lambda x:x['risk_loss'])['model']
    pd.DataFrame(scores).to_csv(out/'probability_model_selection_2025H1.csv',index=False)
    if best in configs:configs[best].save_model(str(out/'market_residual.txt'))
    print('Selected probability calibration',best,scores,flush=True)
    return best,models[best],p,m,s,b

def audit_outcomes(rows,s,p,m,q,out):
    sizes=s;g=np.repeat(np.arange(len(s)),s);dates=np.array([x[0] for x in rows]);_,_,_,y,_,_,o=matrix(rows)
    df=pd.DataFrame(dict(date=dates[g],grade=np.array([x[2] for x in rows])[g],phase=np.array([x[1] for x in rows])[g],n=np.array([x[3] for x in rows])[g],hit=y,p=p,q=q,market=m,odds=o))
    df['price_band']=pd.cut(df.odds,[0,3,5,10,20,50,100,300,1000,np.inf],right=False)
    df['edge_band']=pd.cut(df.q/df.market,[0,.75,1,1.2,1.4,2,3,np.inf],right=False)
    df['prob_band']=pd.cut(df.q,[0,.001,.005,.01,.02,.05,.1,.2,.5,1.01],right=False)
    t=df[df.date>='2026-01-01']
    for cols in [['price_band'],['edge_band'],['prob_band'],['grade','phase','n']]:
        t.groupby(cols,observed=True).agg(outcomes=('hit','size'),observed=('hit','sum'),independent=('p','sum'),calibrated=('q','sum'),market=('market','sum')).reset_index().to_csv(out/('outcome_'+ '_'.join(cols)+'.csv'),index=False)
def lower_ratio(days,field,num,den,seed):
    g=days.groupby('day')[[num,den]].sum().to_numpy(float)
    if len(g)<30 or g[:,1].sum()<8:return None
    rng=np.random.default_rng(seed)
    ss=g[rng.integers(0,len(g),(1500,len(g)))].sum(1)
    return min(1.,max(0.,float(np.quantile(ss[:,0]/np.maximum(ss[:,1],1e-12),.10))))
def factors(cal):
    # Each level is fixed in advance. Back off to a broader group rather than
    # assigning a favorable correction to an unobserved cell.
    levels=[['mode','family','band','co_band'],['mode','family','band'],['mode','family'],['mode']]
    tables=[]; lookup=[]
    for level in levels:
        d={}
        for k,g in cal.groupby(level,observed=True):
            k=k if isinstance(k,tuple) else (k,)
            pr=lower_ratio(g,'day','hit','prob',375)
            er=lower_ratio(g,'day','real','ev',376)
            if pr is None or er is None:continue
            f=min(pr,er)
            d[k]=f;tables.append(dict(level='+'.join(level),key='|'.join(map(str,k)),sample=len(g),days=g.day.nunique(),observed=g.hit.sum(),predicted=g.prob.sum(),expected_return=g.ev.sum(),observed_return=g.real.sum(),prob_factor=pr,return_factor=er,factor=f))
        lookup.append((level,d))
    def apply(r):
        for keys,d in lookup:
            k=tuple(r[x] for x in keys)
            if k in d:return d[k]
        return 0.
    return apply,pd.DataFrame(tables)
def portfolio(df,mode,corrected):
    # Exact disjointness: no duplicate ticket counted or paid twice.
    d=df[df['mode']==mode].copy();v='lower_ev' if corrected else 'ev'
    d=d[d[v]>=1.4].sort_values(['rid',v,'pts','family'],ascending=[True,False,True,True])
    picks=[]
    for rid,g in d.groupby('rid',sort=False):
        used=0
        for row in g.itertuples():
            if used & row.mask:continue
            used|=row.mask;picks.append(row)
    if not picks:return dict(races=0,formations=0,tickets=0,hit_formations=0,mean_expected_roi=None,mean_lower_roi=None,reference_roi=None,stake_units=0)
    x=pd.DataFrame(picks)
    stake=x.pts.sum()
    return dict(races=x.rid.nunique(),formations=len(x),tickets=int(stake),hit_formations=int(x.hit.sum()),mean_expected_roi=float(np.dot(x.ev,x.pts)/stake),mean_lower_roi=float(np.dot(x.lower_ev,x.pts)/stake),reference_roi=float(np.dot(x.real,x.pts)/stake),stake_units=int(stake))
def run(records,out,kind,threads):
    dev=[r for r in records if r[0]<'2025-01-01']
    temp=fit_temperature(dev)
    independent=[]
    for y in [2022,2023,2024,2025,2026]:
        part=[r for r in records if r[0].startswith(str(y))]
        if not part:continue
        _,s,p,lab,_,_,_=matrix(part,False)
        q=soft(np.log(np.maximum(p,1e-15))*temp,s)
        independent.append(dict(year=y,races=len(part),raw_nll=loss(p,lab),temperature_nll=loss(q,lab),temp=temp))
    pd.DataFrame(independent).to_csv(out/'independent_calibration.csv',index=False)
    rows=[r for r in records if r[5] is not None]
    coverage=Counter(r[0][:4] for r in rows)
    print('Complete matched prices',dict(coverage),flush=True)
    status=dict(kind=kind,temperature=temp,price_join=dict(coverage),threshold=1.4,not_deployed=True,retrospective_final_odds_only=True)
    if len(rows)<1000 or any(coverage[y]<500 for y in ['2023','2024','2025','2026']):
        status['status']='PROBABILITY_ONLY_PRICE_SCOPE_BLOCKED'
        json.dump(status,open(out/'decision.json','w'),indent=2);return
    name,q,p,m,s,b=fit_market(rows,temp,threads,out)
    status.update(probability_calibrator=name,loglinear_coefficients=list(map(float,b)))
    audit_outcomes(rows,s,p,m,q,out)
    forms=[];start=0
    for rid,(r,k) in enumerate(zip(rows,s)):
        v=q[start:start+k];start+=k;day,phase,grade,n,_,o,actual,lines=r
        if day<'2025-07-01':continue
        for family,band,mode,ii,z in choose(v,o,n,kind,lines):
            prob=z['prob'];co=z['co'];ev=z[mode];h=int(actual in ii)
            real=h*(float(o[actual])/len(ii) if mode=='flat' else co)
            mask=sum(1<<int(i) for i in ii)
            cb=int(np.searchsorted([3,5,10,20,50,100,300],co,side='right'))
            forms.append((rid,day,phase,grade,n,family,band,mode,len(ii),prob,co,ev,h,real,cb,mask))
        if rid%2000==0:print('Candidate audit',rid,day,len(forms),flush=True)
    df=pd.DataFrame(forms,columns=['rid','day','phase','grade','n','family','band','mode','pts','prob','co','ev','hit','real','co_band','mask'])
    cal=df[(df.day<'2025-10-01')]
    apply,tab=factors(cal);tab.to_csv(out/'selection_calibration.csv',index=False)
    df['factor']=[apply(dict(zip(['mode','family','band','co_band'],r))) for r in df[['mode','family','band','co_band']].itertuples(index=False,name=None)]
    df['lower_ev']=df.factor*df.ev
    # Blind comparison after fitting all correction factors on Jul-Sep 2025.
    results=[]
    for split,d in [('2025Q4_validation',df[(df.day>='2025-10-01')&(df.day<'2026-01-01')]),('2026H1_holdout',df[df.day>='2026-01-01'])]:
        for mode,corrected in itertools.product(['flat','dutch'],[False,True]):
            z=portfolio(d,mode,corrected);results.append(dict(split=split,mode=mode,correction=corrected,**z))
        for dims in [['family','mode'],['family','mode','band','co_band'],['mode','grade','phase','n']]:
            d.groupby(dims,observed=True).agg(formations=('rid','size'),races=('rid','nunique'),hits=('hit','sum'),predicted_hits=('prob','sum'),raw_ev=('ev','mean'),lower_ev=('lower_ev','mean'),reference_roi=('real','mean')).reset_index().to_csv(out/(split+'_forms_'+'_'.join(dims)+'.csv'),index=False)
    ev=pd.DataFrame(results);ev.to_csv(out/'portfolio_evaluation.csv',index=False)
    status['status']='BACKTEST_ONLY_PENDING_ADOPTION'
    status['allocation_selection']='Neither auto-adopted; compare both on validation and untouched-in-this-run 2026H1, require adequate data, positive return, and robust calibration before deployment.'
    status['limits']='Fixed candidate universe; 3-way all arbitrary subsets not exhaustively enumerated, Dutch returns continuous/no rounding, final prices not pre-close observations. Historically analyzed 2026H1 is not a globally untouched dataset.'
    json.dump(status,open(out/'decision.json','w'),indent=2)
    print(ev.to_string(index=False),flush=True)

if __name__=='__main__':
    # A genuine LightGBM custom grouped-offset smoke test, no weights=None bug.
    s=np.full(100,3);p=np.tile([.5,.3,.2],100);y=np.zeros(len(p));y[::3]=1
    x=np.tile([0.,1.,2.],100)[:,None];base=np.log(p)
    def obj(raw,ds):
        q=soft(raw,s);return q-y,np.maximum(q*(1-q),1e-6)
    model=lgb.train(dict(objective=obj,metric='None',min_data_in_leaf=5,verbosity=-1,num_threads=2),lgb.Dataset(x,label=y,init_score=base),num_boost_round=3)
    q=soft(base+model.predict(x,raw_score=True),s)
    assert np.allclose(q.reshape(-1,3).sum(1),1) and q[::3].mean()>.5
    print('Grouped offset LightGBM smoke passed')
