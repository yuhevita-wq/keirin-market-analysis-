"""Chronological price-anchored residual calibration and separate post-selection correction.
Optimizes probability calibration, NOT hit rate or realized ROI. Market is a price anchor,
not the independent CORE prediction. Closing odds are retrospective only.
"""
from pathlib import Path
import pandas as pd,numpy as np,lightgbm as lgb,json
from scipy.special import expit,logit
from sklearn.metrics import log_loss
from collections import defaultdict
EPS=1e-12
def clip(p):return np.clip(np.asarray(p,dtype=np.float64),EPS,1-EPS)
def anchored_fit(f,features,mask,p0,weight,leaves,rounds,threads):
    X=f.loc[mask,features]
    y=f.loc[mask,'hit'].to_numpy(float)
    w=np.asarray(weight,dtype=float)[mask]
    init=logit(clip(p0[mask]))
    data=lgb.Dataset(X,label=y,weight=w,init_score=init)
    def obj(pred,ds):
        p=expit(pred);w=ds.get_weight()
        return (p-ds.get_label())*w,np.maximum(p*(1-p),1e-12)*w
    m=lgb.train(dict(objective=obj,metric='None',learning_rate=.025,num_leaves=leaves,max_depth=5,min_data_in_leaf=150,lambda_l2=12,max_delta_step=1.5,feature_fraction=.85,max_bin=63,verbosity=-1,num_threads=threads,force_col_wise=True,seed=2027),data,num_boost_round=rounds)
    # The training init_score is not part of model.predict; add the same offset.
    q=expit(logit(clip(p0))+m.predict(f[features],raw_score=True,num_threads=threads))
    assert np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
    return m,q
def risk_loss(f,q,mask,risk=None):
    ix=np.asarray(mask,bool).copy()
    if risk is not None:ix&=risk
    if not ix.any():return float('inf')
    p=clip(q[ix]);y=f.loc[ix,'hit'].to_numpy(float)
    # Probability NLL plus an explicit one-sided reliability error, not return optimization.
    nll=log_loss(y,p,labels=[0,1]);over=max(0.,p.sum()-y.sum())/max(1.,len(y))
    return float(nll+over)
def chosen_candidate(f,q,ix):
    x=f.loc[ix,['id','date','year','co','hit','return_multiple','flat_return','pts','n','grade','race_type','prob','market','raw_ev','raw_rank','formation']].copy()
    x['p1']=q[ix];x['ev1']=x.p1*x.co
    # Candidate selection is fixed BEFORE the post-selection model. No reranking
    # after the correction: that would create another winner's curse.
    return x.sort_values(['ev1','pts','id'],ascending=[False,True,True]).drop_duplicates('id').reset_index(drop=True)
def report(x,q,name,split):
    y=x.copy();y['p']=q;y['ev']=y.p*y.co
    y=y[y.ev>=1.4]
    return dict(method=name,split=split,count=len(y),hits=int(y.hit.sum()),pred_hits=float(y.p.sum()),expected_roi=float(y.ev.mean()),reference_roi=float(y.return_multiple.mean()),flat_reference_roi=float(y.flat_return.mean()),mean_points=float(y.pts.mean()),median_co=float(y.co.median()),mean_co=float(y.co.mean()))
def lower_ratios(s,seed=2027):
    # Use held-out days only. A fixed day-block quantile penalizes overconfidence
    # when evidence is poor; no arbitrary odds ceiling or hit-rate target.
    rng=np.random.default_rng(seed);rows=[];ratios={}
    for band,g in s.groupby('co_band',observed=True):
        by=g.groupby('date').agg(hit=('hit','sum'),expected=('p2','sum'))
        a=by.to_numpy(float);n=len(a)
        if n<10 or a[:,1].sum()<1:
            ratio=0.;status='insufficient_independent_evidence'
        else:
            sample=a[rng.integers(0,n,(4000,n))].sum(1)
            sims=np.divide(sample[:,0],sample[:,1],out=np.zeros(len(sample)),where=sample[:,1]>0)
            ratio=min(1.,float(np.quantile(sims,.10)));status='day_block_90pct_lower_ratio'
        rows.append(dict(co_band=str(band),races=len(g),days=n,hits=int(g.hit.sum()),expected=float(g.p2.sum()),factor=ratio,status=status))
        ratios[str(band)]=ratio
    return ratios,pd.DataFrame(rows)
def calibrate(allrows,out,threads):
    f=pd.concat(allrows,ignore_index=True);del allrows
    f['logco']=np.log(f.co);f['logp']=np.log(clip(f.prob));f['logm']=np.log(clip(f.market));f['logedge']=f.logp-f.logm;f['raw_ev']=f.prob*f.co
    f['raw_rank']=f.groupby('id').raw_ev.rank(ascending=False,method='min')
    for c in ['race_type','grade']:f[c]=f[c].astype('category')
    features=['race_type','grade','n','pts','h','s','t','logco','logp','logm','logedge','raw_ev','raw_rank','searchsize']
    train=(f.year<=2024).to_numpy();val=((f.date>='2025-01-01')&(f.date<'2025-07-01')).to_numpy();post=((f.date>='2025-07-01')&(f.date<'2026-01-01')).to_numpy();test=(f.year==2026).to_numpy()
    test_h1=test&(f.date<'2026-07-01').to_numpy();test_h2=test&~test_h1
    risk=((f.raw_ev>=1)&(f.raw_rank<=5)).to_numpy()
    basew=(1/f.groupby('id').id.transform('size')).to_numpy()
    basew=basew/basew[train].mean()
    anchor=f.market.to_numpy(float)
    rows=[];scores=[];best=(float('inf'),None,None)
    for leaves in [7,15,31]:
        for emphasis in [0,5]:
            w=basew*(1+emphasis*risk)
            for rounds in [100,200]:
                m,q=anchored_fit(f,features,train,anchor,w,leaves,rounds,threads)
                name=f'offset_l{leaves}_w{emphasis}_r{rounds}'
                score=risk_loss(f,q,val,risk)
                scores.append(dict(model=name,validation_risk_loss=score,validation_hit=f.loc[val&risk,'hit'].sum(),validation_expected=q[val&risk].sum()))
                if score<best[0]:best=(score,name,q);m.save_model(str(out/'stage1_selected.txt'))
                print(name,'risk calibration selection',score,flush=True)
    pd.DataFrame(scores).to_csv(out/'stage1_validation.csv',index=False)
    name=best[1];q1=best[2]
    for model,q in [('raw',f.prob.to_numpy()),('market_only',anchor),(name,q1)]:
        for split,ix in [('2025H1',val),('2025H2',post),('2026H1',test_h1),('2026H2_available',test_h2)]:
            if not ix.any():continue
            x=chosen_candidate(f,q,ix);rows.append(report(x,x.p1.to_numpy(),model,split))
    # Must be OOF relative to stage1, so use only 2025H2 for selected-only residuals.
    s=chosen_candidate(f,q1,post|test)
    s['lp1']=logit(clip(s.p1));s['lm']=logit(clip(s.market));s['lco']=np.log(s.co);s['ledge']=s.lp1-s.lm
    for c in ['race_type','grade']:s[c]=s[c].astype('category')
    feat=['race_type','grade','n','pts','lp1','lm','lco','ledge','ev1','raw_rank']
    t=(s.date<'2025-10-01').to_numpy();v=((s.date>='2025-10-01')&(s.date<'2025-11-01')).to_numpy();u=((s.date>='2025-11-01')&(s.date<'2026-01-01')).to_numpy();te=(s.date>='2026-01-01').to_numpy()
    assert t.any() and v.any() and u.any() and te.any()
    base=s.p1.to_numpy();w=np.ones(len(s));candidates=[(risk_loss(s,base,v),'none',base)]
    for depth in [3,7,15]:
        for rounds in [30,80]:
            m,q=anchored_fit(s,feat,t,base,w,depth,rounds,threads)
            nm=f'selected_offset_l{depth}_r{rounds}'
            candidates.append((risk_loss(s,q,v),nm,q));m.save_model(str(out/(nm+'.txt')))
    score,stage2,q2=min(candidates,key=lambda z:z[0]);s['p2']=q2
    s['co_band']=pd.cut(s.co,[0,3,5,10,20,50,100,300,1000,np.inf],right=False)
    factors,table=lower_ratios(s.loc[u]);table.to_csv(out/'postselection_reliability.csv',index=False)
    s['lower_factor']=[factors.get(str(b),0.) for b in s.co_band]
    s['p3']=s.p2*s.lower_factor
    for nm,p in [('stage1',s.p1),('stage2',s.p2),('stage2_lower',s.p3)]:
        for split,ix in [('2026H1',te&(s.date<'2026-07-01').to_numpy()),('2026H2_available',te&(s.date>='2026-07-01').to_numpy())]:
            if ix.any():rows.append(report(s.loc[ix],p.to_numpy()[ix],nm,split))
    pd.DataFrame(rows).to_csv(out/'formation_evaluation.csv',index=False)
    s.loc[te].to_csv(out/'test_selected.csv.gz',index=False)
    # Candidate calibration before selection, and selected population independently.
    f['p1']=q1;f['evband']=pd.cut(f.raw_ev,[0,.75,1,1.2,1.4,1.6,2,3,np.inf],right=False);f['coband']=pd.cut(f.co,[0,3,5,10,20,50,100,300,1000,np.inf],right=False)
    for dim in [['evband'],['coband'],['grade','race_type','n']]:
        f.loc[test].groupby(dim,observed=True).agg(candidates=('id','size'),races=('id','nunique'),hits=('hit','sum'),raw_expected=('prob','sum'),calibrated_expected=('p1','sum')).reset_index().to_csv(out/('audit_'+'_'.join(dim)+'.csv'),index=False)
    # No actual portfolio recommendation unless fresh chronological validation supports it.
    decision=dict(stage1=name,stage2=stage2,selection='fixed per-race winner before stage2; comparison only, no production point or race cap',uncertainty='2025 Nov-Dec day-block 90% lower calibration factor',objective='risk NLL plus one-sided probability overestimation; not hit-rate/ROI optimization',reference_only_final_odds=True,not_deployed=True)
    json.dump(decision,open(out/'decision.json','w'),ensure_ascii=False,indent=2)
    print('FINAL',json.dumps(decision,ensure_ascii=False),flush=True)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
