"""All probability fitting/selection is ODDS-FREE.
Only after the model is frozen, compare with odds and observe realized outcomes.
Never shrink independent probability toward the market, never change it in selection.
"""
from collections import Counter
import itertools,json
import numpy as np,pandas as pd
from scipy.optimize import minimize,minimize_scalar
from forms import choose

def soft(v,sizes):
    st=np.r_[0,np.cumsum(sizes)[:-1]]
    mx=np.maximum.reduceat(v,st);e=np.exp(v-np.repeat(mx,sizes));return e/np.repeat(np.add.reduceat(e,st),sizes)
def temp(p,s,t):
    return soft(np.log(np.maximum(p,1e-15))*t,s)
def layout(rows):
    s=np.array([len(next(iter(r['p'].values()))) for r in rows]);st=np.r_[0,np.cumsum(s)[:-1]]
    hits=st+np.array([r['hit'] for r in rows]);return s,hits
def nll(p,hit):
    return float(-np.log(np.maximum(p[hit],1e-15)).mean())
def risk(p,hits,s):
    # Penalize aggregate overstatement across fixed forecast probability intervals,
    # not market prices, hit-rate optimization, or ROI.
    b=np.searchsorted([.001,.003,.01,.02,.05,.10,.2,.35,.5,.7],p,side='right')
    expected=np.bincount(b,weights=p,minlength=11)
    actual=np.bincount(b[hits],minlength=11)
    return nll(p,hits)+float(np.maximum(expected-actual,0).sum())/len(s)
def getp(rows,nm):
    return np.concatenate([r['p'][nm] for r in rows]).astype(np.float64)
def besttemp(p,s,hit):
    f=lambda t:nll(temp(p,s,t),hit)
    res=minimize_scalar(f,bounds=(.35,2.5),method='bounded',options={'xatol':.005})
    return float(res.x)
def fit_independent(records,out,kind):
    dev=[r for r in records if r['day']<'2025-01-01'];val=[r for r in records if '2025-01-01'<=r['day']<'2025-07-01']
    assert dev and val
    ds,dh=layout(dev);vs,vh=layout(val)
    names=list(dev[0]['p'])
    temps={};vpred={};dtarget=[];scores=[]
    for nm in names:
        p=getp(dev,nm);t=besttemp(p,ds,dh);temps[nm]=t
        dtarget.append(temp(p,ds,t)[dh])
        q=temp(getp(val,nm),vs,t);vpred[nm]=q
        scores.append(dict(model=nm,nll=nll(q,vh),risk_loss=risk(q,vh,vs),temperature=t))
    dp=np.stack(dtarget,1)
    def obj(w):return -np.log(np.maximum(dp@w,1e-15)).mean()
    res=minimize(obj,np.full(len(names),1/len(names)),bounds=[(0,1)]*len(names),constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],method='SLSQP',options={'ftol':1e-10,'maxiter':100})
    if not res.success:raise ValueError('independent mixture fit failure')
    w=res.x
    ensemble=sum(w[i]*vpred[nm] for i,nm in enumerate(names))
    vpred['mixture']=ensemble;scores.append(dict(model='mixture',nll=nll(ensemble,vh),risk_loss=risk(ensemble,vh,vs),temperature=1.))
    # Context temperatures: calibrate mixture using 2022-24 prior evidence only;
    # field size/grade groups, and a fallback for sparse groups.
    ds0=sum(w[i]*temp(getp(dev,nm),ds,temps[nm]) for i,nm in enumerate(names))
    def cohort(r):
        g=r['grade'];return f"{r['n']}|{g if g in ('F1','F2','G1','G2','G3','GP') else 'unknown'}"
    ctx={}
    dc=np.array([cohort(r) for r in dev]);vc=np.array([cohort(r) for r in val]);di=np.repeat(np.arange(len(dev)),ds);vi=np.repeat(np.arange(len(val)),vs)
    # Outcome indexes within each selected group are reconstructed from real labels.
    cq=ensemble.copy()
    for g in np.unique(dc):
        ix=dc==g
        if ix.sum()<800:continue
        ss=ds[ix];hh=np.r_[0,np.cumsum(ss)[:-1]]+np.array([r['hit'] for r,i in zip(dev,ix) if i])
        ct=besttemp(ds0[ix[di]],ss,hh);ctx[str(g)]=ct
        vx=vc==g
        if vx.any():cq[vx[vi]]=temp(ensemble[vx[vi]],vs[vx],ct)
    vpred['mixture_context']=cq;scores.append(dict(model='mixture_context',nll=nll(cq,vh),risk_loss=risk(cq,vh,vs),temperature=1.))
    best=min(scores,key=lambda z:z['risk_loss'])['model']
    pd.DataFrame(scores).to_csv(out/'independent_selection_2025H1.csv',index=False)
    config=dict(kind=kind,selected=best,temperatures=temps,mixture_weights=dict(zip(names,map(float,w))),context_temperatures=ctx,odds_used=False,selection='2025H1 outcome NLL + one-sided probability-bin error',training='2021+ forward model; mixture and temperatures 2022–2024 OOF')
    json.dump(config,open(out/'frozen_independent_config.json','w'),indent=2)
    print('FROZEN INDEPENDENT PROBABILITIES',json.dumps(config),flush=True)
    print(pd.DataFrame(scores).to_string(index=False),flush=True)
    diagnostics=[]
    for r in records:
        if best in names:
            v=np.power(np.maximum(r['p'][best],1e-15),temps[best])
            q=v/v.sum()
        else:
            q=np.zeros_like(next(iter(r['p'].values())),dtype=np.float64)
            for i,nm in enumerate(names):
                p=np.power(np.maximum(r['p'][nm],1e-15),temps[nm]);q+=w[i]*p/p.sum()
            if best=='mixture_context':q=q**ctx.get(cohort(r),1.)
            q=q/q.sum()
        assert np.isfinite(q).all() and np.isclose(q.sum(),1)
        r['q']=q.astype(np.float32)
        # Store only chosen distribution before opening odds; other candidates released.
        del r['p']
    for key,rs in itertools.groupby(sorted(records,key=lambda r:r['day']),key=lambda r:r['day'][:4]+('H1' if r['day'][5:7]<='06' else 'H2')):
        rr=list(rs)
        diagnostics.append(dict(period=key,races=len(rr),nll=float(np.mean([-np.log(max(float(r['q'][r['hit']]),1e-15)) for r in rr]))))
    pd.DataFrame(diagnostics).to_csv(out/'frozen_independent_oof.csv',index=False)
    return config

def ratio_ci(g):
    # Evidence is assessed after candidate selection; it never changes independent q.
    a=g.groupby('day').agg(real=('real_units','sum'),stake=('pts','sum'),hit=('hit','sum'),pred=('prob','sum'),ev=('ev_units','sum')).to_numpy(float)
    if len(a)<30 or a[:,3].sum()<10:return None
    rng=np.random.default_rng(28);b=a[rng.integers(0,len(a),(1600,len(a)))].sum(1)
    return dict(days=len(a),races=g.rid.nunique(),forms=len(g),pred_hits=float(a[:,3].sum()),actual_hits=int(a[:,2].sum()),estimated_roi=float(a[:,4].sum()/a[:,1].sum()),actual_roi=float(a[:,0].sum()/a[:,1].sum()),roi_lower=float(np.quantile(b[:,0]/b[:,1],.10)),hit_ratio_lower=float(np.quantile(b[:,2]/np.maximum(b[:,3],1e-12),.10)))
def gate(cal):
    keys=['mode','family','band','edge_band','co_band']
    # Prefer fine evidence; back off explicitly to larger predeclared strata.
    levels=[keys,keys[:-1],['mode','family','edge_band'],['mode','edge_band']]
    table=[];lookup=[]
    for lev in levels:
        d={}
        for k,g in cal.groupby(lev,observed=True):
            if not isinstance(k,tuple):k=(k,)
            z=ratio_ci(g)
            if z is not None:
                d[k]=z;table.append(dict(level='+'.join(lev),key='|'.join(map(str,k)),**z))
        lookup.append((lev,d))
    def allowed(r):
        for lev,d in lookup:
            k=tuple(r[v] for v in lev)
            if k in d:
                # No reinterpretation or scaling of independent forecast.
                return d[k]['roi_lower']>1.
        return False
    return allowed,pd.DataFrame(table)
def portfolio(df,mode,gated):
    d=df[(df['mode']==mode)&(df.ev>=1.4)]
    if gated:d=d[d.allowed]
    d=d.sort_values(['rid','ev','pts','family'],ascending=[True,False,True,True])
    picks=[]
    for _,g in d.groupby('rid',sort=False):
        used=0
        for row in g.itertuples():
            if used & row.mask:continue
            used|=row.mask;picks.append(row)
    if not picks:return dict(races=0,formations=0,points=0,hits=0,pred_hits=0,expected_roi=None,reference_roi=None)
    d=pd.DataFrame(picks);stake=d.pts.sum()
    return dict(races=d.rid.nunique(),formations=len(d),points=int(stake),hits=int(d.hit.sum()),pred_hits=float(d.prob.sum()),expected_roi=float(d.ev_units.sum()/stake),reference_roi=float(d.real_units.sum()/stake))
def evaluate_market(records,out,kind,root,config):
    from prices import Prices
    src=Prices(root,kind);allforms=[];summary=[];outcome=[]
    try:
        # Only finalized q is passed to this function. Odds do not feed any model.
        for year in range(2022,2027):
            rr=[r for r in records if r['day'].startswith(str(year)) and r['day']<='2026-06-30']
            want={r['id']:(r['day'],r['cars'],r['finish']) for r in rr}
            books=src.load(year,want);pnll=[];mnll=[]
            for r in rr:
                o=books.get(r['id'])
                if o is None:continue
                p=r['q'].astype(float);p/=p.sum();m=1/o;m=m/m.sum();h=r['hit']
                pnll.append(-np.log(max(p[h],1e-15)));mnll.append(-np.log(m[h]))
                ev=p*o;lab=np.arange(len(p))==h
                for i in range(len(p)):
                    ob=int(np.searchsorted([0.75,1.,1.2,1.4,1.6,2.,3.,5.],ev[i],side='right'))
                    cb=int(np.searchsorted([3,5,10,20,50,100,300,1000],o[i],side='right'))
                    outcome.append((year,ob,cb,r['grade'],r['phase'],r['n'],float(p[i]),float(m[i]),int(lab[i]),float(ev[i]),float(o[i]*lab[i])))
                if r['day']<'2025-07-01':continue
                for family,band,mode,ii,z in choose(p,o,r['n'],kind,r['line']):
                    e=z[mode];hit=int(h in ii);real=hit*(float(o[h])/len(ii) if mode=='flat' else z['co'])
                    eb=int(np.searchsorted([1.,1.2,1.4,1.6,2.,3.],e,side='right'));cb=int(np.searchsorted([3,5,10,20,50,100,300],z['co'],side='right'))
                    mask=sum(1<<int(i) for i in ii)
                    allforms.append((r['id'],r['day'],r['grade'],r['phase'],r['n'],family,band,mode,len(ii),z['prob'],e,hit,real,eb,cb,mask))
            summary.append(dict(year=year,matched=len(pnll),independent_nll=float(np.mean(pnll)) if pnll else None,market_nll=float(np.mean(mnll)) if mnll else None))
            pd.DataFrame(summary).to_csv(out/'market_comparison_only.csv',index=False)
            print('Independent vs market comparison',summary[-1],flush=True)
            # Aggregate at year boundary; no raw rows or prices stored on disk.
            if outcome:
                f=pd.DataFrame(outcome,columns=['year','ev_band','price_band','grade','phase','n','pred','market','hit','ev','real'])
                for dim in [['year','ev_band'],['year','ev_band','price_band'],['year','ev_band','grade','phase','n']]:
                    g=f.groupby(dim,observed=True).agg(outcomes=('hit','size'),actual=('hit','sum'),predicted=('pred','sum'),market_expected=('market','sum'),expected_roi=('ev','mean'),reference_roi=('real','mean')).reset_index()
                    g.to_csv(out/f"comparison_{year}_{'_'.join(dim)}.csv",index=False)
                outcome=[];del f
    finally:
        src.close();json.dump(dict(src.audit),open(out/'price_audit.json','w'),indent=2)
    if not allforms:
        json.dump(dict(config,status='PRICE_COMPARISON_BLOCKED',not_deployed=True),open(out/'decision.json','w'),indent=2);return
    df=pd.DataFrame(allforms,columns=['rid','day','grade','phase','n','family','band','mode','pts','prob','ev','hit','real','edge_band','co_band','mask'])
    df['ev_units']=df.ev*df.pts;df['real_units']=df.real*df.pts
    # Gate uses Jul-Sep only; Q4 and H1 not used to tune or shrink q.
    cal=df[(df.day<'2025-10-01')&(df.ev>=1.4)]
    allowed,tab=gate(cal);tab.to_csv(out/'selection_evidence_2025Q3.csv',index=False)
    cols=['mode','family','band','edge_band','co_band']
    df['allowed']=[allowed(dict(zip(cols,r))) if e>=1.4 else False for r,e in zip(df[cols].itertuples(index=False,name=None),df.ev)]
    results=[]
    for split,d in [('2025Q4_validation',df[(df.day>='2025-10-01')&(df.day<'2026-01-01')]),('2026H1_holdout',df[df.day>='2026-01-01'])]:
        for mode,gated in itertools.product(['flat','dutch'],[False,True]):results.append(dict(period=split,mode=mode,evidence_gate=gated,**portfolio(d,mode,gated)))
        for dim in [['mode','family','edge_band'],['mode','family','band','edge_band','co_band'],['mode','grade','phase','n','edge_band']]:
            d.groupby(dim,observed=True).agg(forms=('rid','size'),races=('rid','nunique'),hit=('hit','sum'),pred=('prob','sum'),expected_roi=('ev','mean'),reference_roi=('real','mean')).reset_index().to_csv(out/(split+'_'+'_'.join(dim)+'.csv'),index=False)
    ev=pd.DataFrame(results);ev.to_csv(out/'portfolio_evaluation.csv',index=False)
    print(ev.to_string(index=False),flush=True)
    json.dump(dict(config,status='INDEPENDENT_BACKTEST_ONLY',odds_used_in_fitting=False,market_probability_blend=False,ev_threshold=1.4,not_deployed=True,price_phase='historical final odds; not pre-close executable',evidence_gate='day block 90% lower realized-return estimate >1; no changes to probabilities',limits='three-slot general formation not exhaustive; Dutch continuous approximation; historical cards decision-time not independently verified; 2026H1 examined in prior runs'),open(out/'decision.json','w'),indent=2)
