"""Evaluate frozen scenario and incumbent predictions on identical verified price books.
No odds, market, ROI, or selection information is allowed to modify either predictor.
"""
import argparse,pickle,gzip,hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from prices import Prices
from forms import choose
from independent_audit import portfolio
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--frozen',type=Path,required=True);a=p.parse_args()
assert hashlib.sha256(a.frozen.read_bytes()).hexdigest()==(a.out/'frozen_sha256.txt').read_text()
with gzip.open(a.frozen,'rb') as f:
    cfg=pickle.load(f);assert cfg['odds_used'] is False
    rows=[]
    while (r:=pickle.load(f)) is not None:rows.append(r)
assert len(rows)==cfg['test_races']
year=cfg['year']
def add(d,key,v):
    if key not in d:d[key]=np.zeros(len(v),float)
    d[key]+=v
def report(d,dim,metrics,path):
    pd.DataFrame([list(k)+list(v) for k,v in d.items()],columns=dim+metrics).sort_values(dim).to_csv(path,index=False)
# Scene classification calibration: observed method state, not observed hidden race dynamics.
ag={}
for r in rows:
    for j,v in enumerate(r['sp']):
        add(ag,(r['day'][:7],j),[1,float(v),int(j==r['scene'])])
report(ag,['month','method_scene'],['races','predicted','actual'],a.out/'scene_calibration.csv')
market_summary=[]
for kind,code in [('exacta',2),('trio',3)]:
    src=Prices(Path('.'),kind)
    want={r['id']:(r['day'],r['cars'],r['finish']) for r in rows if r['day']<='2026-06-30'}
    try:books=src.load(year,want)
    finally:src.close()
    json.dump(dict(src.audit),open(a.out/f'{kind}_price_audit.json','w'),indent=2)
    ag={};agp={};paired={};forms=[];formcal={};fixed={}
    for i,r in enumerate(rows):
        o=books.get(r['id'])
        if o is None:continue
        h=r[f'hit{code}'];n=r['n'];period=r['day'][:4]+('H1' if r['day'][5:7]<='06' else 'H2')
        m=1/o;m/=m.sum();lab=(np.arange(len(o))==h).astype(float)
        pb=np.searchsorted([3,5,10,20,50,100,300,1000],o,side='right')
        q=r[f'q{code}'].astype(float);q/=q.sum()
        b=r[f'base{code}'].astype(float);b/=b.sum()
        add(paired,(period,),[1,-np.log(max(q[h],1e-15)),-np.log(max(b[h],1e-15)),-np.log(m[h]),np.square(q-lab).sum(),np.square(b-lab).sum()])
        for selector,mask in [('old_ev_ge_1.4',b*o>=1.4),('new_ev_ge_1.4',q*o>=1.4)]:
            for model,v in [('occurrence',q),('previous_focus',b)]:
                add(fixed,(period,selector,model),[mask.sum(),lab[mask].sum(),v[mask].sum(),(v[mask]*o[mask]).sum(),(lab[mask]*o[mask]).sum()])
        for model,v in [('occurrence',q),('previous_focus',b)]:
            ev=v*o;eb=np.searchsorted([.75,1,1.2,1.4,1.6,2,3,5],ev,side='right')
            pband=np.searchsorted([.001,.003,.01,.02,.05,.1,.2,.35,.5,.7],v,side='right')
            vals=np.stack([np.ones(len(v)),lab,v,m,ev,lab*o],1)
            for z in range(len(v)):
                add(ag,(period,model,int(eb[z]),int(pb[z])),vals[z])
                add(agp,(period,model,int(pband[z]),r['grade'],r['phase'],n),vals[z,:4])
            # Same formation search, same EV threshold, same two allocation references, no tuning.
            for family,band,mode,ii,z in choose(v,o,n,kind,r['line']):
                actual=int(h in ii);p0=z['prob'];e=z[mode]
                real=actual*(float(o[h])/len(ii) if mode=='flat' else z['co'])
                edge=int(np.searchsorted([1,1.2,1.4,1.6,2,3],e,side='right'))
                add(formcal,(period,model,mode,family,int(band),edge),[1,actual,p0,e,real])
                if e>=1.4:
                    mask=sum(1<<int(j) for j in ii)
                    forms.append((period,model,r['id'],r['day'],mode,family,len(ii),p0,e,actual,e*len(ii),real*len(ii),mask))
        if (i+1)%2000==0:print('MARKET COMPARISON',kind,year,i+1,len(rows),flush=True)
    report(fixed,['period','selection','model'],['tickets','actual','predicted','ev_sum','return_sum'],a.out/f'{kind}_fixed_selection.csv')
    report(paired,['period'],['races','occurrence_nll_sum','previous_focus_nll_sum','market_nll_sum','occurrence_brier_sum','previous_focus_brier_sum'],a.out/f'{kind}_paired.csv')
    report(ag,['period','model','ev_band','price_band'],['outcomes','actual','predicted','market_expected','ev_sum','return_sum'],a.out/f'{kind}_ev_price.csv')
    report(agp,['period','model','prob_band','grade','phase','n'],['outcomes','actual','predicted','market_expected'],a.out/f'{kind}_probability_calibration.csv')
    report(formcal,['period','model','mode','family','point_band','edge_band'],['forms','actual','predicted','ev_sum','return_sum'],a.out/f'{kind}_formation_calibration.csv')
    d=pd.DataFrame(forms,columns=['period','model','rid','day','mode','family','pts','prob','ev','hit','ev_units','real_units','mask'])
    results=[]
    for period in sorted({r['day'][:4]+('H1' if r['day'][5:7]<='06' else 'H2') for r in rows if r['id'] in books}):
        for model in ['occurrence','previous_focus']:
            for mode in ['flat','dutch']:
                x=d[(d.period==period)&(d.model==model)].copy()
                results.append(dict(period=period,model=model,mode=mode,**portfolio(x,mode,False)))
    pd.DataFrame(results).to_csv(a.out/f'{kind}_portfolio.csv',index=False)
    market_summary.append(dict(kind=kind,matched=len(books)))
    print(kind,'matched',len(books),'of',len(want),flush=True)
json.dump(dict(year=year,score_book='verified historical final odds, retrospective only',market_used_in_training=False,not_deployed=True,market_summary=market_summary),open(a.out/'evaluation_config.json','w'),indent=2)
