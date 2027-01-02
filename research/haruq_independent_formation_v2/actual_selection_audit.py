"""Actual production CORE v1.1, current fixed selector, no re-selection after calibration.
Encrypted odds are only read in memory by Prices, never printed or persisted.
"""
import os,sys,gzip,struct,json,math,hashlib,subprocess,argparse
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd
from import_atlas import load
from forms import outcomes
from prices import Prices
A=argparse.ArgumentParser();A.add_argument('--out',type=Path,required=True);A.add_argument('--rush',type=Path,required=True);A.add_argument('--pack',type=Path,required=True);A.add_argument('--history',type=Path,default=Path('history'));a=A.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
rows={}
with gzip.open(a.pack,'rb') as f:
 while (b:=f.read(2)):
  r=json.loads(f.read(struct.unpack('<H',b)[0]));n=math.comb(len(r['cars']),3)
  r['q']=np.frombuffer(f.read(8*n),dtype='<f8');r['p']=np.frombuffer(f.read(4*n),dtype='<f4').astype(float);r['p']/=r['p'].sum()
  assert len(r['q'])==n and abs(r['q'].sum()-1)<1e-7 and len(r['p'])==n
  rows[r['id']]=r
assert len(rows)==8132
print('FROZEN PRODUCTION PREDICTIONS',len(rows),flush=True)
data=load(Path('.'),a.history,a.out,require_coverage=False)
data=data[data.race_id.isin(rows)]
nums=['score','win_rate','top2_rate','top3_rate','b_count','s_count','nige_count','makuri_count','sashi_count','mark_count','age','term']
cols=nums+['class','style','line_id','line_position','line_size'];reject=Counter();cards={}
for rid,g in data.groupby('race_id'):
 r=rows[rid];g=g.sort_values('car_no')
 if list(map(int,g.car_no))!=r['cars'] or list(map(int,g[g.finish.isin([1,2,3])].sort_values('finish').car_no))!=r['finish']:reject['roster_or_podium']+=1;continue
 if g.line_id.isna().any():reject['line_missing']+=1;continue
 # Compare archived and production CORE line groups and positions.
 ln=['-'.join(map(str,map(int,g[g.line_id==v].car_no))) for v in g.line_id]
 if ln!=r['line'] or g.line_position.tolist()!=r['role']:reject['line_conflict']+=1;continue
 z=g[cols].copy()
 for k in nums:z[k]=pd.to_numeric(z[k],errors='coerce')
 if z[[k for k in nums if k not in ['score','term']]].isna().any().any():reject['card_coverage']+=1;continue
 z['line_id']=z.line_id.map({v:str(i+1) for i,v in enumerate(sorted(z.line_id.unique()))})
 z=z.astype(object).where(z.notna(),None)
 cards[rid]=({str(int(c)):v for c,v in zip(g.car_no,z.to_dict('records'))},str(g.race_type.iloc[0]),str(g.meeting_grade.iloc[0]))
print('CARDS',len(cards),'REJECT',dict(reject),flush=True)
p=Prices(Path('.'),'trio')
try:books=p.load(2026,{rid:(r['day'],tuple(r['cars']),tuple(r['finish'])) for rid,r in rows.items() if rid in cards})
finally:p.close()
json.dump(dict(p.audit),open(a.out/'price_audit.json','w'))
proc=subprocess.Popen(['node',str(a.rush/'guard_run.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
results=[];population=Counter()
for rid,r in rows.items():
 if rid not in books or rid not in cards:continue
 o=np.round(np.asarray(books[rid],dtype=float),1)
 keys=['-'.join(str(r['cars'][j]) for j in v) for v in outcomes(len(r['cars']),'trio')]
 c,phase,grade=cards[rid];req=dict(id=rid,phase=phase,grade=grade,card=c,keys=keys,odds=dict(zip(keys,map(float,o))),core=r['q'].tolist())
 proc.stdin.write(json.dumps(req,allow_nan=False)+'\n');proc.stdin.flush();v=json.loads(proc.stdout.readline())
 if 'error'in v:reject[v['error']]+=1;continue
 population[r['day'][:7]]+=1
 for policy in ['flex_dutch_rush','flex_flat_core']:
  z=v['guard'].get(policy)
  if not z:continue
  ix=np.array(z['ix']);q=float(r['q'][ix].sum());p=float(r['p'][ix].sum());hit=int(r['hit'] in ix)
  stakes=(1/o[ix])/(1/o[ix]).sum() if z['mode']=='dutch' else np.ones(len(ix))/len(ix)
  theoretical=float(np.dot(r['q'][ix]*o[ix],stakes));adjusted=float(np.dot(r['p'][ix]*o[ix],stakes));actual=float(((ix==r['hit'])*o[ix]*stakes).sum())
  assert abs(theoretical-z['coreEV'])<1e-7
  results.append(dict(month=r['day'][:7],policy=policy,family=z['family'],points=len(ix),raw_p=q,cal_p=p,hit=hit,raw_ev=theoretical,cal_ev=adjusted,return_=actual))
 if sum(population.values())%500==0:print('MATCHED',sum(population.values()),flush=True)
proc.stdin.close();assert proc.wait()==0
json.dump(dict(population=dict(population),reject=dict(reject),available_cards=len(cards),prices=len(books),selection_fixed=True,odds_used_in_calibration=False,source='production CORE 1.1 historical predictions; archive card values, final odds'),open(a.out/'matched_config.json','w'),indent=2)
assert results,'No verified matches'
d=pd.DataFrame(results);d['split']=np.where(d.month<='2026-07','fit',np.where(d.month=='2026-08','validation','holdout'))
d['ev_band']=pd.cut(d.raw_ev,[0,.7,.9,1,1.2,1.4,1.8,2.5,4,np.inf],right=False);d['p_band']=pd.cut(d.raw_p,[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.000001],right=False)
d['raw_brier']=(d.raw_p-d.hit)**2;d['cal_brier']=(d.cal_p-d.hit)**2
def agg(keys,name):
 g=d.groupby(keys,observed=True).agg(races=('hit','size'),tickets=('points','sum'),hits=('hit','sum'),raw_p=('raw_p','mean'),cal_p=('cal_p','mean'),rate=('hit','mean'),raw_ev=('raw_ev','mean'),cal_ev=('cal_ev','mean'),actual_roi=('return_','mean'),raw_brier=('raw_brier','mean'),cal_brier=('cal_brier','mean'))
 g.to_csv(a.out/name);print(name,g.to_string(),flush=True)
agg(['month','policy'],'monthly.csv');agg(['split','policy','ev_band'],'ev_bands.csv');agg(['split','policy','p_band'],'probability_bands.csv');agg(['split','policy','family'],'family.csv')
