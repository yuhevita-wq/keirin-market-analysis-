from pathlib import Path
import tempfile
import pandas as pd,numpy as np
from import_atlas import load
from interaction import pair_history,static
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);out=root/'out';out.mkdir()
 for year in [2023,2024]:
  p=root/'data'/str(year)/'nested';p.mkdir(parents=True)
  rows=[dict(race_id=f'{year}race',race_date=f'{year}-01-10',car_no=i,player_name=f'r{i}',prefecture='x',term=100,race_type='一般',line_id=1 if i<=3 else 2,line_position=i if i<=3 else i-3,line_size=3 if i<=3 else 2) for i in range(1,6)]
  pd.DataFrame(rows).to_csv(p/'entries.csv',index=False)
  pd.DataFrame([dict(race_id=f'{year}race',car_no=i,finish_position=i) for i in range(1,6)]).to_csv(p/'results.csv',index=False)
 d=load(root,root/'history',out,require_coverage=False)
 assert d.race_id.nunique()==2 and d.line_id.notna().all()
ids=np.tile(np.arange(1,10),(3,1));cars=ids.copy();lines=np.tile([1,1,1,2,2,2,3,3,3],(3,1));ranks=ids.copy();dates=['2023-01-01','2023-01-01','2023-01-02']
p=pair_history(ids,lines,ranks,dates,cars)
assert p[0,0,1,0]==p[1,0,1,0]==0
assert np.isclose(p[2,0,1,0],np.log(3)) and p[2,0,1,1]==1 and p[2,0,1,2]==1 and p[2,1,0,2]==0
x=np.ones((3,9,2),np.float32);pos=np.tile([1,2,3,1,2,3,1,2,3],(3,1));styles=pos.copy()
v=static(x,lines,pos,styles,cars,p,[0,1]);assert v.shape[:2]==(3,9) and np.isfinite(v[2,0]).any()
print('Synthetic archive and chronological interaction tests passed')
from forms import self_test
self_test()

from independent_audit import soft,fit_independent
from strength import features,NAMES
a=soft(np.array([-.1,.2,1.,0.,0.]),np.array([3,2]))
assert np.isclose(a[:3].sum(),1) and np.isclose(a[3:].sum(),1)
rng=np.random.default_rng(27)
with tempfile.TemporaryDirectory() as tmp:
 records=[]
 for y in [2022,2023,2024,2025,2026]:
  for i in range(60):
   p=rng.dirichlet(np.ones(6))
   hit=int(rng.choice(6,p=p))
   records.append(dict(day=f"{y}-01-{1+i%28:02d}",p={'a':p.astype(np.float32),'b':np.ones(6,dtype=np.float32)/6},hit=hit,n=5,grade='F2',phase='一般'))
 config=fit_independent(records,Path(tmp),'exacta')
 assert config['odds_used'] is False
 assert all(np.isclose(r['q'].sum(),1) and 'p' not in r for r in records)
print('Independent freeze and causal test passed')
if '--require-lgb' in __import__('sys').argv:
 import lightgbm as lgb
 sizes=np.full(100,3);y=np.zeros(300);y[::3]=1
 X=np.tile([0.,1.,2.],100)[:,None]
 def obj(pred,ds):
  p=soft(pred,sizes)
  return p-y,np.maximum(p*(1-p),1e-6)
 ds=lgb.Dataset(X,label=y,params={'max_bin':31});ds.construct()
 m=lgb.train(dict(objective=obj,metric='None',min_data_in_leaf=5,verbosity=-1,num_threads=2,max_bin=31),ds,num_boost_round=5)
 q=soft(m.predict(X,raw_score=True),sizes)
 assert np.allclose(q.reshape(-1,3).sum(1),1) and q[::3].mean()>1/3
 print('Actual independent grouped boosting smoke passed')
