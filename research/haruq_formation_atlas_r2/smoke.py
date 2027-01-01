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
try:
 from calibrate import anchored_fit,risk_loss
except ModuleNotFoundError:
 if '--require-lgb' in __import__('sys').argv:raise
 print('LightGBM unavailable here; remote test required');raise SystemExit(0)
rng=np.random.default_rng(17);q0=np.exp(rng.uniform(-12,-.2,2500));f=pd.DataFrame({'x':rng.normal(size=len(q0)),'hit':rng.binomial(1,q0)})
mask=np.arange(len(f))<2000;risk=np.arange(len(f))%3==0
_,q=anchored_fit(f,['x'],mask,q0,np.ones(len(f)),7,20,2)
assert np.isfinite(q).all() and q[q0<1e-4].max()<.01
m=mask.copy();risk_loss(f,q,m,risk);assert np.array_equal(mask,m)
print('Synthetic LightGBM offset and risk-mask tests passed')
