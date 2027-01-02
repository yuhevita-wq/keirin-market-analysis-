"""Full ATLAS calendar year, no odds access. Exact existing historical CORE-family models.
2021 is model-development/in-sample only; later vintages trained strictly before their year.
"""
import sys,os,json,gzip,pickle,hashlib
from pathlib import Path
import numpy as np
assert not os.environ.get('KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM')
j=sys.argv.index('--year');year=int(sys.argv[j+1]);del sys.argv[j:j+2]
src=Path(__file__).with_name('train.py').read_text().split('# 2021 initial training')[0]
assert src.count('d=load(args.root,args.history,out)')==1
def extract_cards(d):
 cols=['score','win_rate','top2_rate','top3_rate','b_count','s_count','nige_count','makuri_count','sashi_count','mark_count','age','term','class','style','line_id','line_position','line_size']
 num=cols[:12]
 result={}
 for rid,g in d[d.date.dt.year==year].groupby('race_id'):
  if g.line_id.isna().any():continue
  z=g[cols].copy()
  for k in num:z[k]=pd.to_numeric(z[k],errors='coerce')
  if z[[k for k in num if k not in ('score','term')]].isna().any().any():continue
  z['line_id']=z.line_id.map({a:str(i+1) for i,a in enumerate(sorted(z.line_id.unique()))})
  z=z.astype(object).where(z.notna(),None)
  result[rid]={str(int(c)):r for c,r in zip(g.car_no,z.to_dict('records'))}
 return result
# pd imported in the original audited prefix before load.
src=src.replace('d=load(args.root,args.history,out)','d=load(args.root,args.history,out)\nraw_cards=extract_cards(d)')
exec(compile(src,str(Path(__file__).with_name('train.py')),'exec'))
assert kind=='trio'
w=Path('baseline-trio');conf=json.loads((w/'frozen_independent_config.json').read_text());assert conf['odds_used'] is False
vintage=max(2022,year)
dm={nm:lgb.Booster(model_file=str(w/f'{nm}_{vintage}.txt')) for nm in ['direct31','direct63']}
sm=[lgb.Booster(model_file=str(w/f'seq_{i}_{vintage}.txt')) for i in (1,2,3)]
test=np.flatnonzero(meta.year.to_numpy()==year)
count=0;loss=0
args.frozen.parent.mkdir(parents=True,exist_ok=True)
with gzip.open(args.frozen,'wb',compresslevel=3) as f:
 pickle.dump(dict(year=year,vintage=vintage,odds_used=False,scope='historical CORE-family probability replay; not deployed v1.1; 2021 in-sample; frozen mixture chosen after 2024'),f,protocol=5)
 for r,p in inf(test,dm,sm):
  n=int(meta.n.iloc[r]);truth=labels[r];k=outcomes(n,'trio')
  hit=int(np.flatnonzero((k==np.sort(truth)).all(1))[0]);rid=meta.race_id.iloc[r]
  # Reproduce the earlier fixed historical guard replay; not the different deployed v1.1 engine.
  q=np.zeros(len(k),np.float64)
  for nm,v in p.items():
   z=np.power(np.maximum(v,1e-15),conf['temperatures'][nm]);q+=conf['mixture_weights'][nm]*z/z.sum()
  q=q/q.sum()
  assert np.isfinite(q).all() and abs(q.sum()-1)<1e-7
  rec=dict(id=rid,day=meta.date.iloc[r],grade=meta.grade.iloc[r],phase=meta.race_type.iloc[r],n=n,cars=tuple(map(int,cars[r,:n])),finish=tuple(map(int,cars[r,truth])),hit=hit,line=line[r,:n].copy(),role=Z[r,:n,15].copy(),q=q.astype(np.float32),card=raw_cards.get(rid))
  pickle.dump(rec,f,protocol=5);count+=1;loss-=np.log(max(q[hit],1e-15))
  if count%2000==0:print('FROZEN',year,count,flush=True)
 pickle.dump(None,f)
assert count==len(test), (count,len(test))
sha=hashlib.sha256(args.frozen.read_bytes()).hexdigest()
json.dump(dict(year=year,races=count,cards=len(raw_cards),nll=loss/count,sha256=sha,model_vintage=vintage,development_only=(year==2021)),open(out/'freeze_config.json','w'),indent=2)
print('FROZEN YEAR',year,count,'cards',len(raw_cards),'sha256',sha,flush=True)
