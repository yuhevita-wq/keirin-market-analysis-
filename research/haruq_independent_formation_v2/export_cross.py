"""Final optimizer curse audit: faithfully replay guard on raw and cross-calibrated probabilities; all eligible formations and matched alternatives.
Market only in diagnostic comparison, never production. No per-ticket odds persisted.
"""
import argparse,gzip,pickle,json,hashlib,subprocess,gc,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,pandas as pd,lightgbm as lgb
from forms import outcomes
A=argparse.ArgumentParser();A.add_argument('--frozen',type=Path,required=True);A.add_argument('--out',type=Path,required=True);a=A.parse_args();a.out.mkdir(parents=True,exist_ok=True)
YEARS=range(2021,2027)
def rows(year):
 p=a.frozen/f'frozen-{year}'/'frozen.pkl.gz';c=json.loads((p.parent/'freeze_config.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==c['sha256']
 with gzip.open(p,'rb') as f:
  hdr=pickle.load(f);assert hdr['odds_used'] is False and hdr['year']==year
  n=0
  while (r:=pickle.load(f)) is not None:n+=1;yield r
  assert n==c['races']
def log(x):return np.log(np.maximum(x,1e-12))
def norm(q):q=np.maximum(np.asarray(q,dtype=np.float64),1e-12);return q/q.sum()
# No market or outcome input. Relative strength and joint structure of each unordered triple.
FIELDS=['score','win_rate','top2_rate','top3_rate','b_count','s_count','nige_count','makuri_count','sashi_count','mark_count','age']
def features(r):
 n=r['n'];k=outcomes(n,'trio');q=norm(r['q']);m=np.bincount(k.ravel(),weights=np.repeat(q,3),minlength=n);pair=np.zeros((n,n))
 for i,j in [(0,1),(0,2),(1,2)]:np.add.at(pair,(k[:,i],k[:,j]),q)
 pair+=pair.T;pr=np.stack([pair[k[:,i],k[:,j]] for i,j in [(0,1),(0,2),(1,2)]],1);role=np.asarray(r['role'],float);line=np.asarray(r['line'],float);known=np.isfinite(line)&(line>=0);same=np.stack([known[k[:,i]]&known[k[:,j]]&(line[k[:,i]]==line[k[:,j]]) for i,j in [(0,1),(0,2),(1,2)]],1).sum(1);rank=np.argsort(np.argsort(-q,kind='stable'),kind='stable')/len(q)
 const=lambda x:np.full(len(k),x)
 xs=[log(q),rank,const(n),const(q.max()),const(-np.dot(q,log(q))),*np.sort(m[k],axis=1).T,*np.sort(pr,axis=1).T,same,known[k].sum(1),(role[k]==1).sum(1),(role[k]==2).sum(1),(role[k]>=3).sum(1),const(int(r['id'][:2]))]
 for t in ['F2','F1','G3','G2','G1','GP']:xs.append(const(int(str(r['grade']).upper()==t)))
 for t in ['予選','選抜','準決','決勝','一般','特選','初特']:xs.append(const(int(t in str(r['phase']))))
 for f in FIELDS:
  vals=[]
  for c in r['cars']:
   try:vals.append(float((r['card'] or {}).get(str(c),{}).get(f)))
   except (ValueError,TypeError):vals.append(np.nan)
  v=np.asarray(vals);v=v-np.nanmean(v) if np.isfinite(v).any() else v
  xs.extend(np.sort(v[k],axis=1).T)
 return np.stack(xs,1).astype(np.float32),q,same
# Race-conditional softmax with raw independent log(q) as offset. Each race has exactly one correct outcome.
def softmax(z,starts,counts):
 z=z-np.repeat(np.maximum.reduceat(z,starts),counts);p=np.exp(np.clip(z,-60,0));return p/np.repeat(np.add.reduceat(p,starts),counts)
def fit(X,y,base,counts):
 starts=np.r_[0,np.cumsum(counts[:-1],dtype=np.int64)];base=base.astype(np.float64)
 def objective(pred,ds):
  p=softmax(base+pred,starts,counts);return p-y,np.maximum(p*(1-p),1e-6)
 ds=lgb.Dataset(X,label=y,free_raw_data=True)
 return lgb.train(dict(objective=objective,metric='None',learning_rate=.07,num_leaves=15,max_depth=4,min_data_in_leaf=1000,lambda_l2=25,num_threads=4,verbosity=-1,seed=2027,force_col_wise=True),ds,num_boost_round=70)
from prices_full import Prices
P=Prices(Path('.'),'trio')
parts=[];coverage=[]
try:
 for year in range(2022,2027):
  rr=list(rows(year));wanted={r['id']:(r['day'],r['cars'],r['finish']) for r in rr};books=P.load(year,wanted)
  xx=[];hh=[];bb=[];cc=[]
  for r in rr:
   if r['id'] not in books:continue
   x,q,_=features(r);o=np.round(np.asarray(books[r['id']],float),1);m=norm(1/o);market_rank=np.argsort(np.argsort(-m,kind='stable'),kind='stable')/len(m)
   extra=np.stack([log(m),log(q)-log(m),market_rank,np.full(len(q),1/(1/o).sum())],1).astype(np.float32)
   X=np.concatenate([x,extra],axis=1);h=np.zeros(len(q),np.float32);h[r['hit']]=1
   xx.append(X);hh.append(h);bb.append(log(q).astype(np.float32));cc.append(len(q))
  X=np.concatenate(xx);h=np.concatenate(hh);b=np.concatenate(bb);counts=np.array(cc,np.int32)
  coverage.append(dict(year=year,races=len(counts),tickets=len(h)));print('COVERAGE',coverage[-1],flush=True)
  del xx,hh,bb,cc,rr,books;gc.collect()
  if year<2026:parts.append((X,h,b,counts));del X,h,b,counts;continue
  train=[np.concatenate([z[i] for z in parts]) for i in range(4)];del parts;gc.collect()
  print('FIT',len(train[3]),len(train[1]),flush=True);model=fit(*train);del train;gc.collect()
  starts=np.r_[0,np.cumsum(counts[:-1],dtype=np.int64)]
  pc=softmax(b+model.predict(X,num_threads=4),starts,counts)
  raw_nll=float(-np.sum(h*b)/len(counts));cross_nll=float(-np.sum(h*log(pc))/len(counts))
  # Match the verified forward 2026 replay; the production CORE version is distinct.
  assert abs(cross_nll-2.625777484567593)<1e-6, cross_nll
  print('2026 FORWARD',raw_nll,cross_nll,flush=True)
finally:P.close()
def encode_tree(tree):
 nodes=[]
 def walk(d):
  i=len(nodes);nodes.append(None)
  if 'leaf_value' in d:nodes[i]=[float(d['leaf_value'])]
  else:
   assert d['decision_type']=='<='
   assert d['missing_type'] in ('None','NaN'),d['missing_type']
   l=walk(d['left_child']);r=walk(d['right_child'])
   nodes[i]=[int(d['split_feature']),float(d['threshold']),int(bool(d['default_left'])),int(d['missing_type']=='NaN'),l,r]
  return i
 walk(tree);return nodes
trees=[encode_tree(t['tree_structure']) for t in model.dump_model()['tree_info']]
meta=dict(version='cross-forward-2026-v1',features=int(model.num_feature()),trees=trees,training_years=[2022,2023,2024,2025],training_races=sum(x['races'] for x in coverage if x['year']<2026),holdout=dict(year=2026,races=int(len(counts)),raw_nll=raw_nll,cross_nll=cross_nll),scope='historical CORE-family cross calibration; not exact deployed CORE v1.1, reference transfer only; 2026 verified archive odds subset; no per-race odds exported')
json.dump(meta,open(a.out/'trio-cross-model-v1.json','w'),separators=(',',':'),allow_nan=False)
# Synthetic test vectors include line formation, varied missing features and odds. No archived prices.
fixtures=[]
for n in (5,7,9):
 cars=list(range(1,n+1));k=outcomes(n,'trio');q=norm(np.arange(1,len(k)+1,dtype=float)**1.2);line=[i//3 for i in range(n)];role=[i%3+1 for i in range(n)]
 card={str(c):{f:float((c+1)*(i+2)%17+1) for i,f in enumerate(FIELDS)} for c in cars}
 card['2']['age']=None
 r=dict(n=n,cars=cars,q=q,role=role,line=line,id='3800000000000000',grade='F1',phase='特選',card=card)
 x,q,_=features(r);o=np.round(np.linspace(3,199,len(k))[::-1],1);m=norm(1/o);rank=np.argsort(np.argsort(-m,kind='stable'),kind='stable')/len(m)
 X=np.concatenate([x,np.stack([log(m),log(q)-log(m),rank,np.full(len(q),1/(1/o).sum())],1).astype(np.float32)],axis=1)
 pred=model.predict(X,num_threads=4);prob=softmax(log(q).astype(np.float32)+pred,np.array([0]),np.array([len(q)]))
 fixtures.append(dict(cars=cars,lines=[[cars[i] for i in range(n) if line[i]==j] for j in sorted(set(line))],id=r['id'],type=r['phase'],trioGrade=r['grade'],riders=card,q=q.tolist(),odds=o.tolist(),p=prob.tolist()))
json.dump(fixtures,open(a.out/'cross-parity-fixtures.json','w'),separators=(',',':'),allow_nan=False)
json.dump(dict(coverage=coverage,holdout=meta['holdout'],feature_count=meta['features'],trees=len(trees),price_audit=dict(P.audit)),open(a.out/'export-audit.json','w'),indent=2)
print('EXPORT OK',meta['features'],len(trees))
