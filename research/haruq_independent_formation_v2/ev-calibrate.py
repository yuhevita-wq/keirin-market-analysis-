import json,glob,itertools,math,os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.tree import DecisionTreeRegressor
P=Path(__file__).parent
rows=[json.loads(l) for f in sorted(P.glob('pred-*.jsonl')) for l in f.read_text().splitlines()]
assert len(rows)==8132
groups=['A級','S級','チャレンジ']
phases=['予選','選抜','二次予選','準決勝','決勝','初日特選','特選','敗者戦']
X=[];qs=[];ys=[];ri=[];ends=[0]
for i,r in enumerate(rows):
 q=np.array(r['q']);assert abs(q.sum()-1)<1e-7
 cs=list(itertools.combinations(range(len(r['cars'])),3));assert len(cs)==len(q)
 rank=np.argsort(np.argsort(-q,kind='stable'),kind='stable')/(len(q)-1)
 entropy=-np.sum(q*np.log(q))/np.log(len(q))
 g,_,p=r['group'].partition(' / ')
 for j,c in enumerate(cs):
  ln=[r['line'][x] for x in c]; roles=[r['role'][x] for x in c]
  X.append([np.log(q[j]),rank[j],len(r['cars']),entropy,q.max(),r['grade'],*[int(g==k) for k in groups],*[int(p==k) for k in phases],len(set(ln)),sum(k==1 for k in roles),sum(k==2 for k in roles),sum(k>=3 for k in roles),sum(len(k.split('-'))==1 for k in ln)])
  qs.append(q[j]);ys.append(int(j==r['hit']));ri.append(i)
 ends.append(len(qs))
X=np.asarray(X,dtype=np.float32);q=np.asarray(qs);y=np.asarray(ys);ri=np.asarray(ri);ends=np.array(ends)
months=np.array([r['date'][:7] for r in rows]); train=months<='2026-07'; val=months=='2026-08';test=months>='2026-09'
assert train.sum()==3634 and val.sum()==1798 and test.sum()==2700
def soft(z):
 mx=np.maximum.reduceat(z,ends[:-1]);a=np.exp(z-mx[ri]);return a/np.add.reduceat(a,ends[:-1])[ri]
def nll(p,m):return -np.log(np.maximum(p[y.astype(bool)&m[ri]],1e-15)).mean()
def brier(p,m):return np.add.reduceat((p-y)**2,ends[:-1])[m].mean()
def ece(p,m):
 pp=p[m[ri]];yy=y[m[ri]]
 cuts=[0,.001,.002,.005,.01,.02,.04,.08,.12,.20,.30,.5,1.00001]
 b=np.searchsorted(cuts,pp,side='right')-1
 err=np.bincount(b,weights=pp-yy,minlength=len(cuts)-1)
 return np.abs(err).sum()/len(pp)
def tempfit(mask):
 return minimize_scalar(lambda a:nll(soft(np.log(q)*a),mask),bounds=(.5,1.6),method='bounded').x
a=tempfit(train);preds={'raw':q,'temperature':soft(np.log(q)*a)}
# Grouped categorical boosting: gradient y-p, diagonal Hessian p(1-p).
# Keep one probability distribution per race; never include prices or returns.
z=np.log(q);trees=[];mask=train[ri];params={'learning_rate':.07,'max_depth':2,'min_samples_leaf':400,'lambda':20}
def dump(t):
 return {'feature':t.feature.tolist(),'threshold':t.threshold.tolist(),'left':t.children_left.tolist(),'right':t.children_right.tolist(),'value':t.value[:,0,0].tolist()}
for k in range(80):
 p=soft(z);grad=y-p;h=np.maximum(p*(1-p),1e-5)
 tree=DecisionTreeRegressor(max_depth=params['max_depth'],min_samples_leaf=params['min_samples_leaf'],random_state=15)
 tree.fit(X[mask],grad[mask]/h[mask],sample_weight=h[mask]);leaf=tree.apply(X)
 # Newton values with L2 penalty, computed only on training races.
 for l in np.unique(leaf):
  a0=(leaf==l)&mask;tree.tree_.value[l,0,0]=np.clip(grad[a0].sum()/(h[a0].sum()+params['lambda']),-1.,1.)
 z+=params['learning_rate']*tree.predict(X);trees.append(dump(tree.tree_))
 if k+1 in (10,20,40,80):preds[f'boost{k+1}']=soft(z)
# Freeze choice against August only. September/October are not used in selection.
metrics=[]
for name,p in preds.items():
 for s,m in [('fit',train),('validation',val),('holdout',test)]:
  metrics.append(dict(method=name,split=s,races=int(m.sum()),nll=nll(p,m),brier=brier(p,m),ece=ece(p,m)))
md=pd.DataFrame(metrics);md.to_csv(P/'metrics.csv',index=False);print(md.to_string(index=False))
best=min(preds,key=lambda name:nll(preds[name],val));print('selected',best,flush=True)
# All exact formation types represented: top-ranked by raw formation mass for each width and family.
# Selection intentionally fixed across probability variants. No odds available in this local check.
def formations(n):
 keys=list(itertools.combinations(range(n),3));ix={x:i for i,x in enumerate(keys)};sets={}
 def add(f,a):
  a=tuple(sorted(set(a))); 
  if len(a)>1:sets.setdefault(a,f)
 for a in itertools.combinations(range(n),2):
  oth=[k for k in range(n) if k not in a]
  for sz in range(2,len(oth)+1):
   for b in itertools.combinations(oth,sz):add('2axis',[ix[tuple(sorted((*a,x)))] for x in b])
 for a in range(n):
  oth=[k for k in range(n) if k!=a]
  for sz in range(3,len(oth)+1):
   for b in itertools.combinations(oth,sz):add('1axisbox',[ix[tuple(sorted((a,*x)))] for x in itertools.combinations(b,2)])
 for sz in range(3,n+1):
  for b in itertools.combinations(range(n),sz):add('box',[ix[x] for x in itertools.combinations(b,3)])
 for a in range(n):
  oth=[k for k in range(n) if k!=a]
  for sz in range(2,len(oth)-1):
   for A in itertools.combinations(oth,sz):
    rem=[k for k in oth if k not in A]
    for l in range(sz,len(rem)+1):
     for B in itertools.combinations(rem,l):add('cross',[ix[tuple(sorted((a,x,y)))] for x in A for y in B])
 out={}
 for a,f in sets.items():
  if len(a)<len(keys):out.setdefault((f,len(a)),[]).append(a)
 return {k:np.array(v,dtype=np.int16) for k,v in out.items()}
cache={n:formations(n) for n in range(5,10)}
stats=[];bands=[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.00001]
for i in np.flatnonzero(val|test):
 r=rows[i];sl=slice(ends[i],ends[i+1]);raw=q[sl];adj=preds[best][sl]
 for (family,width),sets in cache[len(r['cars'])].items():
  ix=sets[np.argmax(raw[sets].sum(1))];p0=raw[ix].sum();p1=adj[ix].sum();h=int(r['hit'] in ix)
  stats.append((r['date'][:7],family,width,p0,p1,h))
d=pd.DataFrame(stats,columns=['month','family','width','raw','calibrated','hit'])
d['raw_band']=pd.cut(d.raw,bands,right=False);d['split']=np.where(d.month=='2026-08','validation','holdout')
d['raw_brier']=(d.raw-d.hit)**2;d['cal_brier']=(d.calibrated-d.hit)**2
g=d.groupby(['split','raw_band'],observed=True).agg(count=('hit','size'),raw=('raw','mean'),calibrated=('calibrated','mean'),observed=('hit','mean'),raw_brier=('raw_brier','mean'),cal_brier=('cal_brier','mean'))
g.to_csv(P/'formation-bands.csv');print(g.to_string())
d.groupby(['split','family','width']).agg(count=('hit','size'),raw=('raw','mean'),calibrated=('calibrated','mean'),observed=('hit','mean'),raw_brier=('raw_brier','mean'),cal_brier=('cal_brier','mean')).to_csv(P/'formation-family.csv')
# Candidate probability bands on holdout, same original raw buckets.
b=np.array([0,.001,.002,.005,.01,.02,.04,.08,.12,.2,.3,1.00001])
m=test[ri]
t=pd.DataFrame({'band':pd.cut(q[m],b,right=False),'raw':q[m],'calibrated':preds[best][m],'observed':y[m]})
g=t.groupby('band',observed=True).agg(count=('observed','size'),raw=('raw','mean'),calibrated=('calibrated','mean'),observed=('observed','mean'));g.to_csv(P/'ticket-bands.csv');print(g.to_string())
spec={'method':best,'temperature_power':float(a),'trees':trees[:int(best[5:])] if best.startswith('boost') else [],'learning_rate':params['learning_rate'],'fit':'2026-06/07','validation':'2026-08','holdout':'2026-09/10','odds_used':False,'predictor':'actual public CORE v1.1 historical inference','metrics':metrics}
(P/'calibration.json').write_text(json.dumps(spec,ensure_ascii=False,separators=(',',':')))
# Export compact raw/adjusted predictions for restricted archive comparison.
with (P/'frozen-probabilities.jsonl').open('w') as f:
 labels=json.loads((P/'labels.json').read_text())
 for i,r in enumerate(rows):
  sl=slice(ends[i],ends[i+1])
  f.write(json.dumps({'id':r['id'],'day':r['date'],'cars':r['cars'],'finish':[r['cars'][j] for j in labels[r['id']]['y']],'q':q[sl].tolist(),'p':preds[best][sl].tolist(),'hit':r['hit'],'line':r['line']},separators=(',',':'))+'\n')
