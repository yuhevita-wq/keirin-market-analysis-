"""Final optimizer curse audit: faithfully replay guard on raw and cross-calibrated probabilities; all eligible formations and matched alternatives.
Market only in diagnostic comparison, never production. No per-ticket odds persisted.
"""
import argparse,gzip,pickle,json,hashlib,subprocess,gc,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,pandas as pd,lightgbm as lgb
from forms import outcomes
A=argparse.ArgumentParser();A.add_argument('--frozen',type=Path,required=True);A.add_argument('--rush',type=Path,required=True);A.add_argument('--out',type=Path,required=True);a=A.parse_args();a.out.mkdir(parents=True,exist_ok=True)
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
from scipy.sparse import csr_matrix
from collections import defaultdict
P=Prices(Path('.'),'trio')
proc=subprocess.Popen(['node',str(a.rush/'optimizer_guard.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
# The exact production enumeration, deduplicated. No maximum width restriction.
rawcat=json.loads(subprocess.check_output(['node','--input-type=module','-e',"import {candidates} from './trio_selector.mjs'; console.log(JSON.stringify(Object.fromEntries([5,6,7,8,9].map(n=>[n,candidates(n)]))))"],cwd=a.rush,text=True))
catalog={}
for n,cs in rawcat.items():
 n=int(n);width=np.array([len(c['ix']) for c in cs],int);starts=np.r_[0,np.cumsum(width[:-1],dtype=np.int64)];indices=np.array([i for c in cs for i in c['ix']],int);matrix=csr_matrix((np.ones(len(indices)),indices,np.r_[starts,len(indices)]),shape=(len(cs),math.comb(n,3)))
 catalog[n]=(matrix,width,starts,indices,np.array([c['family'] for c in cs]),{tuple(c['ix']):i for i,c in enumerate(cs)})
 print('CATALOG',n,len(cs),flush=True)
EV_EDGES=[0,.5,.7,.9,1,1.2,1.4,1.8,2.5,4]
COUNT_EDGES=[5,20,100,500,2000,10000]
pool=defaultdict(lambda:np.zeros(7));select=[];coverage=[];metrics=[];cache={}
def pool_stats(year,method,mode,n,eligible,cross_ev,raw_ev,actual):
 ids=np.flatnonzero(eligible)
 if not len(ids):return
 v=cross_ev[ids];u=actual[ids];r=raw_ev[ids];b=np.searchsorted(EV_EDGES,v,side='right')-1;cb=np.searchsorted(COUNT_EDGES,len(ids),'right')
 for k in np.unique(b):
  mask=b==k;ct=int(mask.sum())
  # equal race weight among races with candidates in same band, plus candidate-weighted totals
  pool[(year,method,mode,n,int(cb),int(k))]+=np.array([1,ct,v[mask].sum(),u[mask].sum(),r[mask].sum(),v[mask].mean(),u[mask].mean()])
def record(year,r,mode,method,idx,eligible,ce,re,y,width,fam):
 ids=np.flatnonzero(eligible);assert idx in ids
 # Close non-selected comparator from exact same race, width, family and EV (±0.05).
 # Deterministic closest EV, tie by index; never use realized outcome to match.
 others=ids[(ids!=idx)&(width[ids]==width[idx])&(fam[ids]==fam[idx])&(np.abs(ce[ids]-ce[idx])<=.05)]
 if len(others):j=others[np.argmin(np.abs(ce[others]-ce[idx]))];match_ev=ce[j];match_roi=y[j]
 else:match_ev=match_roi=np.nan
 select.append(dict(year=year,day=r['day'],mode=mode,method=method,n=r['n'],family=fam[idx],points=width[idx],candidates=len(ids),cross_ev=ce[idx],raw_ev=re[idx],actual_roi=y[idx],pool_ev=ce[ids].mean(),pool_roi=y[ids].mean(),match_ev=match_ev,match_roi=match_roi))
try:
 for year in YEARS:
  rr=list(rows(year));wanted={r['id']:(r['day'],r['cars'],r['finish']) for r in rr};books=P.load(year,wanted)
  if year>=2023:
   parts=[cache[t] for t in range(2022,year)];train=[np.concatenate([z[i] for z in parts]) for i in range(4)]
   print('FIT CROSS',year,len(train[3]),len(train[1]),flush=True);model=fit(*train);del train;gc.collect()
  else:model=None
  xx=[];hh=[];bb=[];qq=[];oo=[];cc=[];kept=[]
  for r in rr:
   if r['id'] not in books:continue
   x,q,_=features(r);o=np.round(np.asarray(books[r['id']],float),1);m=norm(1/o);market_rank=np.argsort(np.argsort(-m,kind='stable'),kind='stable')/len(m)
   extra=np.stack([log(m),log(q)-log(m),market_rank,np.full(len(q),1/(1/o).sum())],1).astype(np.float32)
   X=np.concatenate([x,extra],axis=1);h=np.zeros(len(q),np.float32);h[r['hit']]=1
   xx.append(X);hh.append(h);bb.append(log(q).astype(np.float32));qq.append(q);oo.append(o);cc.append(len(q));kept.append(r)
  X=np.concatenate(xx);h=np.concatenate(hh);b=np.concatenate(bb);q=np.concatenate(qq);o=np.concatenate(oo);counts=np.array(cc,np.int32)
  del xx,hh,bb,qq,oo,cc;gc.collect()
  starts=np.r_[0,np.cumsum(counts[:-1],dtype=np.int64)];p=softmax(b+model.predict(X,num_threads=4),starts,counts) if model else q
  # Compare against previous cross-calibration report to verify exact refit.
  met=dict(year=year,races=len(counts),raw_nll=float(-np.sum(h*log(q))/len(counts)),cross_nll=float(-np.sum(h*log(p))/len(counts)))
  metrics.append(met);print('MODEL',met,flush=True)
  matched=0;reject=Counter()
  for j,r in enumerate(kept):
   if not r['card']:reject['card']+=1;continue
   start=int(starts[j]);stop=start+int(counts[j]);qi=q[start:stop];pi=p[start:stop];oi=o[start:stop];hi=h[start:stop]
   keys=['-'.join(str(r['cars'][k]) for k in v) for v in outcomes(r['n'],'trio')]
   req=dict(id=r['id'],phase=r['phase'],grade=r['grade'],card=r['card'],keys=keys,odds=dict(zip(keys,map(float,oi))),core=qi.tolist(),cross=pi.tolist())
   proc.stdin.write(json.dumps(req,allow_nan=False)+'\n');proc.stdin.flush();v=json.loads(proc.stdout.readline())
   if 'error' in v:reject[v['error']]+=1;continue
   matched+=1;base=np.asarray(v['rush']['formation']['ix'],int);assert len(base)==6
   M,width,starts_ix,idx,fam,lookup=catalog[r['n']]
   vals=M@np.stack([qi,pi,1/oi,qi*oi,pi*oi,hi,hi*oi],1)
   mino=np.minimum.reduceat(oi[idx],starts_ix);co=1/vals[:,2]
   for mode,key in [('flat','flex_flat_core'),('dutch','flex_dutch_rush')]:
    if mode=='flat':gate=mino>width+1e-6;re=vals[:,3]/width;ce=vals[:,4]/width;y=vals[:,6]/width
    else:gate=co>1+1e-6;re=vals[:,0]*co;ce=vals[:,1]*co;y=vals[:,5]*co
    old=gate&(vals[:,0]+1e-6>=qi[base].sum());new=gate&(vals[:,1]+1e-6>=pi[base].sum())
    pool_stats(year,'raw_pool',mode,r['n'],old,ce,re,y);pool_stats(year,'cross_pool',mode,r['n'],new,ce,re,y)
    for method,eligible,g in [('fixed_raw_selection',old,v['guard']),('cross_reselected',new,v['crossGuard'])]:
     z=g.get(key)
     if z is None:assert not eligible.any();continue
     ix=lookup[tuple(sorted(z['ix']))];assert eligible[ix]
     assert abs((re if method=='fixed_raw_selection' else ce)[ix]-z['coreEV'])<1e-6
     record(year,r,mode,method,ix,eligible,ce,re,y,width,fam)
    if new.any():
     # Stress test: maximize cross EV itself (different from current dutch RUSH objective).
     ids=np.flatnonzero(new);ix=int(ids[np.argmax(ce[ids])]);record(year,r,mode,'cross_max_ev_stress',ix,new,ce,re,y,width,fam)
   if matched%5000==0:print('MATCHED',year,matched,flush=True)
  coverage.append(dict(year=year,eligible=len(rr),priced=len(kept),selector=matched,exclude=dict(reject)));print('COVERAGE',coverage[-1],flush=True)
  pd.DataFrame(metrics).to_csv(a.out/'cross_model_replay.csv',index=False);json.dump(coverage,open(a.out/'coverage.json','w'))
  if 2022<=year<2026:cache[year]=(X,h,b,counts)
  del rr,kept,books,X,h,b,q,o,p,counts;gc.collect()
finally:P.close();proc.stdin.close();assert proc.wait()==0
pc=pd.DataFrame([(*k,*v) for k,v in pool.items()],columns=['year','pool','mode','n','candidate_count_bin','ev_bin','race_band_count','candidates','sum_cross_ev','sum_real','sum_raw_ev','sum_race_mean_ev','sum_race_mean_real'])
pc.to_csv(a.out/'all_candidate_grid.csv',index=False)
d=pd.DataFrame(select);d['split']=np.where(d.year>=2023,'forward',np.where(d.year==2021,'development','initial'));d['ev_band']=pd.cut(d.cross_ev,[*EV_EDGES,np.inf],right=False);d['candidate_count_bin']=np.searchsorted(COUNT_EDGES,d.candidates,side='right');d['error']=d.cross_ev-d.actual_roi;d['pool_error']=d.pool_ev-d.pool_roi;d['delta_pool']=d.error-d.pool_error;d['match_error']=d.match_ev-d.match_roi;d['delta_match']=d.error-d.match_error
# Cluster by day: variance of mean residual; no i.i.d. ticket assumption, no selection on outcome.
def stats(g):
 n=len(g);res=dict(races=n,avg_candidates=g.candidates.mean(),avg_points=g.points.mean(),raw_ev=g.raw_ev.mean(),cross_ev=g.cross_ev.mean(),actual_roi=g.actual_roi.mean(),error=g.error.mean(),pool_ev=g.pool_ev.mean(),pool_roi=g.pool_roi.mean(),delta_pool=g.delta_pool.mean(),matched=len(g.dropna(subset=['match_ev'])),match_ev=g.match_ev.mean(),match_roi=g.match_roi.mean(),delta_match=g.delta_match.mean())
 for col in ['error','delta_pool','delta_match']:
  z=g[['day',col]].dropna();N=len(z);mu=z[col].mean();s=(z[col]-mu).groupby(z.day).sum();D=len(s);se=np.sqrt((s*s).sum()*D/(D-1))/N if D>1 else np.nan
  res[col+'_ci_low']=mu-1.96*se;res[col+'_ci_high']=mu+1.96*se
 return pd.Series(res)
for keys,name in [(['year','mode','method'],'selected_year'),(['split','mode','method','ev_band'],'selected_ev'),(['split','mode','method','candidate_count_bin'],'selected_candidate_count'),(['split','mode','method','n','candidate_count_bin'],'selected_field_count'),(['split','mode','method','ev_band','candidate_count_bin'],'selected_joint'),(['split','mode','method'],'selected_summary')]:
 out=d.groupby(keys,observed=True).apply(stats,include_groups=False).reset_index();out.to_csv(a.out/(name+'.csv'),index=False)
 if name=='selected_summary':print(out.to_string(index=False),flush=True)
json.dump(dict(scope='2021-26 historical CORE-family, not exact deployed CORE; 2021 development, 2022 initial, 2023+ prior-year expanding cross; all archived verified odds, no live snapshots; raw selection frozen and cross-reselected diagnostic; cross-max EV stress not existing dutch RUSH policy; exact all candidate enumeration; close comparator same race, family, width and EV ±.05; uncertainty day-clustered; no production change',ev_edges=EV_EDGES,candidate_count_edges=COUNT_EDGES),open(a.out/'config.json','w'))
