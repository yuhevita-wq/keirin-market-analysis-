"""Cross-calibration: compare frozen independent probabilities against market-conditioned diagnostic on strict year-forward folds.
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
P=Prices(Path('.'),'trio')
proc=subprocess.Popen(['node',str(a.rush/'full_guard_run.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
Q_EDGES=[.0005,.001,.002,.005,.01,.02,.04,.08,.12,.18,.25,.4]
R_EDGES=[.5,.8,1,1.25,1.5,2,3,4]
M_EDGES=[.005,.01,.02,.04,.08,.12,.2,.4]
EV_EDGES=[0,.5,.7,.9,1,1.2,1.4,1.8,2.5,4,np.inf]
cache={};metrics=[];coverage=[];grid=[];form_results=[];summary=[]
def aggregate(year,scope,q,pi,pc,m,h,o,fields,structures,grades):
 d=pd.DataFrame(dict(year=year,scope=scope,q_bin=np.searchsorted(Q_EDGES,q,side='right'),ratio_bin=np.searchsorted(R_EDGES,q/m,side='right'),market_bin=np.searchsorted(M_EDGES,m,side='right'),n=fields,same_line_pairs=structures,grade=grades,count=np.ones(len(q),np.int32),hit=h,raw=q,independent=pi,cross=pc,market=m,raw_ev=q*o,ind_ev=pi*o,cross_ev=pc*o,real=h*o))
 g=d.groupby(['year','scope','q_bin','ratio_bin','market_bin','n','same_line_pairs','grade'],observed=True)[['count','hit','raw','independent','cross','market','raw_ev','ind_ev','cross_ev','real']].sum().reset_index()
 grid.append(g)
def diagnostics(year,scope,q,pi,pc,m,h,starts,counts):
 # Scores per entire race, paired sampling unit is race, not individual combination.
 vectors={}
 for name,p in [('raw',q),('independent_diagnostic',pi),('cross_diagnostic',pc),('market',m)]:
  nll=np.add.reduceat(-h*log(p),starts)
  brier=np.add.reduceat((p-h)**2,starts)
  metrics.append(dict(year=year,scope=scope,method=name,races=len(counts),tickets=len(h),nll=nll.mean(),brier=brier.mean()))
  vectors[name]=(nll,brier)
 if year>=2023:
  x=vectors['independent_diagnostic'][0]-vectors['cross_diagnostic'][0]
  y=vectors['independent_diagnostic'][1]-vectors['cross_diagnostic'][1]
  se=lambda z:float(z.std(ddof=1)/np.sqrt(len(z)))
  summary.append(dict(year=year,races=len(counts),nll_gain=x.mean(),nll_se=se(x),brier_gain=y.mean(),brier_se=se(y),nll_gain_ci95_low=x.mean()-1.96*se(x),nll_gain_ci95_high=x.mean()+1.96*se(x)))
try:
 for year in YEARS:
  rr=list(rows(year));wanted={r['id']:(r['day'],r['cars'],r['finish']) for r in rr};books=P.load(year,wanted)
  # Both diagnostic models use exactly the same earlier races/labels and architecture.
  # 2021 base predictions were in-sample, so excluded from diagnostic training.
  if year>=2023:
   parts=[cache[t] for t in range(2022,year)]
   train=[np.concatenate([z[i] for z in parts]) for i in range(4)]
   XX,H,B,CC=train
   print('FIT DIAGNOSTIC',year,len(CC),len(H),flush=True)
   neutral=fit(np.ascontiguousarray(XX[:,:-4]),H,B,CC)
   cross=fit(XX,H,B,CC)
   del train,XX,H,B,CC;gc.collect()
  else:neutral=cross=None
  xx=[];hh=[];bb=[];qq=[];oo=[];mm=[];nn=[];ss=[];gg=[];cc=[];kept=[]
  for r in rr:
   if r['id'] not in books:continue
   x,q,same=features(r);o=np.round(np.asarray(books[r['id']],float),1);m=norm(1/o)
   market_rank=np.argsort(np.argsort(-m,kind='stable'),kind='stable')/len(m)
   extra=np.stack([log(m),log(q)-log(m),market_rank,np.full(len(q),1/(1/o).sum())],1).astype(np.float32)
   X=np.concatenate([x,extra],axis=1);h=np.zeros(len(q),np.float32);h[r['hit']]=1
   xx.append(X);hh.append(h);bb.append(log(q).astype(np.float32));qq.append(q);oo.append(o);mm.append(m);nn.append(np.full(len(q),r['n'],np.int8));ss.append(same.astype(np.int8));gg.append(np.repeat(str(r['grade']),len(q)));cc.append(len(q));kept.append(r)
  X=np.concatenate(xx);h=np.concatenate(hh);b=np.concatenate(bb);q=np.concatenate(qq);o=np.concatenate(oo);m=np.concatenate(mm);n=np.concatenate(nn);s=np.concatenate(ss);g=np.concatenate(gg);counts=np.array(cc,np.int32)
  del xx,hh,bb,qq,oo,mm,nn,ss,gg,cc;gc.collect()
  starts=np.r_[0,np.cumsum(counts[:-1],dtype=np.int64)]
  pi=softmax(b+(neutral.predict(np.ascontiguousarray(X[:,:-4]),num_threads=4)),starts,counts) if neutral else q;pc=softmax(b+cross.predict(X,num_threads=4),starts,counts) if cross else q
  diagnostics(year,'all',q,pi,pc,m,h,starts,counts)
  aggregate(year,'all',q,pi,pc,m,h,o,n,s,g)
  # Use original raw independent selector, no re-selection by diagnostic output or outcome.
  sel=defaultdict(list);matched=0
  for j,r in enumerate(kept):
   if not r['card']:continue
   start=int(starts[j]);stop=start+int(counts[j]);ixall=np.arange(start,stop)
   keys=['-'.join(str(r['cars'][k]) for k in v) for v in outcomes(r['n'],'trio')]
   req=dict(id=r['id'],phase=r['phase'],grade=r['grade'],card=r['card'],keys=keys,odds=dict(zip(keys,map(float,o[ixall]))),core=q[ixall].tolist())
   proc.stdin.write(json.dumps(req,allow_nan=False)+'\n');proc.stdin.flush();v=json.loads(proc.stdout.readline())
   if 'error' in v:continue
   matched+=1
   for policy,z in v['guard'].items():
    ix=start+np.asarray(z['ix'],int);w=1/o[ix] if z['mode']=='dutch' else np.ones(len(ix));w/=w.sum();pay=w*o[ix];raw_ev=np.dot(q[ix],pay)
    assert abs(raw_ev-z['coreEV'])<1e-6
    form_results.append(dict(year=year,policy=policy,family=z['family'],points=len(ix),raw_p=q[ix].sum(),ind_p=pi[ix].sum(),cross_p=pc[ix].sum(),market_p=m[ix].sum(),hit=h[ix].sum(),raw_ev=raw_ev,ind_ev=np.dot(pi[ix],pay),cross_ev=np.dot(pc[ix],pay),actual_roi=np.dot(h[ix],pay)))
    sel[policy].extend(ix.tolist())
   if matched%5000==0:print('MATCHED',year,matched,flush=True)
  for policy,ix0 in sel.items():
   ix=np.asarray(ix0,int);aggregate(year,policy,q[ix],pi[ix],pc[ix],m[ix],h[ix],o[ix],n[ix],s[ix],g[ix])
  coverage.append(dict(year=year,eligible=len(rr),prices=len(kept),selector=matched,tickets=len(h)))
  print('YEAR',coverage[-1],metrics[-4:],summary[-1:] if year>=2023 else [],flush=True)
  pd.DataFrame(metrics).to_csv(a.out/'scores.csv',index=False);pd.DataFrame(summary).to_csv(a.out/'paired_race_score_gain.csv',index=False);pd.DataFrame(coverage).to_csv(a.out/'coverage.csv',index=False)
  if 2022<=year<2026:cache[year]=(X,h,b,counts)
  del rr,kept,books,X,h,b,o,m,n,s,g,counts,q,pi,pc,sel;gc.collect()
finally:P.close();proc.stdin.close();assert proc.wait()==0
d=pd.concat(grid,ignore_index=True);cols=['count','hit','raw','independent','cross','market','raw_ev','ind_ev','cross_ev','real']
d.to_csv(a.out/'conditional_cells.csv',index=False)
for keys,name in [(['year','scope','q_bin','ratio_bin'],'probability_market_grid'),(['year','scope','q_bin','ratio_bin','same_line_pairs'],'line_grid'),(['year','scope','ratio_bin'],'ratio_grid'),(['year','scope','q_bin'],'marginal_probability_grid')]:
 d.groupby(keys,observed=True)[cols].sum().reset_index().to_csv(a.out/(name+'.csv'),index=False)
df=pd.DataFrame(form_results);df['split']=np.where(df.year>=2023,'forward',np.where(df.year==2021,'development','initial'))
for v in ['raw','ind','cross']:
 df[v+'_band']=pd.cut(df[v+'_ev'],EV_EDGES,right=False)
 for dims,nm in [(['year','policy',v+'_band'],v+'_annual_ev'),(['split','policy',v+'_band'],v+'_ev')]:
  result=df.groupby(dims,observed=True).agg(races=('hit','size'),raw_p=('raw_p','mean'),ind_p=('ind_p','mean'),cross_p=('cross_p','mean'),market_p=('market_p','mean'),actual_p=('hit','mean'),raw_ev=('raw_ev','mean'),ind_ev=('ind_ev','mean'),cross_ev=('cross_ev','mean'),actual_roi=('actual_roi','mean')).reset_index()
  result.to_csv(a.out/(nm+'.csv'),index=False)
df.groupby(['year','policy'],observed=True).agg(races=('hit','size'),raw_p=('raw_p','mean'),ind_p=('ind_p','mean'),cross_p=('cross_p','mean'),actual_p=('hit','mean'),raw_ev=('raw_ev','mean'),ind_ev=('ind_ev','mean'),cross_ev=('cross_ev','mean'),actual_roi=('actual_roi','mean')).reset_index().to_csv(a.out/'formation_year.csv',index=False)
json.dump(dict(q_edges=Q_EDGES,ratio_edges=R_EDGES,market_edges=M_EDGES,scope='historical CORE-family, not production exact',comparison='same prior priced races and same boosting architecture, independent diagnostic vs market-conditional diagnostic. Market only in diagnostic, not production. Frozen original selection, no re-selection. 2021 development, 2022 initial, 2023+ forward. CI paired by race; ignores serial dependence, descriptive. Final odds retrospective.'),open(a.out/'config.json','w'))
