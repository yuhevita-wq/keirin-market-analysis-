"""Odds-independent ticket level residual probability model + fixed selector market discrepancy audit.
No odds in fitting or model inputs; no per-ticket odds persisted. All-year cached frozen probabilities.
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
 return lgb.train(dict(objective=objective,metric='None',learning_rate=.07,num_leaves=15,max_depth=4,min_data_in_leaf=1000,lambda_l2=25,num_threads=4,verbosity=-1,seed=2027,force_col_wise=True),ds,num_boost_round=90)
cache={};models={};quality=[]
for year in YEARS:
 x=[];y=[];b=[];counts=[]
 for r in rows(year):
  f,q,_=features(r);h=np.zeros(len(q),np.float32);h[r['hit']]=1;x.append(f);y.append(h);b.append(log(q).astype(np.float32));counts.append(len(q))
 X=np.concatenate(x);Y=np.concatenate(y);B=np.concatenate(b);C=np.array(counts,dtype=np.int32);del x,y,b,counts;gc.collect()
 starts=np.r_[0,np.cumsum(C[:-1],dtype=np.int64)]
 if year>=2023:
  # Earlier year(s) only; frozen base 2021 is in-sample and excluded from residual fit.
  parts=[cache[t] for t in range(2022,year)];train=[np.concatenate([v[i] for v in parts]) for i in range(4)];m=fit(*train);del train;gc.collect();models[year]=m;m.save_model(str(a.out/f'independent_ticket_{year}.txt'))
 else:m=None
 raw=np.exp(B);p=softmax(B+(m.predict(X,num_threads=4) if m else 0),starts,C)
 quality.append(dict(year=year,races=len(C),tickets=len(Y),raw_nll=float(-np.sum(Y*log(raw))/len(C)),new_nll=float(-np.sum(Y*log(p))/len(C)),raw_brier=float(np.sum((Y-raw)**2)/len(C)),new_brier=float(np.sum((Y-p)**2)/len(C))))
 print('TICKET MODEL',quality[-1],flush=True)
 if 2022<=year<2026:cache[year]=(X,Y,B,C)
 del X,Y,B,C,raw,p;gc.collect()
pd.DataFrame(quality).to_csv(a.out/'ticket_probability_metrics.csv',index=False);del cache;gc.collect()
# Only now access odds. Inverse price normalized is a market share proxy, not ground truth.
from prices_full import Prices
P=Prices(Path('.'),'trio');proc=subprocess.Popen(['node',str(a.rush/'full_guard_run.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
# Aggregate without writing plaintext odds or individual market rows.
market=defaultdict(lambda:np.zeros(9));forms=[];coverage=[]
def bucket(x,edges):return int(np.searchsorted(edges,x,side='right'))
def observe(year,scope,q,p,o,h,structure,ix):
 inv=1/o;share=inv/inv.sum();rank=np.argsort(np.argsort(o,kind='stable'),kind='stable')/len(o)
 for i in ix:
  k=(year,scope,bucket(o[i],[5,10,20,40,80,160,320]),bucket(q[i]/share[i],[.5,.8,1,1.25,2,4]),int(structure[i]),bucket(rank[i],[.25,.5,.75]))
  market[k]+=np.array([1,h[i],q[i],p[i],share[i],q[i]*o[i],p[i]*o[i],h[i]*o[i],1/inv.sum()])
try:
 for year in YEARS:
  rr=list(rows(year));wanted={r['id']:(r['day'],r['cars'],r['finish']) for r in rr};books=P.load(year,wanted);matched=0;model=models.get(year)
  for r in rr:
   if r['id'] not in books:continue
   X,q,structure=features(r);p=norm(q*np.exp(np.clip(model.predict(X,num_threads=1),-30,30))) if model else q;h=np.zeros(len(q));h[r['hit']]=1;o=np.round(np.asarray(books[r['id']],float),1)
   observe(year,'all',q,p,o,h,structure,range(len(q)))
   if not r['card']:continue
   keys=['-'.join(str(r['cars'][j]) for j in v) for v in outcomes(r['n'],'trio')];req=dict(id=r['id'],phase=r['phase'],grade=r['grade'],card=r['card'],keys=keys,odds=dict(zip(keys,map(float,o))),core=q.tolist());proc.stdin.write(json.dumps(req,allow_nan=False)+'\n');proc.stdin.flush();v=json.loads(proc.stdout.readline())
   if 'error' in v:continue
   matched+=1
   for policy,z in v['guard'].items():
    ix=np.array(z['ix'],int);w=1/o[ix] if z['mode']=='dutch' else np.ones(len(ix));w/=w.sum();pay=w*o[ix];raw_mass=q[ix].sum();new_mass=p[ix].sum();raw_ev=np.dot(q[ix],pay);new_ev=np.dot(p[ix],pay);assert abs(raw_ev-z['coreEV'])<1e-6
    forms.append(dict(year=year,policy=policy,family=z['family'],points=len(ix),hit=int(h[ix].sum()),raw_mass=raw_mass,new_mass=new_mass,raw_ev=raw_ev,new_ev=new_ev,mass_only_ev=raw_ev*new_mass/raw_mass,actual_roi=np.dot(h[ix],pay),market_mass=(1/o[ix]).sum()/(1/o).sum(),market_ev=1/(1/o).sum()))
    observe(year,policy,q,p,o,h,structure,ix)
   if matched%5000==0:print('MATCHED',year,matched,flush=True)
  coverage.append(dict(year=year,races=len(rr),price_races=len(books),selector_races=matched));print('COVERAGE',coverage[-1],flush=True);del rr,books;gc.collect()
finally:P.close();proc.stdin.close();assert proc.wait()==0
pd.DataFrame(coverage).to_csv(a.out/'coverage.csv',index=False)
cols=['year','scope','odds_band','raw_market_ratio_band','same_line_pairs','market_rank_band'];values=['tickets','hits','raw_q_sum','new_q_sum','market_share_sum','raw_ev_sum','new_ev_sum','real_pay_sum','market_ev_sum']
md=pd.DataFrame([(*k,*v) for k,v in market.items()],columns=cols+values);md.to_csv(a.out/'market_disagreement_structure.csv',index=False)
for key in ['odds_band','raw_market_ratio_band','same_line_pairs']:
 md.groupby(['year','scope',key])[values].sum().reset_index().to_csv(a.out/f'market_{key}.csv',index=False)
d=pd.DataFrame(forms);d['split']=np.where(d.year>=2023,'forward',np.where(d.year==2021,'development','initial'));edges=[0,.5,.7,.9,1,1.2,1.4,1.8,2.5,4,np.inf];d['raw_band']=pd.cut(d.raw_ev,edges,right=False);d['new_band']=pd.cut(d.new_ev,edges,right=False)
for keys,name in [(['split','policy','raw_band'],'fixed_raw_ev'),(['split','policy','new_band'],'recalibrated_ev'),(['year','policy','new_band'],'year_recalibrated_ev'),(['year','policy','family'],'family'),(['year','policy'],'year_metrics')]:
 g=d.groupby(keys,observed=True).agg(races=('hit','size'),hits=('hit','sum'),raw_mass=('raw_mass','mean'),new_mass=('new_mass','mean'),actual_p=('hit','mean'),raw_ev=('raw_ev','mean'),mass_only_ev=('mass_only_ev','mean'),new_ev=('new_ev','mean'),actual_roi=('actual_roi','mean'),market_mass=('market_mass','mean'),market_ev=('market_ev','mean')).reset_index();g.to_csv(a.out/f'{name}.csv',index=False)
 print(name,g.to_string(index=False),flush=True)
json.dump(dict(scope='historical CORE-family only, not exact deployed CORE; frozen raw selection; odds not used in independent residual learning; 2021 development, 2022 initial fit, 2023+ expanding prior-year residual; market gaps descriptive not causal; final prices retrospective',odds_edges=[5,10,20,40,80,160,320],ratio_edges=[.5,.8,1,1.25,2,4],market_rank_edges=[.25,.5,.75]),open(a.out/'config.json','w'))
