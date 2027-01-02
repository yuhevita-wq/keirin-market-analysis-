"""All-year fixed selector audit. No plaintext odds or per-race prices written.
Probability recalibration uses outcomes plus odds-free formation features only.
"""
import sys,os,json,gzip,pickle,hashlib,subprocess,gc,argparse,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,pandas as pd,lightgbm as lgb
from forms import outcomes
from prices_full import Prices
A=argparse.ArgumentParser();A.add_argument('--out',type=Path,required=True);A.add_argument('--frozen',type=Path,required=True);A.add_argument('--rush',type=Path,required=True);a=A.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
Y=list(range(2021,2027))
def load(year):
 p=a.frozen/f'frozen-{year}'/'frozen.pkl.gz'
 config=json.loads((p.parent/'freeze_config.json').read_text())
 assert config['sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
 with gzip.open(p,'rb') as f:
  h=pickle.load(f);assert h['year']==year and h['odds_used'] is False
  rows=[]
  while (r:=pickle.load(f)) is not None:rows.append(r)
 assert len(rows)==config['races']
 return rows
# Construct the same structure library used in the frozen selector.
catalog=json.loads(subprocess.check_output(['node','--input-type=module','-e',"import {candidates} from './trio_selector.mjs';console.log(JSON.stringify(Object.fromEntries([5,6,7,8,9].map(n=>[n,candidates(n)]))))"],cwd=a.rush,text=True))
fams=['2軸','1軸BOX','1軸クロス','全BOX']
catalog={int(n):{f:[np.asarray(c['ix'],dtype=np.int16) for c in cs if c['family']==f] for f in fams} for n,cs in catalog.items()}
grades=['F2','F1','G3','G2','G1','GP']
phases=['予選','選抜','準決','決勝','一般','特選','初特']
def feat(r,ix,f):
 q=r['q'];p=q[ix].astype(float);mass=p.sum();n=r['n'];k=len(ix);combs=outcomes(n,'trio')[ix]
 chosen=np.unique(combs);roles=r['role'][chosen];lines=r['line'][chosen];known=np.isfinite(lines)
 # Width, structure, composition, relative q distribution, grade/stage only. NO odds, EV, payout, market or outcome.
 x=[mass,k,n,k/len(q),p.min(),p.max(),p.std(),np.sum(p*p)/max(mass*mass,1e-15),q.max(),-np.sum(q*np.log(np.maximum(q,1e-15))),len(chosen),len(set(combs[0]).intersection(*map(set,combs[1:]))),sum(roles==1),sum(roles==2),sum(roles>=3),int(known.sum()),len(np.unique(lines[known])),float(known.mean()),int(r['id'][:2])]
 x += [int(f==v) for v in fams]+[int(str(r['grade']).upper()==v) for v in grades]+[int(v in str(r['phase'])) for v in phases]
 return np.asarray(x,np.float32)
D=19+4+6+7
def neutral_year(rows,year):
 # Every race contributes outcome-labelled odds-free formations across all available families.
 # Select low/mid/high mass from a fixed-seed random sample of up to 24 forms per family.
 X=np.empty((len(rows)*12,D),np.float32);h=np.empty(len(X),np.float32);w=np.empty(len(X),np.float32);j=0
 for r in rows:
  rng=np.random.default_rng(int(r['id'][-12:])+year*10007)
  picks=[]
  for f,cs in catalog[r['n']].items():
   if not cs:continue
   ii=rng.choice(len(cs),min(24,len(cs)),replace=False)
   shortlist=sorted((cs[int(i)] for i in ii),key=lambda x:float(r['q'][x].sum()))
   for v in sorted(set([0,len(shortlist)//2,len(shortlist)-1])):picks.append((f,shortlist[v]))
  for f,ix in picks:
   X[j]=feat(r,ix,f);h[j]=int(r['hit'] in ix);w[j]=1/len(picks);j+=1
  assert picks
 return X[:j],h[:j],w[:j]
def logit(p):
 p=np.clip(p,1e-7,1-1e-7);return np.log(p)-np.log1p(-p)
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))
def fit(X,h,w):
 ds=lgb.Dataset(X,label=h,weight=w,init_score=logit(X[:,0]),free_raw_data=True)
 return lgb.train(dict(objective='binary',learning_rate=.05,num_leaves=7,max_depth=3,min_data_in_leaf=300,lambda_l2=30,verbosity=-1,num_threads=4,seed=2027,force_col_wise=True),ds,num_boost_round=80)
def predict(model,x):
 if model is None:return x[:,0].astype(float)
 return sigmoid(logit(x[:,0])+model.predict(x,raw_score=True,num_threads=4))
neutral={};neutral_models={};coverage=[];neutral_stats=[]
# No secret read or odds lookup in this phase. Neutral models are frozen before price access.
for year in Y:
 rows=load(year);X,h,w=neutral_year(rows,year);neutral[year]=(X,h,w)
 coverage.append(dict(year=year,probability_races=len(rows),neutral_examples=len(X),complete_cards=sum(r['card'] is not None for r in rows)))
 if year>=2023:
  prior=[neutral[y] for y in range(2022,year)]
  m=fit(*(np.concatenate([z[i] for z in prior]) for i in range(3)));neutral_models[year]=m
  p=predict(m,X);raw=X[:,0]
  neutral_stats.append(dict(year=year,races=len(rows),forms=len(X),raw_brier=float(np.average((h-raw)**2,weights=w)),neutral_brier=float(np.average((h-p)**2,weights=w))))
 print('ODDS-FREE PROBABILITY',year,len(rows),'forms',len(X),flush=True);del rows;gc.collect()
pd.DataFrame(coverage).to_csv(a.out/'probability_coverage.csv',index=False)
pd.DataFrame(neutral_stats).to_csv(a.out/'neutral_probability_metrics.csv',index=False)
del neutral;gc.collect()
# Only now may the authorized reader access archived prices, held in memory only.
p=Prices(Path('.'),'trio')
proc=subprocess.Popen(['node',str(a.rush/'full_guard_run.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
selected=[];Xsel=[];audit=[];price_audit={}
try:
 for year in Y:
  rows=load(year);by={r['id']:(r['day'],r['cars'],r['finish']) for r in rows}
  old=Counter(p.audit);books=p.load(year,by);price_audit[str(year)]=dict(Counter(p.audit)-old)
  reject=Counter();nmatched=0;by_month=Counter();all_month=Counter();priced_month=Counter()
  for r in rows:
   rid=r['id'];mm=r['day'][:7];all_month[mm]+=1
   if rid not in books:reject['no_verified_full_odds']+=1;continue
   priced_month[mm]+=1
   if not r['card']:reject['incomplete_card_or_line']+=1;continue
   o=np.round(np.asarray(books[rid],dtype=float),1);q=r['q'].astype(float);q/=q.sum();r['q']=q
   keys=['-'.join(str(r['cars'][j]) for j in v) for v in outcomes(r['n'],'trio')]
   req=dict(id=rid,phase=r['phase'],grade=r['grade'],card=r['card'],keys=keys,odds=dict(zip(keys,map(float,o))),core=q.tolist())
   proc.stdin.write(json.dumps(req,allow_nan=False)+'\n');proc.stdin.flush()
   v=json.loads(proc.stdout.readline())
   if 'error'in v:reject['selector:'+v['error']]+=1;continue
   nmatched+=1;by_month[mm]+=1
   for policy,z in v['guard'].items():
    ix=np.asarray(z['ix'],int);hit=int(r['hit'] in ix);mass=float(q[ix].sum());co=1/np.sum(1/o[ix])
    weights=(1/o[ix])*co if z['mode']=='dutch' else np.ones(len(ix))/len(ix)
    ev=float(np.dot(q[ix]*o[ix],weights));real=float(np.sum((ix==r['hit'])*o[ix]*weights))
    assert abs(ev-z['coreEV'])<1e-7 and abs(mass-z['coreP'])<1e-7
    Xsel.append(feat(r,ix,z['family']))
    selected.append(dict(year=year,month=mm,day=r['day'],policy=policy,family=z['family'],points=len(ix),raw_p=mass,hit=hit,raw_ev=ev,return_=real))
   if nmatched%2000==0:print('MATCHED',year,nmatched,flush=True)
  audit.append(dict(year=year,eligible=len(rows),verified_price_races=len(books),matched_selector=nmatched,exclusions=dict(reject),months={m:{'eligible':v,'verified_price':priced_month[m],'selector':by_month[m]} for m,v in all_month.items()}))
  print('YEAR COVERAGE',audit[-1],flush=True);json.dump(audit,open(a.out/'selection_coverage.json','w'),indent=2,ensure_ascii=False)
  json.dump(price_audit,open(a.out/'price_audit.json','w'),indent=2);del rows,books;gc.collect()
finally:
 p.close();proc.stdin.close();assert proc.wait()==0
D0=pd.DataFrame(selected);X=np.asarray(Xsel,np.float32);del selected,Xsel
assert len(D0)==len(X) and len(D0)>1000
D0['neutral_p']=D0.raw_p;D0['selected_p']=D0.raw_p
# Year-forward training on selection-conditioned labels. Membership is fixed by the historical policy;
# numeric market values, estimated EV, price bands and returns are NEVER input features.
for year in range(2023,2027):
 for policy in D0.policy.unique():
  train=(D0.year>=2022)&(D0.year<year)&(D0.policy==policy)
  test=(D0.year==year)&(D0.policy==policy)
  if not test.any() or train.sum()<500:continue
  model=fit(X[train],D0.hit.to_numpy()[train],np.ones(train.sum()))
  D0.loc[test,'neutral_p']=predict(neutral_models[year],X[test])
  D0.loc[test,'selected_p']=predict(model,X[test])
  print('FORWARD CALIBRATION',year,policy,int(train.sum()),int(test.sum()),flush=True)
# Exact total-probability EV for dutch. For flat, keep raw conditional odds-weighted composition fixed.
# Never alter chosen tickets; no odds enter probability fitting.
for method in ['neutral','selected']:
 D0[method+'_ev']=D0.raw_ev*D0[method+'_p']/D0.raw_p
D0['split']=np.where(D0.year==2021,'development_in_sample',np.where(D0.year==2022,'calibration_initial','forward_eval'))
bands=[0,.5,.7,.9,1,1.2,1.4,1.8,2.5,4,float('inf')]
results=[];family=[];metrics=[]
for method in ['raw','neutral','selected']:
 d=D0.assign(p=D0[method+'_p'],ev=D0[method+'_ev'])
 d['ev_band']=pd.cut(d.ev,bands,right=False);d['raw_band']=pd.cut(d.raw_ev,bands,right=False)
 d['brier']=(d.p-d.hit)**2;d['nll']=-(d.hit*np.log(np.clip(d.p,1e-7,1))+(1-d.hit)*np.log(np.clip(1-d.p,1e-7,1)))
 d['stake']=d.points;d['real_units']=d.return_*d.stake;d['ev_units']=d.ev*d.stake
 def summarise(keys):
  g=d.groupby(keys,observed=True).agg(races=('hit','size'),hits=('hit','sum'),pred_p=('p','mean'),actual_p=('hit','mean'),pred_ev=('ev','mean'),actual_roi=('return_','mean'),stake=('stake','sum'),real_units=('real_units','sum'),ev_units=('ev_units','sum'),brier=('brier','mean'),nll=('nll','mean')).reset_index()
  g['actual_roi_stake_weighted']=g.real_units/g.stake;g['pred_ev_stake_weighted']=g.ev_units/g.stake;g['method']=method
  return g
 results.append(summarise(['year','policy','ev_band']))
 family.append(summarise(['year','policy','family']))
 metrics.append(summarise(['year','policy']))
 summarise(['split','policy','raw_band']).to_csv(a.out/(method+'_fixed_raw_ev_bands.csv'),index=False)
 summarise(['split','policy','ev_band']).to_csv(a.out/(method+'_ev_bands.csv'),index=False)
pd.concat(results).to_csv(a.out/'year_ev_bands.csv',index=False)
pd.concat(family).to_csv(a.out/'year_family.csv',index=False)
pd.concat(metrics).to_csv(a.out/'year_metrics.csv',index=False)
print(pd.concat(metrics).to_string(index=False),flush=True)
json.dump(dict(scope='2021-2026 historical CORE-family replay, NOT deployed CORE v1.1 exact; 2021 development only; 2022 initial calibration; annual forward correction 2023-26; frozen historical mixture/RUSH selector developed using later data, retrospective diagnostic not pristine future test',probability_features='independent mass, shape, width, role, grade/stage; no odds, EV, returns or market values',neutral='all races randomized formation sample',selected='fixed selected event sample, selection itself uses existing odds-aware RUSH; no numeric odds in fit',allocation='dutch theoretical fractional; flat conditional distribution fixed; equal-race and stake-weighted return reported',production=False),open(a.out/'config.json','w'),indent=2)
