"""Frozen CORE / exact RUSH and production guard transition audit, no tuning or retraining.
All economics calculated in memory. Only aggregate outcome metrics leave the runner."""
import argparse,gzip,pickle,json,hashlib,subprocess
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd
from forms import outcomes
from prices_full import Prices

p=argparse.ArgumentParser();p.add_argument('--year',type=int,required=True);p.add_argument('--frozen',type=Path,required=True);p.add_argument('--rush',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
year=a.year
f=a.frozen/'frozen.pkl.gz';cfg=json.loads((f.parent/'freeze_config.json').read_text());assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['sha256']
rr=[]
with gzip.open(f,'rb') as h:
 hdr=pickle.load(h);assert hdr['odds_used'] is False and hdr['year']==year
 while (r:=pickle.load(h)) is not None:rr.append(r)
assert len(rr)==cfg['races']
wanted={r['id']:(r['day'],r['cars'],r['finish']) for r in rr};assert len(wanted)==len(rr)
P=Prices(Path('.'),'trio')
proc=subprocess.Popen(['node',str(a.rush/'optimizer_guard.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
rec=[];reject=Counter();npriced=0;matched=0
def describe(ix,q,o,y):
 ix=np.asarray(ix,int);n=len(ix);assert n==len(set(ix))
 pp=float(q[ix].sum());od=o[ix];co=1/np.sum(1/od);hit=int(y in ix)
 return dict(points=n,p=pp,hit=hit,flat_ev=float(np.dot(q[ix],od)/n),dutch_ev=pp*co,flat_roi=hit*o[y]/n,dutch_roi=hit*co,flat_losing_hit=int(hit and o[y]/n<1-1e-9),dutch_losing_hit=int(hit and co<1-1e-9))
try:
 books=P.load(year,wanted);npriced=len(books)
 for r in rr:
  if r['id'] not in books:continue
  if not r['card']:reject['card']+=1;continue
  q=np.maximum(np.asarray(r['q'],float),1e-12);q/=q.sum()
  o=np.round(np.asarray(books[r['id']],float),1)
  keys=['-'.join(str(r['cars'][k]) for k in v) for v in outcomes(r['n'],'trio')]
  req=dict(id=r['id'],phase=r['phase'],grade=r['grade'],card=r['card'],keys=keys,odds=dict(zip(keys,map(float,o))),core=q.tolist())
  proc.stdin.write(json.dumps(req,allow_nan=False)+'\n');proc.stdin.flush();v=json.loads(proc.stdout.readline())
  if 'error' in v:reject[v['error']]+=1;continue
  matched+=1;y=int(r['hit']);b=v['rush']['formation'];z=v['guard'].get('flex_dutch_rush')
  assert len(b['ix'])==6
  d=describe(b['ix'],q,o,y);row=dict(year=year,day=r['day'],n=r['n'],source=b['family'],target=z['family'] if z else '候補なし')
  row.update({'rush_'+k:x for k,x in d.items()})
  if z:
   e=describe(z['ix'],q,o,y)
   assert e['p']+1e-6>=d['p'] and abs(e['dutch_ev']-z['coreEV'])<1e-6 and e['dutch_losing_hit']==0
   row.update({'lab_'+k:x for k,x in e.items()});overlap=len(set(b['ix'])&set(z['ix']))
   row.update(overlap=overlap,removed=6-overlap,added=len(z['ix'])-overlap,same=int(set(b['ix'])==set(z['ix'])),both_hit=d['hit']*e['hit'],lost=d['hit']*(1-e['hit']),gained=e['hit']*(1-d['hit']),both_miss=(1-d['hit'])*(1-e['hit']))
   for k in ('hit','flat_roi','dutch_roi','p','flat_ev','dutch_ev'):
    row['delta_'+k]=e[k]-d[k]
   for k in ('rush','lab'):
    for m in ('flat','dutch'):row[k+'_'+m+'_error']=row[k+'_'+m+'_ev']-row[k+'_'+m+'_roi']
  rec.append(row)
  if matched%5000==0:print('MATCHED',year,matched,flush=True)
finally:
 P.close();proc.stdin.close();assert proc.wait()==0
df=pd.DataFrame(rec);assert len(df)==matched and matched>0
match=df[df.target!='候補なし'].copy()
def summary(g):
 d={'races':len(g),'mean_points':g.lab_points.mean(),'mean_overlap':g.overlap.mean(),'unchanged':g.same.sum()}
 for c in ['both_hit','lost','gained','both_miss']:d[c]=g[c].sum()
 for label in ('rush','lab'):
  for k in ('p','hit','flat_ev','dutch_ev','flat_roi','dutch_roi','flat_losing_hit','dutch_losing_hit','flat_error','dutch_error'):
   d[label+'_'+k]=g[label+'_'+k].mean()
 for c in ['delta_hit','delta_flat_roi','delta_dutch_roi','delta_p']:
  v=g[c];m=v.mean();s=(v-m).groupby(g.day).sum();D=len(s);se=np.sqrt((s*s).sum()*D/(D-1))/len(g) if D>1 else np.nan
  d[c]=m;d[c+'_low']=m-1.96*se;d[c+'_high']=m+1.96*se
 return pd.Series(d)
tables=[]
for scope,g in [('all_widths',match),('six_vs_six',match[match.lab_points==6]),('changed_only',match[match.same==0]),('six_changed_only',match[(match.lab_points==6)&(match.same==0)])]:
 if g.empty:continue
 detail=g.groupby(['source','target'],observed=True).apply(summary,include_groups=False).reset_index()
 total=summary(g).to_frame().T.assign(source='ALL',target='ALL')
 tables.append(pd.concat([total,detail],ignore_index=True).assign(scope=scope,year=year))
out=pd.concat(tables,ignore_index=True);out.to_csv(a.out/'transitions.csv',index=False)
# Day-cluster sufficient statistics for exact pooled confidence intervals across years.
days=[]
for scope,g in [('all_widths',match),('six_vs_six',match[match.lab_points==6]),('changed_only',match[match.same==0]),('six_changed_only',match[(match.lab_points==6)&(match.same==0)])]:
 if g.empty:continue
 for x in (g,g.assign(source='ALL',target='ALL')):
  tab=x.groupby(['day','source','target'],observed=True).agg(races=('delta_hit','size'),**{c:(c,'sum') for c in ['delta_hit','delta_flat_roi','delta_dutch_roi','delta_p']}).reset_index().assign(scope=scope,year=year);days.append(tab)
pd.concat(days,ignore_index=True).to_csv(a.out/'day_cluster.csv',index=False)
df.groupby(['source','target'],observed=True).agg(races=('rush_hit','size'),rush_hit=('rush_hit','mean'),rush_p=('rush_p','mean'),rush_flat_roi=('rush_flat_roi','mean'),rush_dutch_roi=('rush_dutch_roi','mean')).reset_index().to_csv(a.out/'coverage_by_transition.csv',index=False)
json.dump(dict(year=year,frozen=len(rr),priced=npriced,matched=matched,lab_available=len(match),rejected=dict(reject),price_audit=dict(P.audit),scope='Frozen historical CORE family not exact deployed CORE. Exact deployed RUSH v3 formation mode and raw flex_dutch_rush guard, no refit. Confirmed odds only; no live snapshot. 2021 development and no year claimed out of sample for fixed RUSH without training provenance. Flat and theoretical equal-payout compared within same selected races; same-six subgroup explicitly separate; no purchase or production change.'),open(a.out/'coverage.json','w'),ensure_ascii=False,indent=2)
print(out[['scope','source','target','races','rush_hit','lab_hit','rush_dutch_roi','lab_dutch_roi','lost','gained']].to_string(index=False),flush=True)
