"""Source-complete roster resolution. Select a whole source per race; never merge conflicting car rows."""
import gzip,json,zipfile,unicodedata
from pathlib import Path
from collections import Counter
import pandas as pd,numpy as np
KEY=['race_id','car_no']
CARD=['score','age','gear','b_count','s_count','nige_count','makuri_count','sashi_count','mark_count','first_count','second_count','third_count','outside_count','win_rate','top2_rate','top3_rate']
COLS=set(KEY+['race_date','track','meeting_grade','race_type','player_name','prefecture','term','class','style','line_id','line_position','line_size','line_role','finish_position']+CARD)
def read(x):
 return pd.read_csv(x,dtype=str,usecols=lambda c:c in COLS,encoding='utf-8-sig')
def load(root,history,out,require_coverage=True):
 audit=Counter();parts=[];sources=[]
 official={}
 for f in sorted((root/'data/result_universe_v2/combined').glob('results_*.jsonl.gz')):
  with gzip.open(f,'rt') as fp:
   for l in fp:
    z=json.loads(l);official[z['race_id']]=tuple(map(int,z['finish_order'][:3]))
 def append(d,name):
  if d.empty:return
  d=d.reindex(columns=sorted(COLS));d['source']=name
  d['date']=pd.to_datetime(d.race_date,errors='coerce')
  d['car_no']=pd.to_numeric(d.car_no,errors='coerce')
  d['finish']=pd.to_numeric(d.finish_position,errors='coerce')
  gooddate=d.date.between('2021-01-01','2026-12-31')
  d=d[gooddate&d.car_no.between(1,9)].drop_duplicates()
  bad=set(d.loc[d.duplicated(KEY,keep=False),'race_id']);audit['source_conflicting_rosters']+=len(bad)
  d=d[~d.race_id.isin(bad)]
  girl=d.race_type.fillna('').str.contains('ガールズ|女子|Ｌ級|L級|ガ予|ガ決|ガ一般|ガ選')|d['class'].fillna('').str.startswith('L')
  d=d[~d.race_id.isin(d.loc[girl,'race_id'])]
  if not len(d):return
  groups=d.groupby('race_id');sz=groups.size();ranks=d[d.finish.isin([1,2,3])].sort_values('finish').groupby('race_id').car_no.agg(lambda v:tuple(map(int,v)))
  eligible={rid for rid,t in ranks.items() if len(t)==3 and len(set(t))==3 and 5<=sz[rid]<=9 and (rid not in official or official[rid]==t)}
  # Also require one of each rank, not three distinct cars with a repeated rank.
  c=d[d.finish.isin([1,2,3])].groupby(['race_id','finish']).size().unstack(fill_value=0).reindex(columns=[1,2,3],fill_value=0)
  eligible &= set(c.index[(c==1).all(axis=1)])
  audit['source_rejected_races']+=len(sz)-len(eligible)
  d=d[d.race_id.isin(eligible)]
  if not len(d):return
  sources.append({'source':name,'races':d.race_id.nunique(),'rows':len(d)})
  parts.append(d)
 def pair(e,r,name):
  a,b=read(e),read(r)
  if not set(KEY+['finish_position'])<=set(b.columns) or not set(KEY+['race_date','player_name'])<=set(a.columns):audit['missing_schema']+=1;return
  a['car_no']=pd.to_numeric(a.car_no,errors='coerce');b['car_no']=pd.to_numeric(b.car_no,errors='coerce')
  a=a.drop_duplicates();b=b.drop_duplicates()
  bad=set(a.loc[a.duplicated(KEY,keep=False),'race_id'])|set(b.loc[b.duplicated(KEY,keep=False),'race_id'])
  a=a[~a.race_id.isin(bad)];b=b[~b.race_id.isin(bad)]
  a=a.drop(columns='finish_position',errors='ignore')
  z=a.merge(b[KEY+['finish_position']],on=KEY,how='outer',indicator=True,validate='one_to_one')
  bad=set(z.loc[z._merge!='both','race_id']);audit['roster_mismatch']+=len(bad)
  append(z[~z.race_id.isin(bad)].drop(columns='_merge'),name)
 for e in sorted((history/'data/rider_history_extended/batches').glob('*/entries.csv')):
  if e.with_name('results.csv').exists():pair(e,e.with_name('results.csv'),str(e.relative_to(history)))
 for folder in ['2023','2024','2025','2026_h1','2026_future_block1','a_class_12','a3_challenge']:
  for e in sorted((root/'data'/folder).rglob('entries.csv')):
   r=e.with_name('results.csv')
   if r.exists():pair(e,r,str(e.relative_to(root)))
 for f in sorted((root/'data/grade_races').rglob('*.zip')):
  with zipfile.ZipFile(f) as z:
   ns=set(z.namelist())
   for n in sorted(ns):
    if n=='entries.csv' or n.endswith('/entries.csv'):
     r=n[:-len('entries.csv')]+'results.csv'
     if r in ns:
      with z.open(n) as e,z.open(r) as y:pair(e,y,str(f.relative_to(root))+'!'+n)
 for p in sorted((root/'data/rider_condition_2025_202610_full').glob('rider_races_*.csv.gz')):append(read(p),str(p.relative_to(root)))
 for e in sorted((root/'data/haruq_atlas/readable').glob('20*/*/entries.csv.gz')):
  if e.with_name('results.csv.gz').exists():pair(e,e.with_name('results.csv.gz'),str(e.relative_to(root)))
 if not parts:raise ValueError('no usable data')
 d=pd.concat(parts,ignore_index=True);del parts
 audit['candidate_source_rows']=len(d);audit['unique_candidate_races']=d.race_id.nunique()
 # Compare roster and ordered podium across entire source groups. Never merge inconsistent sets.
 d['has_line']=d.line_id.notna()&d.line_position.notna()&d.line_size.notna()
 d['has_card']=d.score.notna();d['rank_num']=d.finish.notna()
 d['rider_known']=d.player_name.notna()&d.prefecture.notna()&d.term.notna()
 g=d.groupby(['race_id','source'],sort=False)
 a=g.agg(n=('car_no','size'),line=('has_line','sum'),card=('has_card','sum'),rank=('rank_num','sum'),known=('rider_known','sum'),dates=('date','nunique')).reset_index()
 # Full-roster identity/podium signatures are computed from sorted car numbers.
 roster=d.sort_values('car_no').groupby(['race_id','source']).car_no.agg(lambda x:''.join(str(int(v)) for v in x)).rename('roster')
 podium=d[d.finish.isin([1,2,3])].sort_values('finish').groupby(['race_id','source']).car_no.agg(lambda x:''.join(str(int(v)) for v in x)).rename('podium')
 a=a.merge(roster.reset_index(),on=['race_id','source']).merge(podium.reset_index(),on=['race_id','source'])
 conflicts=a.groupby('race_id').agg(r=('roster','nunique'),p=('podium','nunique'))
 bad=set(conflicts.index[(conflicts.r>1)|(conflicts.p>1)]);audit['conflicting_whole_rosters_or_podium']=len(bad)
 a=a[(a.dates==1)&~a.race_id.isin(bad)].sort_values(['race_id','rank','line','known','card','source'],ascending=[True,False,False,False,False,True]).drop_duplicates('race_id')
 d=d.merge(a[['race_id','source']],on=['race_id','source'],validate='many_to_one')
 # Exact line validation: all groups partition the field, positions and sizes agree.
 for c in ['line_id','line_position','line_size']:d[c]=pd.to_numeric(d[c],errors='coerce')
 linegroup=d.dropna(subset=['line_id','line_position','line_size']).groupby(['race_id','line_id'])
 l=linegroup.agg(n=('car_no','size'),minpos=('line_position','min'),maxpos=('line_position','max'),unique=('line_position','nunique'),minsize=('line_size','min'),maxsize=('line_size','max')).reset_index()
 l['ok']=(l.n==l.maxpos)&(l.minpos==1)&(l.unique==l.n)&(l.minsize==l.n)&(l.maxsize==l.n)
 good=l.groupby('race_id').agg(ok=('ok','all'),rows=('n','sum'))
 good=set(good.index[good.ok & (good.rows==good.index.map(d.groupby('race_id').size()))])
 missing=~d.race_id.isin(good);d.loc[missing,'line_id']=np.nan
 audit['exact_line_races']=len(good);audit['eligible_races']=d.race_id.nunique()
 y=d.assign(year=d.date.dt.year).groupby('year').agg(races=('race_id','nunique'),riders=('car_no','size'))
 y['line_races']=d.loc[~missing].assign(year=d.loc[~missing,'date'].dt.year).groupby('year').race_id.nunique()
 y.to_csv(out/'source_year_coverage.csv');pd.DataFrame(sources).to_csv(out/'source_inventory.csv',index=False)
 json.dump(dict(audit),open(out/'source_audit.json','w'),indent=2,ensure_ascii=False)
 print('SOURCE COVERAGE',y.to_string(),flush=True)
 # Fail loudly if archived years are still not adequately represented.
 for year in ([2021,2022,2023,2024,2025] if require_coverage else []):
  if year not in y.index or y.loc[year,'races']<15000:raise ValueError(f'coverage guard failed {year}')
 return d
