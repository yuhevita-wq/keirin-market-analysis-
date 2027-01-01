"""Result-only labels. Preserve the original CORE roster population and exclude result fields from predictors."""
from pathlib import Path
from collections import Counter
import zipfile,unicodedata
import numpy as np
import pandas as pd

METHODS1=('escape','makuri','sashi')
METHODS2=('escape','makuri','sashi','mark')
SCENES=tuple(a+'_'+b for a in METHODS1 for b in METHODS2)+('unresolved',)
UNKNOWN=len(SCENES)-1
def method(x):
    s=unicodedata.normalize('NFKC',str(x)).strip()
    if s in ('逃','逃げ'):return 'escape'
    if s in ('捲','捲り','まくり','マクリ','まく','捲くり'):return 'makuri'
    if s in ('差','差し'):return 'sashi'
    if s in ('ク','マ','マーク','mark','M'):return 'mark'
    return None
def scene(a,b):
    a,b=method(a),method(b)
    return METHODS1.index(a)*len(METHODS2)+METHODS2.index(b) if a in METHODS1 and b in METHODS2 else UNKNOWN

def collect(root,history,d,out):
    top=d[d.finish.isin([1,2,3])].sort_values(['race_id','finish'])
    truth={rid:tuple(map(int,g.car_no)) for rid,g in top.groupby('race_id',sort=False)}
    seen={};raw_seen={};audit=Counter()
    def read(f):
        try:
            v=pd.read_csv(f,dtype=str,usecols=lambda c:c in {'race_id','car_no','finish_position','winning_method','sb'},encoding='utf-8-sig')
        except (pd.errors.EmptyDataError,UnicodeDecodeError):audit['unreadable']+=1;return
        if not {'race_id','car_no','finish_position','winning_method'}<=set(v):audit['no_method_column']+=1;return
        v['finish_position']=pd.to_numeric(v.finish_position,errors='coerce')
        v['car_no']=pd.to_numeric(v.car_no,errors='coerce')
        v=v[v.finish_position.isin([1,2,3])&v.race_id.isin(truth)].drop_duplicates().sort_values(['race_id','finish_position'])
        for rid,g in v.groupby('race_id',sort=False):
            if len(g)!=3 or tuple(g.finish_position)!=(1,2,3) or g.car_no.isna().any() or tuple(map(int,g.car_no))!=truth[rid]:
                audit['podium_mismatch']+=1;continue
            raw=tuple(str(x).strip() if pd.notna(x) and str(x).strip() else '<missing>' for x in g.winning_method.iloc[:2])
            raw_seen.setdefault(rid,set()).add(raw)
            a,b=map(method,g.winning_method.iloc[:2])
            if a not in METHODS1 or b not in METHODS2:continue
            z=METHODS1.index(a)*4+METHODS2.index(b)
            seen.setdefault(rid,set()).add(z)
    for f in sorted((history/'data/rider_history_extended/batches').glob('*/results.csv')):read(f)
    for folder in ['2023','2024','2025','2026_h1','2026_future_block1','a_class_12','a3_challenge']:
        for f in sorted((root/'data'/folder).rglob('results.csv')):read(f)
    for f in sorted((root/'data/grade_races').rglob('*.zip')):
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                if n=='results.csv' or n.endswith('/results.csv'):
                    with z.open(n) as f0:read(f0)
    for f in sorted((root/'data/rider_condition_2025_202610_full').glob('rider_races_*.csv.gz')):read(f)
    for f in sorted((root/'data/haruq_atlas/readable').glob('20*/*/results.csv.gz')):read(f)
    target={rid:next(iter(v)) for rid,v in seen.items() if len(v)==1}
    audit['conflicting_method_races']=sum(len(v)>1 for v in seen.values())
    audit['resolved_races']=len(target);audit['eligible_races']=len(truth)
    ys=d.drop_duplicates('race_id').set_index('race_id').date.dt.year.to_dict()
    counts=Counter()
    for rid in truth:
        pairs=raw_seen.get(rid,set())
        if not pairs:counts[(ys[rid],'<no_verified_row>','<no_verified_row>','unresolved')]+=1
        else:
            for a,b in pairs:
                counts[(ys[rid],a,b,SCENES[scene(a,b)])]+=1
    pd.DataFrame([(*k,v) for k,v in counts.items()],columns=['year','raw_first','raw_second','normalized_scene','races']).sort_values(['year','raw_first','raw_second']).to_csv(out/'raw_method_audit.csv',index=False)
    assert any(3 in v for v in seen.values()) and any(7 in v for v in seen.values()) and any(11 in v for v in seen.values()), 'all three mark states must be verified from raw results'
    tab=d.drop_duplicates('race_id')[['race_id','date']].copy()
    tab['scene']=tab.race_id.map(target).fillna(UNKNOWN).astype(int)
    tab['year']=tab.date.dt.year
    tab.groupby(['year','scene']).size().rename('races').reset_index().assign(scene_name=lambda x:x.scene.map(dict(enumerate(SCENES)))).to_csv(out/'method_coverage.csv',index=False)
    pd.DataFrame(list(audit.items()),columns=['metric','value']).to_csv(out/'method_audit.csv',index=False)
    print('RESULT-ONLY METHOD LABELS',dict(audit),flush=True)
    return target

def method_history(ids,cars,labels,dates,scene_y):
    """Past-day only pooled method success and coverage for individual riders."""
    totals=np.zeros((int(ids.max())+1,9),np.float32)
    out=np.full((len(ids),ids.shape[1],10),np.nan,np.float32)
    start=0
    while start<len(ids):
        end=start+1
        while end<len(ids) and dates[end]==dates[start]:end+=1
        ii=ids[start:end];valid=(ii>0)&(cars[start:end]>0)
        t=totals[ii];den=t[...,0]
        x=np.concatenate([np.log1p(den)[...,None],np.divide(t[...,1:],den[...,None],out=np.full_like(t[...,1:],np.nan),where=den[...,None]>0),np.log1p(t[...,8])[...,None]],axis=-1)
        out[start:end]=np.where(valid[...,None],x,np.nan)
        np.add.at(totals[:,0],ii[valid],1.)
        for r in range(start,end):
            s=int(scene_y[r])
            if s==UNKNOWN:continue
            players=ids[r,cars[r]>0];players=players[players>0]
            np.add.at(totals[:,8],players,1.)
            a,b=int(ids[r,labels[r,0]]),int(ids[r,labels[r,1]])
            if a>0:totals[a,1+s//4]+=1
            if b>0:totals[b,4+s%4]+=1
        start=end
    return out
