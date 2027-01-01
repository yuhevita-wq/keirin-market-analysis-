"""Replay the exact frozen V2 weights. No odds, no fitting."""
from pathlib import Path
import os,sys,json,pickle,gzip,hashlib
from collections import defaultdict
assert not os.environ.get('KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM')
src=Path(__file__).with_name('train.py').read_text().split('# 2021 initial training')[0]
old="for j,rid in enumerate(r):yield rid,{nm:v[j].astype(np.float32) for nm,v in pred.items()}"
new="for j,rid in enumerate(r):yield rid,{nm:v[j].astype(np.float32) for nm,v in pred.items()},(order[j] if kind=='trio' else p[j]).astype(np.float32)"
assert src.count(old)==1
exec(compile(src.replace(old,new),str(Path(__file__).with_name('train.py')),'exec'))
w=Path('frozen-weights'); cfg=json.loads((w/'frozen_independent_config.json').read_text())
assert cfg['kind']==kind and cfg['odds_used'] is False
assert cfg['selected'] in ('mixture','mixture_context')
expected=pd.read_csv(w/'frozen_independent_oof.csv').set_index('period')
results=defaultdict(list)
with gzip.open(args.frozen,'wb',compresslevel=2) as f:
    pickle.dump(cfg,f)
    for year in range(2022,2027):
        dm={nm:lgb.Booster(model_file=str(w/f'{nm}_{year}.txt')) for nm in ['direct31','direct63']}
        sm=[lgb.Booster(model_file=str(w/f'seq_{j+1}_{year}.txt')) for j in range(2 if kind=='exacta' else 3)]
        for r,p,ordered in inf(np.flatnonzero(meta.year.to_numpy()==year),dm,sm):
            n=int(meta.n.iloc[r]);key=outcomes(n,kind);truth=labels[r,:2] if kind=='exacta' else np.sort(labels[r,:3])
            hit=int(np.flatnonzero((key==truth).all(1))[0])
            calibrated={}
            q=np.zeros_like(next(iter(p.values())),dtype=np.float64)
            for nm,v in p.items():
                a=np.power(np.maximum(v,1e-15),cfg['temperatures'][nm]);a/=a.sum()
                calibrated[nm]=a
                q+=cfg['mixture_weights'][nm]*a
            grade=meta.grade.iloc[r]; day=meta.date.iloc[r]
            if cfg['selected']=='mixture_context':
                q=q**cfg['context_temperatures'].get(f"{n}|{grade if grade in ('F1','F2','G1','G2','G3','GP') else 'unknown'}",1.)
            q=(q/q.sum()).astype(np.float32)
            period=day[:4]+('H1' if day[5:7]<='06' else 'H2')
            results[period].append(-np.log(max(float(q[hit]),1e-15)))
            if day>'2026-06-30':continue
            seq=calibrated['sequential']
            direct=sum(cfg['mixture_weights'][nm]*v for nm,v in calibrated.items() if nm!='sequential')/max(1-cfg['mixture_weights']['sequential'],1e-12)
            pickle.dump(dict(id=meta.race_id.iloc[r],day=day,grade=grade,phase=meta.race_type.iloc[r],n=n,cars=tuple(map(int,cars[r,:n])),finish=tuple(map(int,cars[r,labels[r]])),label=labels[r].copy(),hit=hit,line=line[r,:n].copy(),role=Z[r,:n,15].copy(),style=Z[r,:n,14].copy(),history=Z[r,:n,0].copy(),days=Z[r,:n,24].copy(),score=Z[r,:n,7].copy(),pair=pair[r,:n,:n,0].copy(),q=q,seq=seq,direct=direct,ordered=ordered),f,protocol=5)
        print('replayed',kind,year,flush=True)
    pickle.dump(None,f)
rows=[]
for p,v in results.items():
    observed=float(np.mean(v));target=float(expected.loc[p,'nll']);count=int(expected.loc[p,'races'])
    assert len(v)==count and abs(observed-target)<2e-5,(p,len(v),count,observed,target)
    rows.append(dict(period=p,races=len(v),nll=observed,original_nll=target))
pd.DataFrame(rows).to_csv(out/'reproduction.csv',index=False)
(out/'replay_sha256.txt').write_text(hashlib.sha256(args.frozen.read_bytes()).hexdigest())
print('Frozen predictions reproduced against original NLL by half-year',flush=True)
