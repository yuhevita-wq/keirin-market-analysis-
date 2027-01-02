"""Replay frozen CORE and latest lab on identical 2026 Apr-Jun races. No fit."""
import sys,os,gzip,pickle,hashlib
from pathlib import Path
import numpy as np
assert not os.environ.get('KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM')
sc=Path(__file__).with_name('scenario_train.py').read_text()
# Execute same original preparation, capturing only archived card fields before lag conversion.
sc=sc.split('ds=lgb.Dataset(F[past]')[0]
needle="src=src.replace(tag,"
# Inject capture into train.py prefix after its audited roster resolution.
src_line="src=src.replace('d=load(args.root,args.history,out)','d=load(args.root,args.history,out)\\nmethod_targets=collect(args.root,args.history,d,out)')"
assert sc.count(src_line)==1
sc=sc.replace(src_line,src_line+"\nsrc=src.replace('method_targets=collect(args.root,args.history,d,out)','method_targets=collect(args.root,args.history,d,out)\\nraw_cards=extract_cards(d)')")
def extract_cards(d):
    cols=['score','win_rate','top2_rate','top3_rate','b_count','s_count','nige_count','makuri_count','sashi_count','mark_count','age','term','class','style','line_id','line_position','line_size']
    q=d[d.date.between('2026-04-01','2026-06-30')];result={}
    for rid,g in q.groupby('race_id'):
        if g.line_id.isna().any():continue
        z=g[cols].copy();z['line_id']=z['line_id'].map({a:str(i+1) for i,a in enumerate(sorted(z.line_id.unique()))})
        z=z.astype(object).where(z.notna(),None);rows={str(int(c)):r for c,r in zip(g.car_no,z.to_dict('records'))}
        result[rid]=rows
    return result
exec(compile(sc,'<frozen card preparation>','exec'))
assert year==2026
src=Path(__file__).with_name('focus_train.py').read_text()
exec(compile(src[src.index('def focusfeat'):src.index('def arrays')],'<unchanged focus features>','exec'))
w=Path('scenario-weights');cfg0=json.loads((w/'scenario_config.json').read_text())
support=np.asarray(cfg0['scene_support'],bool)
scene_model=lgb.Booster(model_file=str(w/'scenario.txt'))
m1=lgb.Booster(model_file=str(w/'stage1.txt'));m2=lgb.Booster(model_file=str(w/'stage2.txt'))
m3=lgb.Booster(model_file='occurrence-weights/occurrence_third.txt');m3f=lgb.Booster(model_file='focus-weights/focus_third.txt')
def raw(m,x):return m.predict(x,raw_score=True,num_threads=args.threads)
test=test[(meta.date.to_numpy()[test]>='2026-04-01')&(meta.date.to_numpy()[test]<='2026-06-30')]
test=np.asarray([r for r in test if meta.race_id.iloc[r] in raw_cards])
kind='trio'
w=Path('baseline-trio');conf=json.loads((w/'frozen_independent_config.json').read_text());assert conf['odds_used'] is False
dm={nm:lgb.Booster(model_file=str(w/f'{nm}_{year}.txt')) for nm in ['direct31','direct63']}
sm0=[lgb.Booster(model_file=str(w/f'seq_{i}_{year}.txt')) for i in (1,2,3)]
base={}
for r,p in inf(test,dm,sm0):
    q=np.zeros_like(next(iter(p.values())),dtype=np.float64)
    for nm,v in p.items():
        z=np.power(np.maximum(v,1e-15),conf['temperatures'][nm]);q+=conf['mixture_weights'][nm]*z/z.sum()
    base[r]=(q/q.sum()).astype(np.float32)
assert len(base)==len(test)
def inf_lab():
    for n in range(5,10):
        sel=test[meta.n.to_numpy()[test]==n];pairs,cand,ix=keys(n);k=len(pairs)
        for st in range(0,len(sel),64):
            r=sel[st:st+64];bsize=len(r);sm=scene_model.predict(F[r],num_threads=args.threads);sm[:,~support]=0;sm/=sm.sum(1,keepdims=True)
            ri=np.repeat(r,n);i=np.tile(np.arange(n),bsize);f1=feat(ri,i,[])
            rr=np.repeat(r,k);a,b=np.tile(pairs,(bsize,1)).T;f2=feat(rr,b,[a]);c=np.tile(cand,(bsize,1))
            ff3=focusfeat(np.repeat(rr,n-2),c.ravel(),[np.repeat(a,n-2),np.repeat(b,n-2)])
            q3=np.zeros((bsize,len(outcomes(n,'trio'))));qf=np.zeros_like(q3)
            for s in np.flatnonzero(support):
                p1=group_soft(raw(m1,state(f1,s)),np.full(bsize,n)).reshape(bsize,n)
                p2=group_soft(raw(m2,state(f2,s)),np.full(bsize*n,n-1)).reshape(bsize,k)
                for m,q in [(m3,q3),(m3f,qf)]:
                    p3=group_soft(raw(m,state(ff3,s)),np.full(len(rr),n-2)).reshape(bsize,k,n-2)
                    _,v=marginalize(p1,p2,p3,ix,n);q+=sm[:,s,None]*v
            for q in [q3,qf]:assert np.allclose(q.sum(1),1,atol=2e-6)
            for j,r0 in enumerate(r):yield r0,q3[j],qf[j]
count=0
with gzip.open(args.frozen,'wb',compresslevel=2) as f:
    pickle.dump(dict(odds_used=False,year=year),f)
    for r,q,qf in inf_lab():
        n=int(meta.n.iloc[r]);truth=labels[r];rid=meta.race_id.iloc[r];day=meta.date.iloc[r]
        hit=int(np.flatnonzero((outcomes(n,'trio')==np.sort(truth)).all(1))[0])
        pickle.dump(dict(id=rid,day=day,grade=meta.grade.iloc[r],phase=meta.race_type.iloc[r],n=n,cars=tuple(map(int,cars[r,:n])),finish=tuple(map(int,cars[r,truth])),line=line[r,:n],hit=hit,core=base[r],lab=q.astype(np.float32),focus=qf.astype(np.float32),card=raw_cards[rid]),f,protocol=5);count+=1
    pickle.dump(None,f)
assert count==len(test)
(out/'freeze_sha.txt').write_text(hashlib.sha256(args.frozen.read_bytes()).hexdigest())
print('FROZEN without odds',count,flush=True)
