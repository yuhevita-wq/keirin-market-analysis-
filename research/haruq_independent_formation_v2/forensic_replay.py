"""Read-only replay of exact original independent and scenario V1.1 weights; no fitting."""
import os,sys,pickle,gzip,hashlib
from pathlib import Path
import numpy as np
assert not os.environ.get('KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM')
sc_code=Path(__file__).with_name('scenario_train.py').read_text()
exec(compile(sc_code.split('ds=lgb.Dataset(F[past]')[0],str(Path(__file__).with_name('scenario_train.py')),'exec'))
exec(compile(sc_code[sc_code.index('def third_features'):sc_code.index('# Teacher-forced stages')],'<unchanged third-role features>','exec'))
orig=Path(__file__).with_name('train.py').read_text()
inf_code=orig[orig.index('def inf(indices,dm,sm):'):orig.index('# 2021 initial training')]
old="for j,rid in enumerate(r):yield rid,{nm:v[j].astype(np.float32) for nm,v in pred.items()}"
assert inf_code.count(old)==1
exec(compile(inf_code.replace(old,"for j,rid in enumerate(r):yield rid,{nm:v[j].astype(np.float32) for nm,v in pred.items()},(order[j] if kind=='trio' else p[j]).astype(np.float32)"),'<unchanged incumbent inference plus native order>','exec'))
baseline={}
for k0 in ['exacta','trio']:
    kind=k0;w=Path('baseline-'+k0);conf=json.loads((w/'frozen_independent_config.json').read_text())
    assert conf['selected']=='mixture' and conf['odds_used'] is False
    dm={nm:lgb.Booster(model_file=str(w/f'{nm}_{year}.txt')) for nm in ['direct31','direct63']}
    sm0=[lgb.Booster(model_file=str(w/f'seq_{j+1}_{year}.txt')) for j in range(2 if kind=='exacta' else 3)]
    bb={};check={}
    for r,p,raw_ord in inf(test,dm,sm0):
        q=np.zeros_like(next(iter(p.values())),dtype=np.float64);comps={}
        for nm,v in p.items():
            z=np.power(np.maximum(v,1e-15),conf['temperatures'][nm]);z/=z.sum()
            comps[nm]=z;q+=conf['mixture_weights'][nm]*z
        q=(q/q.sum()).astype(np.float32)
        cs=comps['sequential'];cd=sum(conf['mixture_weights'][nm]*v for nm,v in comps.items() if nm!='sequential')/(1-conf['mixture_weights']['sequential'])
        n=int(meta.n.iloc[r]);label=labels[r,:2] if kind=='exacta' else np.sort(labels[r,:3])
        hit=int(np.flatnonzero((outcomes(n,kind)==label).all(1))[0]);day=meta.date.iloc[r];period=day[:4]+('H1' if day[5:7]<='06' else 'H2')
        check.setdefault(period,[]).append(-np.log(max(float(q[hit]),1e-15)))
        if day>'2026-06-30':continue
        if kind=='trio':
            # Preserve the native conditional ordering while matching the calibrated unordered sequential mass.
            pr,ca,ix=keys(n)
            # incumbent permutation order is lexicographic, equal to pair-major then ascending third.
            idx=ix.ravel();den=np.bincount(idx,weights=raw_ord,minlength=len(cs))
            seq_order=raw_ord*cs[idx]/np.maximum(den[idx],1e-30)
            assert np.allclose(np.bincount(idx,weights=seq_order,minlength=len(cs)),cs,atol=2e-6)
        else:seq_order=cs
        bb[r]=(q,cs.astype(np.float32),cd.astype(np.float32),seq_order.astype(np.float32))
    expected=pd.read_csv(w/'frozen_independent_oof.csv').set_index('period')
    for period,v in check.items():
        assert len(v)==int(expected.loc[period,'races']) and abs(np.mean(v)-float(expected.loc[period,'nll']))<2e-5,(k0,period,len(v),np.mean(v))
    baseline[k0]=bb
    print('BASELINE EXACT REPRODUCTION',k0,year,len(bb),flush=True);del dm,sm0;gc.collect()
kind='trio'
w=Path('scenario-weights');cfg=json.loads((w/'scenario_config.json').read_text())
assert cfg['year']==year and cfg['odds_used'] is False
support=np.asarray(cfg['scene_support'],bool)
assert np.array_equal(support,np.bincount(scene_y[past],minlength=S)>0)
scene_model=lgb.Booster(model_file=str(w/'scenario.txt'))
m1=lgb.Booster(model_file=str(w/'stage1.txt'));m2=lgb.Booster(model_file=str(w/'stage2.txt'));mg=lgb.Booster(model_file=str(w/'third_role.txt'));mw=lgb.Booster(model_file=str(w/'third_within_role.txt'))
def raw(model,x):return model.predict(x,raw_score=True,num_threads=args.threads)
def infer():
    for n in range(5,10):
        sel=test[meta.n.to_numpy()[test]==n];pairs,cand,ix=keys(n);kk=len(pairs)
        for start in range(0,len(sel),64):
            r=sel[start:start+64];bsize=len(r)
            sm=scene_model.predict(F[r],num_threads=args.threads);sm[:,~support]=0;sm/=sm.sum(1,keepdims=True)
            ri=np.repeat(r,n);i=np.tile(np.arange(n),bsize);f1=feat(ri,i,[])
            rr=np.repeat(r,kk);ab=np.tile(pairs,(bsize,1));a,b=ab.T;f2=feat(rr,b,[a]);c=np.tile(cand,(bsize,1))
            g,valid,gx,wx=third_features(rr,a,b,c)
            ord_all=np.zeros((bsize,kk,n-2));ord_state=np.zeros_like(ord_all)
            for s in np.flatnonzero(support):
                p1=group_soft(raw(m1,state(f1,s)),np.full(bsize,n)).reshape(bsize,n)
                p2=group_soft(raw(m2,state(f2,s)),np.full(bsize*n,n-1)).reshape(bsize,kk)
                gp=np.zeros((len(rr),GROUPS));gp[valid]=group_soft(raw(mg,state(gx,s)),valid.sum(1))
                p3=role_mix(gp,raw(mw,state(wx,s)).reshape(len(rr),n-2),g).reshape(bsize,kk,n-2)
                cond=(p1[:,pairs[:,0]]*p2)[:,:,None]*p3
                ord_all+=sm[:,s,None,None]*cond
                actual=scene_y[r]==s;ord_state[actual]=cond[actual]
            q2=ord_all.sum(2);q3=np.zeros((bsize,len(outcomes(n,'trio'))))
            for j,k in enumerate(ix.ravel()):q3[:,k]+=ord_all.reshape(bsize,-1)[:,j]
            assert np.allclose(q2.sum(1),1,atol=2e-6) and np.allclose(q3.sum(1),1,atol=2e-6)
            for j,r0 in enumerate(r):yield r0,q2[j],q3[j],ord_all[j].ravel(),ord_state[j].ravel(),sm[j]
checks={};count=0
with gzip.open(args.frozen,'wb',compresslevel=2) as f:
    pickle.dump(dict(year=year,odds_used=False),f)
    for r,q2,q3,order,actual_state,sm in infer():
        n=int(meta.n.iloc[r]);truth=labels[r];day=meta.date.iloc[r]
        h2=int(np.flatnonzero((outcomes(n,'exacta')==truth[:2]).all(1))[0]);h3=int(np.flatnonzero((outcomes(n,'trio')==np.sort(truth)).all(1))[0])
        checks.setdefault(day[:7],[]).append([-np.log(max(float(q2[h2]),1e-15)),-np.log(max(float(q3[h3]),1e-15))])
        if day>'2026-06-30':continue
        pickle.dump(dict(id=meta.race_id.iloc[r],day=day,grade=meta.grade.iloc[r],phase=meta.race_type.iloc[r],n=n,cars=tuple(map(int,cars[r,:n])),finish=tuple(map(int,cars[r,truth])),label=truth.copy(),line=line[r,:n].copy(),role=Z[r,:n,15].copy(),style=Z[r,:n,14].copy(),history=Z[r,:n,0].copy(),days=Z[r,:n,24].copy(),score=Z[r,:n,7].copy(),pair=pair[r,:n,:n,0].copy(),q2=q2.astype(np.float32),q3=q3.astype(np.float32),h2=h2,h3=h3,order=order.astype(np.float32),state_order=actual_state.astype(np.float32),scene=int(scene_y[r]),scene_p=sm.astype(np.float32),base2=baseline['exacta'][r],base3=baseline['trio'][r]),f,protocol=5)
        count+=1
        if count%2000==0:print('REPLAY',year,count,flush=True)
    pickle.dump(None,f)
exp=pd.read_csv(w/'probability_monthly.csv').set_index('month')
for month,data in checks.items():
    actual=np.mean(data,0);want=exp.loc[month,['exacta_nll','trio_nll']].to_numpy(float)
    assert len(data)==int(exp.loc[month,'races']) and np.allclose(actual,want,rtol=0,atol=2e-5),(month,actual,want)
(out/'frozen_sha256.txt').write_text(hashlib.sha256(args.frozen.read_bytes()).hexdigest())
print('V1.1 EXACT REPRODUCTION',year,len(test),count,flush=True)
