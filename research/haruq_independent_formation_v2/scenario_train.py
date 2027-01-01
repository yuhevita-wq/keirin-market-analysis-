"""HARUQ scenario hierarchy: result-only method labels, date-forward grouped LightGBM.
Both bets are coherent marginals of the same joint ordered top-three distribution.
"""
import sys,os,pickle,gzip,hashlib
from pathlib import Path
from scenario_labels import collect,method_history,SCENES,UNKNOWN
from scenario_math import GROUPS,keys,third_group,role_mix,marginalize
assert not os.environ.get('KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM')
j=sys.argv.index('--year');year=int(sys.argv[j+1]);del sys.argv[j:j+2]
src=Path(__file__).with_name('train.py').read_text().split('# 2021 initial training')[0]
assert src.count('d=load(args.root,args.history,out)')==1
src=src.replace('d=load(args.root,args.history,out)','d=load(args.root,args.history,out)\nmethod_targets=collect(args.root,args.history,d,out)')
tag='del d,ids,allrank,groups,h,lag,hh'
assert src.count(tag)==1
src=src.replace(tag,"scene_y=meta.race_id.map(method_targets).fillna(UNKNOWN).to_numpy(np.int32)\nT=method_history(np.asarray(ids),cars,labels,meta.date.to_numpy(),scene_y)\n"+tag)
exec(compile(src,str(Path(__file__).with_name('train.py')),'exec'))
from boost import fitgroup as group_fit,softmax as group_soft
assert kind=='trio'
past=np.flatnonzero(meta.year.to_numpy()<year);test=np.flatnonzero(meta.year.to_numpy()==year)
assert len(past)>15000 and len(test)>10000
assert (scene_y[past]!=UNKNOWN).sum()>3000,'insufficient verified method labels; stop instead of fabricating scenes'
assert np.all(np.bincount(scene_y[past],minlength=len(SCENES))[:12]>0), 'all 12 actual method states must be present in historical training'
from collections import Counter
print('TRAIN/TEST',year,len(past),len(test),Counter(scene_y[past]),flush=True)
# Race-level features are permutation invariant. Only pre-race participant history and line data.
def race_features():
    zz=np.concatenate([Z[:,:,[0,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,21,22,23,24,27,30,33,36,38]],T],axis=2)
    valid=cars>0;role=Z[:,:,15];ls=Z[:,:,16]
    ans=[ctx]
    for mask in [valid,valid&(role==1)&(ls>1),valid&(role==2)&(ls>1),valid&(role>=3)&(ls>1),valid&(ls==1),valid&~np.isfinite(role)]:
        z=np.where(mask[:,:,None],zz,np.nan)
        ans.extend([mask.sum(1)[:,None],np.nanmean(z,1),np.nanmax(z,1),np.nanmin(z,1),np.nanstd(z,1)])
    for k in range(1,10):
        ans.append((valid&(role==1)&(ls==k)).sum(1)[:,None])
    return np.hstack(ans).astype(np.float32)
warnings.filterwarnings("ignore",message="Degrees of freedom <= 0 for slice")
F=race_features()
S=len(SCENES)
# One-hot joint state plus decomposed methods lets trees share signal across states.
SM=np.concatenate([np.eye(S,dtype=np.float32),np.eye(4,dtype=np.float32)[np.r_[np.arange(12)//4,3]],np.eye(5,dtype=np.float32)[np.r_[np.arange(12)%4,4]]],axis=1)
def state(x,s):return np.hstack([x,SM[np.broadcast_to(s,len(x))]]).astype(np.float32)
def feat(r,i,prev):
    return np.hstack([conditional(r,i,prev),T[r,i],*[T[r,j] for j in prev]]).astype(np.float32)
def stage_arrays(indices,stage):
    n=meta.n.to_numpy()[indices];r=np.repeat(indices,n);i=np.concatenate([np.arange(x) for x in n])
    prev=[labels[r,k] for k in range(stage)]
    keep=np.ones(len(r),bool)
    for j in prev:keep&=i!=j
    r,i=r[keep],i[keep];prev=[v[keep] for v in prev]
    return state(feat(r,i,prev),scene_y[r]),(i==labels[r,stage]).astype(np.float32),n-stage
def fit(x,y,sizes,name,leaves=31,rounds=150):
    model=group_fit(x,y,sizes,[(name,leaves,rounds)],threads=args.threads)[name]
    model.save_model(str(out/(name+'.txt')))
    print('FIT',name,model.current_iteration(),flush=True);return model
ds=lgb.Dataset(F[past],label=scene_y[past],params={'max_bin':31})
scene_model=lgb.train(dict(objective='multiclass',num_class=S,metric='multi_logloss',learning_rate=.05,num_leaves=31,max_depth=7,min_data_in_leaf=160,lambda_l2=20,max_bin=31,feature_fraction=.65,num_threads=args.threads,force_col_wise=True,verbosity=-1,seed=2027),ds,num_boost_round=140)
scene_model.save_model(str(out/'scenario.txt'))
print('FIT scenario',flush=True);del ds;gc.collect()
m1=fit(*stage_arrays(past,0),'stage1',31,170)
m2=fit(*stage_arrays(past,1),'stage2',31,170)
def third_features(r,a,b,c):
    g=third_group(line[r],Z[r,:,15],c,a,b);k=c.shape[1]
    rr=np.repeat(r,k);aa=np.repeat(a,k);bb=np.repeat(b,k);cc=c.ravel()
    # Group features aggregate candidates rather than identifying the actual third.
    # All features for the potential groups can be computed before race.
    rider=Z[r[:,None],c][:,:,[2,3,4,5,6,7,8,9,10,11,12,13,15,16,21,22,23,24,30,33]]
    extra=np.concatenate([rider,T[r[:,None],c],pair[rr,cc,aa].reshape(len(r),k,-1),pair[rr,cc,bb].reshape(len(r),k,-1)],2)
    common=feat(r,b,[a])
    allg=[];cnt=[]
    for gg in range(GROUPS):
        mask=g==gg;count=mask.sum(1);z=np.where(mask[:,:,None],extra,np.nan)
        allg.append(np.c_[np.full(len(r),gg),count,np.nanmean(z,axis=1),np.nanmax(z,axis=1)].astype(np.float32))
        cnt.append(count)
    counts=np.stack(cnt,1);valid=counts>0
    gx=np.hstack([np.repeat(common,GROUPS,axis=0)[valid.ravel()],np.stack(allg,1)[valid]]).astype(np.float32)
    wx=np.c_[feat(rr,cc,[aa,bb]),g.ravel()].astype(np.float32)
    return g,valid,gx,wx
# Teacher-forced stages 3a and 3b: group actual third by structural role, then choose rider WITHIN role.
gx=[];gy=[];gs=[];wx=[];wy=[];ws=[]
for n in range(5,10):
    sel=past[meta.n.to_numpy()[past]==n]
    for start in range(0,len(sel),512):
        r=sel[start:start+512];a=labels[r,0];b=labels[r,1]
        cand=np.tile(np.arange(n),(len(r),1));c=cand[(cand!=a[:,None])&(cand!=b[:,None])].reshape(len(r),n-2)
        g,valid,g0,w0=third_features(r,a,b,c)
        y=c==labels[r,2,None];truth=g[y]
        sz=valid.sum(1);target=(np.arange(GROUPS)[None,:]==truth[:,None])[valid]
        gx.append(state(g0,np.repeat(scene_y[r],sz)));gy.append(target);gs.append(sz)
        keep=g==truth[:,None];sz=keep.sum(1)
        wx.append(state(w0[keep.ravel()],np.repeat(scene_y[r],sz)));wy.append(y[keep]);ws.append(sz)
mg=fit(np.concatenate(gx),np.concatenate(gy),np.concatenate(gs),'third_role',31,150)
del gx,gy,gs;gc.collect()
mw=fit(np.concatenate(wx),np.concatenate(wy),np.concatenate(ws),'third_within_role',31,130)
del wx,wy,ws;gc.collect()
# Freeze weights before odds access. Inference enumerates every supported method state and sums.
support=np.bincount(scene_y[past],minlength=S)>0
def raw(model,x):return model.predict(x,raw_score=True,num_threads=args.threads)
def inf_scene():
    for n in range(5,10):
        sel=test[meta.n.to_numpy()[test]==n];pairs,cand,ix=keys(n)
        for start in range(0,len(sel),64):
            r=sel[start:start+64];bsize=len(r);k=len(pairs)
            sm=scene_model.predict(F[r],num_threads=args.threads)
            sm[:,~support]=0;sm/=sm.sum(1,keepdims=True)
            ri=np.repeat(r,n);i=np.tile(np.arange(n),bsize);f1=feat(ri,i,[])
            rr=np.repeat(r,k);ab=np.tile(pairs,(bsize,1));a,b=ab.T
            f2=feat(rr,b,[a]);c=np.tile(cand,(bsize,1))
            g,valid,gx,wx=third_features(rr,a,b,c)
            q2=np.zeros((bsize,k));q3=np.zeros((bsize,len(outcomes(n,'trio'))))
            # Integrate ALL supported possible method pairs; no actual label passed into prediction.
            for s in np.flatnonzero(support):
                p1=group_soft(raw(m1,state(f1,s)),np.full(bsize,n)).reshape(bsize,n)
                p2=group_soft(raw(m2,state(f2,s)),np.full(bsize*n,n-1)).reshape(bsize,k)
                gp=np.zeros((len(rr),GROUPS))
                gp[valid]=group_soft(raw(mg,state(gx,s)),valid.sum(1))
                p3=role_mix(gp,raw(mw,state(wx,s)).reshape(len(rr),n-2),g).reshape(bsize,k,n-2)
                a2,a3=marginalize(p1,p2,p3,ix,n)
                q2+=sm[:,s,None]*a2;q3+=sm[:,s,None]*a3
            assert np.isfinite(q2).all() and np.isfinite(q3).all() and np.allclose(q2.sum(1),1,atol=2e-6) and np.allclose(q3.sum(1),1,atol=2e-6)
            for j,r0 in enumerate(r):yield r0,q2[j],q3[j],sm[j]
cfg=dict(year=year,train_races=len(past),test_races=len(test),scene_names=SCENES,scene_support=support.tolist(),odds_used=False,architecture='P(method1,method2|X) P(first|M,X) P(second|first,M,X) P(third_role|first,second,M,X) P(third|role,first,second,M,X)',unresolved='explicit fallback state, not asserted tactical path',source='identical CORE roster population; method data verified by podium; history prior day only')
json.dump(cfg,open(out/'scenario_config.json','w'),indent=2)
# Reproduce the frozen incumbent on EXACTLY the same test races, prior to market access.
baseline={}
for k0 in ['exacta','trio']:
    kind=k0
    w=Path('baseline-'+k0); conf=json.loads((w/'frozen_independent_config.json').read_text())
    assert conf['odds_used'] is False and conf['selected']=='mixture'
    dm={nm:lgb.Booster(model_file=str(w/f'{nm}_{year}.txt')) for nm in ['direct31','direct63']}
    sm0=[lgb.Booster(model_file=str(w/f'seq_{j+1}_{year}.txt')) for j in range(2 if kind=='exacta' else 3)]
    bb={};check={}
    for r,p in inf(test,dm,sm0):
        q=np.zeros_like(next(iter(p.values())),dtype=np.float64)
        for nm,v in p.items():
            z=np.power(np.maximum(v,1e-15),conf['temperatures'][nm]);q+=conf['mixture_weights'][nm]*z/z.sum()
        q=(q/q.sum()).astype(np.float32);bb[r]=q
        n=int(meta.n.iloc[r]);label=labels[r,:2] if kind=='exacta' else np.sort(labels[r,:3])
        hit=int(np.flatnonzero((outcomes(n,kind)==label).all(1))[0]);day=meta.date.iloc[r]
        period=day[:4]+('H1' if day[5:7]<='06' else 'H2')
        check.setdefault(period,[]).append(-np.log(max(float(q[hit]),1e-15)))
    expected=pd.read_csv(w/'frozen_independent_oof.csv').set_index('period')
    for period,v in check.items():
        assert len(v)==int(expected.loc[period,'races']) and abs(np.mean(v)-float(expected.loc[period,'nll']))<2e-5,(k0,period,len(v),np.mean(v))
    baseline[k0]=bb
    print('BASELINE VERIFIED',k0,year,len(bb),flush=True)
    del dm,sm0;gc.collect()
kind='trio'
stats=[];preds=0
with gzip.open(args.frozen,'wb',compresslevel=2) as f:
    pickle.dump(cfg,f)
    for r,q2,q3,sm in inf_scene():
        n=int(meta.n.iloc[r]);day=meta.date.iloc[r];truth=labels[r]
        hit2=int(np.flatnonzero((outcomes(n,'exacta')==truth[:2]).all(1))[0])
        hit3=int(np.flatnonzero((outcomes(n,'trio')==np.sort(truth[:3])).all(1))[0])
        stats.append((day[:7],-np.log(max(q2[hit2],1e-15)),-np.log(max(q3[hit3],1e-15)),-np.log(max(sm[scene_y[r]],1e-15)),int(scene_y[r]!=UNKNOWN),int(np.argmax(sm)==scene_y[r]),-np.log(max(float(baseline["exacta"][r][hit2]),1e-15)),-np.log(max(float(baseline["trio"][r][hit3]),1e-15))))
        pickle.dump(dict(id=meta.race_id.iloc[r],day=day,grade=meta.grade.iloc[r],phase=meta.race_type.iloc[r],n=n,cars=tuple(map(int,cars[r,:n])),finish=tuple(map(int,cars[r,truth])),line=line[r,:n],q2=q2.astype(np.float32),q3=q3.astype(np.float32),base2=baseline["exacta"][r],base3=baseline["trio"][r],hit2=hit2,hit3=hit3,scene=int(scene_y[r]),sp=sm.astype(np.float32)),f,protocol=5)
        preds+=1
        if preds%1000==0:print('ODDS-FREE INFERENCE',year,preds,len(test),flush=True)
    pickle.dump(None,f)
assert preds==len(test)
st=pd.DataFrame(stats,columns=['month','exacta_nll','trio_nll','scene_nll','method_known','scene_correct','base_exacta_nll','base_trio_nll'])
st.groupby('month').agg(races=('month','size'),exacta_nll=('exacta_nll','mean'),trio_nll=('trio_nll','mean'),scene_nll=('scene_nll','mean'),method_known=('method_known','sum'),scene_correct=('scene_correct','sum'),base_exacta_nll=('base_exacta_nll','mean'),base_trio_nll=('base_trio_nll','mean')).to_csv(out/'probability_monthly.csv')
(out/'frozen_sha256.txt').write_text(hashlib.sha256(args.frozen.read_bytes()).hexdigest())
print('FROZEN probabilities; no market access',preds,flush=True)
