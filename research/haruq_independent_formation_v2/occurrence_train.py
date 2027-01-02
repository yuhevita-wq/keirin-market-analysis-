"""Occurrence-aware grouped scoring, two isolated targets only."""
import os,sys,pickle,gzip,hashlib
from pathlib import Path
import numpy as np
assert not os.environ.get('KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM')
sc=Path(__file__).with_name('scenario_train.py').read_text()
exec(compile(sc.split('ds=lgb.Dataset(F[past]')[0],'<identical scenario preparation>','exec'))
exec(compile(sc[sc.index('def third_features'):sc.index('# Teacher-forced stages')],'<unchanged original third features>','exec'))
w=Path('scenario-weights'); oldcfg=json.loads((w/'scenario_config.json').read_text())
assert oldcfg['year']==year and oldcfg['odds_used'] is False
support=np.asarray(oldcfg['scene_support'],bool)
assert np.array_equal(support,np.bincount(scene_y[past],minlength=S)>0)
scene_model=lgb.Booster(model_file=str(w/'scenario.txt'))
m1,m2,mg,mw=[lgb.Booster(model_file=str(w/(s+'.txt'))) for s in ['stage1','stage2','third_role','third_within_role']]
def raw(m,x,iteration=None):return m.predict(x,raw_score=True,num_threads=args.threads,num_iteration=iteration)
from occurrence_loss import fit_occurrence,make_score
old=Path('focus-weights')
previous=json.loads((old/'focus_config.json').read_text())
assert previous['year']==year and previous['odds_used'] is False
old1=lgb.Booster(model_file=str(old/'focus_first.txt'))
old3=lgb.Booster(model_file=str(old/'focus_third.txt'))
nfield=meta.n.to_numpy()
# Fixed pre-race partitions; actual rank or odds NEVER defines a partition.
# Quantile tiers are relative to the eligible remaining candidates.
def partitions(r,i,prev):
    eligible=cars[r]>0
    for a in prev:eligible&=np.arange(cars.shape[1])[None,:]!=a[:,None]
    def tier(col):
        other=Z[r,:,col];val=Z[r,i,col]
        known=eligible&np.isfinite(other)
        count=known.sum(1)
        # Midrank for ties, missing history is its own group.
        rank=((known&(other>val[:,None])).sum(1)+.5*np.maximum((known&(other==val[:,None])).sum(1)-1,0))/np.maximum(count-1,1)
        return np.where(np.isfinite(val),np.minimum((rank*3).astype(int),2),3)
    # Slow relative strength and recent target occurrence; no hard removal.
    t=tier(30 if prev else 28)
    if prev:
        role=third_group(line[r],Z[r,:,15],i[:,None],prev[0],prev[1]).ravel()
    else:
        role=np.where(np.isfinite(Z[r,i,15]),np.minimum(np.nan_to_num(Z[r,i,15]),3),0).astype(int)
        role=np.where(Z[r,i,16]==1,4,role)
    return np.stack([tier(21),t,role],axis=1).astype(np.int8)

# Remaining field comparisons. Explicit same-line support and competing
# leaders, followers, same-style rivals, and prior pair evidence.
def focusfeat(r,i,prev):
    base=feat(r,i,prev); col=[2,3,4,5,7,8,9,10,11,12,21,22,23,30,33]
    zz=Z[r][:,:,col];own=Z[r,i][:,col]
    ll=line[r];li=line[r,i];p=Z[r,:,15];pi=Z[r,i,15]
    valid=(cars[r]>0)&(np.arange(cars.shape[1])[None,:]!=i[:,None])
    remain=valid.copy()
    for j in prev:remain&=np.arange(cars.shape[1])[None,:]!=j[:,None]
    known=np.isfinite(ll)&np.isfinite(li[:,None]);same=known&(ll==li[:,None])
    rival=known&~same
    style=Z[r,:,14];si=Z[r,i,14]
    similar=np.isfinite(style)&np.isfinite(si[:,None])&(style==si[:,None])
    # Differences to available rivals, not the as-yet unknown outcome.
    ix=np.array([0,1,2,3,4,5,10,11,13,14]);d=zz[:,:,ix]-own[:,None,ix]
    hist=pair[r,i]
    pieces=[base]
    for mask in [remain,remain&same,remain&rival&(p==1),remain&rival&(p>=2),remain&rival&similar]:
        x=np.where(mask[:,:,None],d,np.nan)
        h=np.where(mask[:,:,None],hist,np.nan)
        pieces.extend([mask.sum(1)[:,None],np.nanmax(x,1),np.nanmean(x,1),np.nanmean(h,1)])
    if prev:
        a,b=prev
        # Role relative to actual or enumerated prefix; no actual third used.
        g=third_group(line[r],Z[r,:,15],i[:,None],a,b).ravel()
        pieces.extend([np.eye(GROUPS,dtype=np.float32)[g],(same&remain&(p<pi[:,None])).sum(1)[:,None],(same&remain&(p>pi[:,None])).sum(1)[:,None]])
    return np.hstack(pieces).astype(np.float32)
def arrays(idx,stage):
    n=nfield[idx];r=np.repeat(idx,n);i=np.concatenate([np.arange(v) for v in n])
    prev=[labels[r,k] for k in range(stage)]
    keep=np.ones(len(r),bool)
    for j in prev:keep&=i!=j
    r,i=r[keep],i[keep];prev=[v[keep] for v in prev]
    # Build in chunks to avoid holding many expanded feature matrices.
    x0=state(focusfeat(r[:1],i[:1],[j[:1] for j in prev]),scene_y[r[:1]])
    x=np.empty((len(r),x0.shape[1]),np.float32)
    for k in range(0,len(r),4096):
        z=slice(k,k+4096);x[z]=state(focusfeat(r[z],i[z],[j[z] for j in prev]),scene_y[r[z]])
    groups=np.empty((len(r),3),np.int8)
    for k in range(0,len(r),4096):
        z=slice(k,k+4096);groups[z]=partitions(r[z],i[z],[j[z] for j in prev])
    return x,(i==labels[r,stage]).astype(np.float32),n-stage,Z[r,i,15],groups
BINS=[.01,.025,.05,.1,.2,.35,.5,.7,.9]
def metrics(p,y,sizes,role):
    n=len(sizes);nll=-np.log(np.maximum(p[y==1],1e-15)).sum()/n
    brier=np.square(p-y).sum()/n
    # One-sided calibration mass by role and predicted band. No odds.
    band=np.searchsorted(BINS,p);rr=np.where(np.isfinite(role),np.minimum(role,3),0).astype(int)
    ix=rr*(len(BINS)+1)+band
    count=np.bincount(ix);delta=np.bincount(ix,weights=p-y)
    excess=np.maximum(delta[count>=100],0).sum()/n
    return nll,brier,excess
tune=[]
def train_focus(stage,name):
    # The last six months of the PRIOR year serve as chronological inner validation.
    cutoff=f'{year-1}-07-01';dates=meta.date.to_numpy()
    fitidx=past[dates[past]<cutoff];validx=past[dates[past]>=cutoff]
    x,y,sz,role,groups=arrays(fitidx,stage)
    cand=fit_occurrence(x,y,sz,groups,250,args.threads)
    del x,y,sz,role,groups;gc.collect()
    x,y,sz,role,groups=arrays(validx,stage)
    scores=[]
    _,score_loss=make_score(y,sz,groups)
    for it in [80,140,200,250]:
        p=group_soft(raw(cand,x,it),sz)
        nll,br,over=metrics(p,y,sz,role);ind,coarse=score_loss(p);score=ind+coarse
        tune.append(dict(target=name,rounds=it,nll=nll,brier=br,one_sided_excess=over,coarse_nll=coarse,score=score))
        scores.append((score,it))
    it=min(scores)[1]
    del x,y,sz,role,groups,cand;gc.collect()
    x,y,sz,role,groups=arrays(past,stage)
    model=fit_occurrence(x,y,sz,groups,it,args.threads)
    model.save_model(str(out/(name+'.txt')))
    del x,y,sz,role,groups;gc.collect()
    print('FOCUS FIT',name,it,'train',len(past),'inner validation',len(validx),flush=True)
    return model,it
new1,it1=train_focus(0,'occurrence_first')
new3,it3=train_focus(2,'occurrence_third')
pd.DataFrame(tune).to_csv(out/'inner_validation.csv',index=False)
cfg=dict(year=year,test_races=len(test),train_races=len(past),odds_used=False,first_rounds=it1,third_rounds=it3,exacta='replace first only',trio='replace third only; retain previous first and second',validation='prior year last six months; proper individual + mean structural group NLL',frozen_source='53229931928',objective='individual NLL + mean NLL of three fixed pre-race partitions; no class balancing, no probability suppression')
json.dump(cfg,open(out/'occurrence_config.json','w'),indent=2)
cal={};monthly={};checks={};structural={}
def add(d,key,v):
    if key not in d:d[key]=np.zeros(len(v),float)
    d[key]+=v
def target_stats(month,q,b,hit,role,target,groups=None):
    y=(np.arange(len(q))==hit).astype(float)
    for name,p in [('occurrence',q),('previous_focus',b)]:
        add(monthly,(month,target,name),[1,-np.log(max(p[hit],1e-15)),np.square(p-y).sum()])
        for j,z in enumerate(p):
            add(cal,(month,target,name,int(np.searchsorted(BINS,z)),str(role[j])),[1,z,y[j]])
        if groups is not None:
            for k in range(groups.shape[1]):
                for g in np.unique(groups[:,k]):
                    mask=groups[:,k]==g
                    add(structural,(month,target,name,k,int(g)),[1,p[mask].sum(),y[mask].sum()])
count=0
with gzip.open(args.frozen,'wb',compresslevel=2) as f:
    pickle.dump(cfg,f)
    for n in range(5,10):
        sel=test[nfield[test]==n];pairs,cand,ix=keys(n);k=len(pairs);n3=len(outcomes(n,'trio'))
        for st in range(0,len(sel),64):
            r=sel[st:st+64];bsize=len(r)
            sm=scene_model.predict(F[r],num_threads=args.threads);sm[:,~support]=0;sm/=sm.sum(1,keepdims=True)
            ri=np.repeat(r,n);i=np.tile(np.arange(n),bsize)
            f1=feat(ri,i,[]);ff1=focusfeat(ri,i,[])
            rr=np.repeat(r,k);a,b=np.tile(pairs,(bsize,1)).T;f2=feat(rr,b,[a]);c=np.tile(cand,(bsize,1))
            
            cc=c.ravel();ff3=focusfeat(np.repeat(rr,n-2),cc,[np.repeat(a,n-2),np.repeat(b,n-2)])
            oldord=np.zeros((bsize,k,n-2));neword=np.zeros_like(oldord);q2=np.zeros((bsize,k));base2=np.zeros_like(q2);pfirst=np.zeros((bsize,n));bfirst=np.zeros_like(pfirst)
            for s in np.flatnonzero(support):
                p1=group_soft(raw(m1,state(f1,s)),np.full(bsize,n)).reshape(bsize,n)
                x1=group_soft(raw(new1,state(ff1,s)),np.full(bsize,n)).reshape(bsize,n)
                b1=group_soft(raw(old1,state(ff1,s)),np.full(bsize,n)).reshape(bsize,n)
                p2=group_soft(raw(m2,state(f2,s)),np.full(bsize*n,n-1)).reshape(bsize,k)
                p3=group_soft(raw(old3,state(ff3,s)),np.full(len(rr),n-2)).reshape(bsize,k,n-2)
                x3=group_soft(raw(new3,state(ff3,s)),np.full(len(rr),n-2)).reshape(bsize,k,n-2)
                wt=sm[:,s,None];joint=wt*p1[:,pairs[:,0]]*p2
                oldord+=joint[:,:,None]*p3;neword+=joint[:,:,None]*x3
                q2+=wt*x1[:,pairs[:,0]]*p2;base2+=wt*b1[:,pairs[:,0]]*p2;pfirst+=wt*x1;bfirst+=wt*b1
            prefix=oldord.sum(2);base3=np.zeros((bsize,n3));q3=np.zeros_like(base3)
            for j,key in enumerate(ix.ravel()):
                base3[:,key]+=oldord.reshape(bsize,-1)[:,j];q3[:,key]+=neword.reshape(bsize,-1)[:,j]
            for prob in [q2,base2,q3,base3,pfirst,bfirst]:
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=2e-6)
            assert np.allclose(neword.sum(2),prefix,atol=2e-6)
            for j,r0 in enumerate(r):
                truth=labels[r0];day=meta.date.iloc[r0];month=day[:7]
                hit2=int(np.flatnonzero((pairs==truth[:2]).all(1))[0]);hit3=int(np.flatnonzero((outcomes(n,'trio')==np.sort(truth[:3])).all(1))[0])
                # Realized prefix is used for diagnostic only; both ticket predictions enumerate all prefixes.
                ci=int(np.flatnonzero(cand[hit2]==truth[2])[0]);bv=oldord[j,hit2]/prefix[j,hit2];qv=neword[j,hit2]/prefix[j,hit2]
                target_stats(month,pfirst[j],bfirst[j],truth[0],Z[r0,:n,15],'first',partitions(np.full(n,r0),np.arange(n),[]))
                target_stats(month,qv,bv,ci,Z[r0,cand[hit2],15],'third_given_first_second',partitions(np.full(n-2,r0),cand[hit2],[np.full(n-2,truth[0]),np.full(n-2,truth[1])]))
                target_stats(month,q2[j],base2[j],hit2,np.zeros(k),'exacta')
                target_stats(month,q3[j],base3[j],hit3,np.zeros(n3),'trio')
                add(checks,(month,),[1,-np.log(max(base2[j,hit2],1e-15)),-np.log(max(base3[j,hit3],1e-15))])
                pickle.dump(dict(id=meta.race_id.iloc[r0],day=day,grade=meta.grade.iloc[r0],phase=meta.race_type.iloc[r0],n=n,cars=tuple(map(int,cars[r0,:n])),finish=tuple(map(int,cars[r0,truth])),line=line[r0,:n],q2=q2[j].astype(np.float32),q3=q3[j].astype(np.float32),base2=base2[j].astype(np.float32),base3=base3[j].astype(np.float32),hit2=hit2,hit3=hit3,scene=int(scene_y[r0]),sp=sm[j].astype(np.float32)),f,protocol=5)
                count+=1
            if count%2048<64:print('ODDS-FREE FOCUS INFERENCE',year,count,len(test),flush=True)
    pickle.dump(None,f)
assert count==len(test)
exp=pd.read_csv(old/'target_monthly.csv').query("model == 'focus'").set_index(['month','target'])
for (month,target,name),v in monthly.items():
    if name!='previous_focus':continue
    ref=exp.loc[(month,target)]
    assert v[0]==ref.races and np.allclose(v[1:]/v[0],ref[['nll_sum','brier_sum']].to_numpy(float)/v[0],atol=2e-5,rtol=0),(month,target,v)
def report(d,cols,name):
    pd.DataFrame([list(k)+list(v) for k,v in d.items()],columns=cols).to_csv(out/name,index=False)
report(monthly,['month','target','model','races','nll_sum','brier_sum'],'target_monthly.csv')
report(cal,['month','target','model','prob_band','role','candidates','predicted','actual'],'target_calibration.csv')
report(structural,['month','target','model','partition','group','races','predicted','actual'],'structural_calibration.csv')
(out/'frozen_sha256.txt').write_text(hashlib.sha256(args.frozen.read_bytes()).hexdigest())
print('PREVIOUS FOCUS REPRODUCED; OCCURRENCE FROZEN',count,flush=True)
