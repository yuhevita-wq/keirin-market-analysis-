"""Paired post-freeze diagnostic attribution. No probability correction or training.
Conditioning on realized states/ranks is an oracle diagnostic, never a live predictor.
"""
import argparse,pickle,gzip,hashlib,json,itertools,warnings
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from prices import Prices
from forms import outcomes,fixed,dynamic_trio,choose
from scenario_math import keys
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--frozen',type=Path,required=True);a=p.parse_args()
assert hashlib.sha256(a.frozen.read_bytes()).hexdigest()==(a.out/'frozen_sha256.txt').read_text()
with gzip.open(a.frozen,'rb') as f:
    cfg=pickle.load(f);assert cfg['odds_used'] is False;rows=[]
    while (r:=pickle.load(f)) is not None:rows.append(r)
year=cfg['year']
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
def add(d,k,x):
    if k not in d:d[k]=np.zeros(len(x),float)
    d[k]+=x
def dump(d,k,v,path):
    pd.DataFrame([list(key)+list(x) for key,x in d.items()],columns=k+v).to_csv(path,index=False)
def binv(x,e):return np.searchsorted(e,x,side='right')
EV=[.75,1,1.2,1.4,1.6,2,3,5];PRICE=[3,5,10,20,50,100,300,1000];P=[.001,.003,.01,.02,.05,.1,.2,.35,.5];FE=[1,1.2,1.4,1.6,2,3]
def norm(x):return np.asarray(x,float)/np.sum(x)
def cp(p,s,mask):
    den=p[mask].sum()
    return p[s&mask].sum()/den if den>1e-20 else np.nan
def oracles(p,sel,perm,truth):
    # Marginal P(S), then condition on actual first, actual first-two.
    arr=norm(p);v=[float(arr[sel].sum())]
    for j in range(1,perm.shape[1]):v.append(cp(arr,sel,(perm[:,:j]==truth[:j]).all(1)))
    return v
def structural(key,line,role):
    ln=line[key];ro=role[key]
    same=np.zeros(len(key),int)
    for i,j in itertools.combinations(range(key.shape[1]),2):same+=(ln[:,i]==ln[:,j])&np.isfinite(ln[:,i])&np.isfinite(ln[:,j])
    same=np.where(np.isfinite(ln).all(1),same,-1)
    count=np.sum((ln[:,:,None]==line[None,None,:])&np.isfinite(line[None,None,:]),axis=2)
    pos=np.where(np.isfinite(ro),np.minimum(ro,3),0).astype(int)
    pos=np.where(count==1,4,pos) # separate singleton role
    if key.shape[1]==3:pos=np.sort(pos,axis=1)
    # Same-line multiplicity and role combination; unknown line is its own group.
    sig=(same+1)*125
    for i in range(pos.shape[1]):sig+=pos[:,i]*(5**i)
    return same,sig

def control_pool(n,kind,p,o,hit,line):
    fam,mat=fixed(n,kind)
    val=np.stack([np.ones(len(p)),p,1/o,p*o,(np.arange(len(p))==hit).astype(float)],1).astype(np.float32)
    stats=mat@val
    packs=[(fam,stats,lambda i:mat.indices[mat.indptr[i]:mat.indptr[i+1]])]
    if kind=='trio':
        _,_,mm=dynamic_trio(n,p,line);stats=mm.astype(np.float32)@val
        packs.append((np.full(len(mm),'formation'),stats,lambda i:np.flatnonzero(mm[i])))
    return packs
def matched_control(packs,form,mode):
    family,band,_,ii,z=form;e=z[mode];edge=binv(e,FE);co=binv(z['co'],PRICE);pts=len(ii)
    masks=set();v=[]
    target=tuple(sorted(map(int,ii)))
    # Each control is same race, family, number of points, EV bucket and combined odds bucket.
    for fam,st,get in packs:
        ev=st[:,3]/np.maximum(st[:,0],1) if mode=='flat' else st[:,1]/np.maximum(st[:,2],1e-30)
        co0=1/np.maximum(st[:,2],1e-30)
        cand=np.flatnonzero((fam==family)&(np.rint(st[:,0])==pts)&(binv(ev,FE)==edge)&(binv(co0,PRICE)==co))
        for j in cand:
            kk=tuple(sorted(map(int,get(j))))
            if kk==target or kk in masks:continue
            masks.add(kk);v.append([st[j,1],st[j,4],ev[j]])
    return (len(v),np.mean(v,axis=0)) if v else None
for kind,code in [('exacta',2),('trio',3)]:
    src=Prices(Path('.'),kind)
    want={r['id']:(r['day'],r['cars'],r['finish']) for r in rows}
    try:books=src.load(year,want)
    finally:src.close()
    stage={};daystage={};cross={};coh={};groups={};controls={};formation={};nll={};disp={};disp_price={}
    for i,r in enumerate(rows):
        n=r['n'];key=outcomes(n,kind);h=r[f'h{code}'];truth=r['label'][:code];o=books.get(r['id']);day=r['day']
        pr,ca,ix=keys(n)
        if code==2:perm=pr;mapidx=np.arange(len(pr));order=norm(r['order'].reshape(len(pr),n-2).sum(1));so=r['state_order'].reshape(len(pr),n-2).sum(1)
        else:perm=np.c_[np.repeat(pr,n-2,axis=0),ca.ravel()];mapidx=ix.ravel();order=norm(r['order']);so=r['state_order']
        q=norm(r[f'q{code}']);b,seq,di,seq_order=map(norm,r[f'base{code}']);sq=norm(so) if so.sum()>0 else None
        models={'incumbent':b,'scenario':q,'direct':di,'sequential':seq}
        known=r['scene']!=12;sl,sg=structural(key,r['line'],r['role'])
        # Probability calibration of structural event mass across ALL preserved races, before odds.
        for gname,gg in [('line',sl),('role_line',sg)]:
            for u in np.unique(gg):
                s=gg==u
                for nm,v in models.items():add(groups,(gname,str(u),nm),[1,v[s].sum(),int(s[h])])
        for nm,v in models.items():
            add(nll,(day[:7],nm,int(known)),[1,-np.log(max(v[h],1e-15))])
        # Fixed, predeclared temperature interventions: diagnostics only, no fitted or
        # chosen exponents and no production changes. Test whether global flatness explains error.
        for nm,v in [('incumbent',b),('scenario',q)]:
            for t in [.8,1.,1.1,1.2,1.4,1.6]:
                z=norm(np.maximum(v,1e-15)**t)
                add(disp,(day[:7],nm,t,int(known)),[1,-np.log(max(z[h],1e-15)),np.square(z-(np.arange(len(z))==h)).sum(),z.max()])
                if o is not None:
                    for selname,mask in [('fixed_original_ev',v*o>=1.4),('reselected_ev',z*o>=1.4)]:
                        add(disp_price,(day[:7],nm,t,selname),[mask.sum(),int(mask[h]),z[mask].sum(),v[mask].sum()])
        if o is None:continue
        m=norm(1/o);hit=(np.arange(len(key))==h);ob=binv(o,PRICE)
        hist=np.nanmin(r['history'][key],axis=1);gap=np.nanmax(r['days'][key],axis=1)
        pairidx=list(itertools.combinations(range(code),2))
        ph=np.nanmin(np.stack([r['pair'][key[:,j],key[:,k]] for j,k in pairidx]),axis=0)
        same_style=sum(((r['style'][key[:,j]]==r['style'][key[:,k]])&np.isfinite(r['style'][key[:,j]])&np.isfinite(r['style'][key[:,k]])).astype(int) for j,k in pairidx)
        dis=np.log(np.maximum(seq,1e-15)/np.maximum(di,1e-15))
        def attrib(s):
            s=np.asarray(s,bool);hs=int(s[h]);sel=s[mapidx]
            base_or=oracles(b,sel,perm,truth) if code==2 else [np.nan,np.nan,np.nan]
            sc_or=oracles(order,sel,perm,truth)
            sq_or=oracles(sq,sel,perm,truth) if known and sq is not None else [np.nan]*code
            se_or=oracles(seq_order,sel,perm,truth)
            # Oracle grouping with actual role-line signature, no actual rider identity.
            # Both full distributions share exact same candidate sets.
            return [s.sum(),hs,b[s].sum(),q[s].sum(),seq[s].sum(),di[s].sum(),m[s].sum(),
                cp(b,s,sg==sg[h]),cp(q,s,sg==sg[h]),cp(b,s,sl==sl[h]),cp(q,s,sl==sl[h]),
                *base_or,*sc_or,*sq_or,*se_or]
        metrics=['outcomes','actual','incumbent','scenario','sequential','direct','market','inc_oracle_role','scene_oracle_role','inc_oracle_line','scene_oracle_line']+['inc_order'+str(j) for j in range(code)]+['scene_order'+str(j) for j in range(code)]+['given_scene_order'+str(j) for j in range(code)]+['seq_order'+str(j) for j in range(code)]
        # Same event set under both predictions, preventing selection-set differences from masquerading as improvement.
        for select,v in [('incumbent',b),('scenario',q)]:
            ev=binv(v*o,EV);pb=binv(v,P)
            for e in np.unique(ev):
                s=ev==e
                val=attrib(s);add(stage,(select,'ev',str(e),int(known)),val);add(daystage,(day,select,str(e),int(known)),val)
                for k in np.unique(ob[s]):
                    msk=s&(ob==k);add(cross,(select,int(e),int(k)),[msk.sum(),hit[msk].sum(),b[msk].sum(),q[msk].sum(),seq[msk].sum(),di[msk].sum(),m[msk].sum()])
            # Independent residual cohorts; coarse grouping within odds and predicted probability.
            for name,values in [('prob',pb),('line',sl),('role_line',sg),('history',np.where(np.isfinite(hist),binv(hist,[1,10,30,100,300]),-1)),('days_since',np.where(np.isfinite(gap),binv(gap,[4,10,30,90]),-1)),('pair_history',np.where(np.isfinite(ph),binv(ph,np.log1p([1,3,10,30])),-1)),('same_style',same_style),('model_disagreement',binv(dis,[-1,-.5,-.2,.2,.5,1]))]:
                for e in np.unique(ev[ev>=4]):
                    s=ev==e
                    for pp in np.unique(ob[s]):
                        z=s&(ob==pp)
                        for val in np.unique(values[z]):
                            t=z&(values==val)
                            add(coh,(select,name,str(val),int(e),int(pp),int(known)),[t.sum(),hit[t].sum(),b[t].sum(),q[t].sum(),seq[t].sum(),di[t].sum(),m[t].sum()])
            # Formation-level matched control: same race and type, point count, EV and composite odds band.
            packs=control_pool(n,kind,v,o,h,r['line'])
            for form in choose(v,o,n,kind,r['line']):
                fam,band,mode,ii,z=form
                if z[mode]<1.4:continue
                s=np.isin(np.arange(len(key)),ii);edge=int(binv(z[mode],FE));val=attrib(s)
                add(formation,(select,mode,fam,edge,len(ii),int(known)),val)
                ctrl=matched_control(packs,form,mode)
                if ctrl is not None:
                    count,c=ctrl;add(controls,(select,mode,fam,edge,len(ii)),[1,count,z['prob'],int(h in ii),z[mode],*c])
        if (i+1)%2000==0:print('ATTRIBUTED',kind,year,i+1,len(rows),flush=True)
    common=['outcomes','actual','incumbent','scenario','sequential','direct','market']
    dump(stage,['selection','dimension','band','method_known'],metrics,a.out/f'{kind}_stage.csv')
    dump(daystage,['day','selection','ev_band','method_known'],metrics,a.out/f'{kind}_stage_daily.csv')
    dump(cross,['selection','ev_band','price_band'],common,a.out/f'{kind}_cross_selection.csv')
    dump(coh,['selection','dimension','cohort','ev_band','price_band','method_known'],common,a.out/f'{kind}_cohort.csv')
    dump(groups,['dimension','cohort','model'],['races','predicted','actual'],a.out/f'{kind}_structure_unconditional.csv')
    dump(nll,['month','model','method_known'],['races','nll_sum'],a.out/f'{kind}_independent_nll.csv')
    dump(formation,['selection','mode','family','edge_band','points','method_known'],metrics,a.out/f'{kind}_formation_stage.csv')
    dump(controls,['selection','mode','family','edge_band','points'],['matched_forms','control_count','selected_pred','selected_actual','selected_ev','control_pred','control_actual','control_ev'],a.out/f'{kind}_selection_controls.csv')
    dump(disp,['month','model','exponent','method_known'],['races','nll_sum','brier_sum','max_prob_sum'],a.out/f'{kind}_dispersion.csv')
    dump(disp_price,['month','model','exponent','selection'],['outcomes','actual','predicted','original_predicted'],a.out/f'{kind}_dispersion_selection.csv')
    print('AUDITED',kind,year,len(books),flush=True)
