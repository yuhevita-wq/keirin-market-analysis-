"""Post-freeze error attribution. Odds are read only here, never for model fitting."""
import argparse,gzip,pickle,hashlib,itertools
from pathlib import Path
from collections import defaultdict
import pandas as pd,numpy as np
from forms import outcomes,choose
from prices import Prices
p=argparse.ArgumentParser();p.add_argument('--kind',required=True);p.add_argument('--frozen',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
assert hashlib.sha256(a.frozen.read_bytes()).hexdigest()==(a.out/'replay_sha256.txt').read_text()
def bins(x,edges):return np.searchsorted(edges,x,side='right')
def aggregate(acc,key,vals):
    if key not in acc:acc[key]=np.zeros(len(vals),float)
    acc[key]+=vals
def report(acc,keys,values,path):
    pd.DataFrame([list(k)+list(v) for k,v in acc.items()],columns=keys+values).sort_values(keys).to_csv(path,index=False)
def oracle(ordered,perm,selected,truth):
    p=ordered
    o=[p[selected].sum()]
    for j in range(1,perm.shape[1]):
        m=(perm[:,:j]==truth[:j]).all(1)
        den=p[m].sum()
        o.append(p[m&selected].sum()/den if den>0 else 0.)
    return o
with gzip.open(a.frozen,'rb') as f:
    cfg=pickle.load(f);r=pickle.load(f)
    src=Prices(Path('.'),a.kind)
    try:
        while r is not None:
            year=int(r['day'][:4]);rr=[]
            while r is not None and int(r['day'][:4])==year:
                rr.append(r);r=pickle.load(f)
            books=src.load(year,{x['id']:(x['day'],x['cars'],x['finish']) for x in rr})
            groups=defaultdict(dict);stage={};within={}
            pop=0
            for x in rr:
                o=books.get(x['id'])
                if o is None:continue
                pop+=1;n=x['n'];key=outcomes(n,a.kind);q=x['q'].astype(float);q/=q.sum()
                seq=x['seq'].astype(float);direct=x['direct'].astype(float);m=1/o;m/=m.sum();h=x['hit'];hit=(np.arange(len(q))==h).astype(float)
                ev=bins(q*o,[.75,1,1.2,1.4,1.6,2,3,5]);price=bins(o,[3,5,10,20,50,100,300,1000]);pb=bins(q,[.001,.003,.01,.02,.05,.1,.2,.35,.5])
                roles=x['role'][key];ln=x['line'][key];pairs=list(itertools.combinations(range(key.shape[1]),2))
                same=sum((ln[:,i]==ln[:,j])&np.isfinite(ln[:,i])&np.isfinite(ln[:,j]) for i,j in pairs)
                same=np.where(np.isfinite(ln).all(1),same,-1)
                hist=np.nanmin(x['history'][key],axis=1);gap=np.nanmax(x['days'][key],axis=1)
                pair=np.nanmin(np.stack([x['pair'][key[:,i],key[:,j]] for i,j in pairs]),axis=0)
                dis=np.log(np.maximum(seq,1e-15)/np.maximum(direct,1e-15))
                same_style=np.sum([(x['style'][key[:,i]]==x['style'][key[:,j]]) for i,j in pairs],axis=0)
                fields={'p_price':pb,'line':same,'role':np.array(['/'.join(str(int(v)) if np.isfinite(v) else '?' for v in (row if a.kind=='exacta' else sorted(row))) for row in roles]),'history':np.where(np.isfinite(hist),bins(hist,[1,10,30,100,300]),-1),'days_since':np.where(np.isfinite(gap),bins(gap,[4,10,30,90]),-1),'pair_history':np.where(np.isfinite(pair),bins(pair,np.log1p([1,3,10,30])),-1),'component_disagreement':bins(dis,[-1,-.5,-.2,.2,.5,1]),'same_style':same_style}
                vals=np.stack([np.ones(len(q)),hit,q,m,seq,direct],1)
                for name,field in fields.items():
                    for i,v in enumerate(field):
                        aggregate(groups[name],(int(ev[i]),int(price[i]),str(v)),vals[i])
                if a.kind=='exacta':perm=key;idx=np.arange(len(key));raw=x['ordered'].astype(float)
                else:
                    perm=np.array(list(itertools.permutations(range(n),3)));lookup={tuple(k):i for i,k in enumerate(key)}
                    idx=np.array([lookup[tuple(sorted(k))] for k in perm]);raw=x['ordered'].astype(float)
                # Use raw sequential distribution to attribute each stage exactly.
                truth=x['label'][:perm.shape[1]]
                for b in np.unique(ev):
                    sel=ev==b;obs=hit[sel].sum();v=oracle(raw,perm,sel[idx],truth)
                    if a.kind=='exacta':
                        full=oracle(q,perm,sel,truth)
                    else:full=[np.nan,np.nan]
                    aggregate(stage,(int(b),),[1,sel.sum(),q[sel].sum(),seq[sel].sum(),direct[sel].sum(),*v,obs,*full])
                if year>=2025:
                    for family,band,mode,ii,z in choose(q,o,n,a.kind,x['line']):
                        if mode!='dutch':continue
                        b=int(bins(z[mode],[1,1.2,1.4,1.6,2,3]));sel=np.isin(idx,ii);obs=int(h in ii)
                        v=oracle(raw,perm,sel,truth)
                        aggregate(within,(family,str(band),b,len(ii)),[1,q[ii].sum(),seq[ii].sum(),direct[ii].sum(),*v,obs])
            for name,acc in groups.items():report(acc,['ev_band','price_band','cohort'],['outcomes','actual','mix','market','sequential','direct'],a.out/f'{year}_{name}.csv')
            col=['races','outcomes','mix','sequential','direct','raw_seq','oracle1']+(['oracle2'] if a.kind=='trio' else [])+['actual','full_mix','full_oracle1']
            report(stage,['ev_band'],col,a.out/f'{year}_stage.csv')
            if within:report(within,['family','band','edge_band','points'],['forms','mix','sequential','direct','raw_seq','oracle1']+(['oracle2'] if a.kind=='trio' else [])+['actual'],a.out/f'{year}_formation_stage.csv')
            print('matched',year,pop,flush=True)
    finally:src.close()
