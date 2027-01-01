"""Standalone formation enumeration and exact EV accounting (no model, no odds inference)."""
from functools import lru_cache
from itertools import combinations,permutations,combinations_with_replacement
import numpy as np

@lru_cache(None)
def outcomes(n,kind):
    return np.array(list((permutations if kind=='exacta' else combinations)(range(n),2 if kind=='exacta' else 3)),dtype=np.int8)

def subsets(n,exclude=()):
    keys=[j for j in range(n) if j not in exclude]
    for b in range(1,1<<len(keys)):
        yield tuple(j for i,j in enumerate(keys) if b>>i&1)

@lru_cache(None)
def fixed(n,kind):
    from scipy.sparse import csr_matrix
    keys=outcomes(n,kind);ix={tuple(k):i for i,k in enumerate(keys)}
    families=[];rows=[];cols=[]
    def add(f,kk):
        kk=set(kk)
        if not kk:return
        i=len(families);families.append(f)
        rows.extend([i]*len(kk));cols.extend(ix[k] for k in sorted(kk))
    if kind=='exacta':
        for a in range(n):
            for b in subsets(n,(a,)):
                add('first_axis',[(a,j) for j in b])
                add('second_axis',[(j,a) for j in b])
                add('reverse',[(a,j) for j in b]+[(j,a) for j in b])
    else:
        for b in subsets(n):
            if len(b)>=3:add('box',combinations(b,3))
        for a,b in combinations(range(n),2):
            for c in subsets(n,(a,b)):
                add('two_axis', [tuple(sorted((a,b,j))) for j in c])
    m=csr_matrix((np.ones(len(rows),np.float32),(rows,cols)),shape=(len(families),len(keys)))
    return np.array(families),m

def dynamic_trio(n,p,lines):
    """General unordered formation using singles, all marginal prefixes, actual lines.
    Not all 511^3 possible slot sets; no hidden hard limit on point count."""
    key=outcomes(n,'trio')
    marginal=np.bincount(key.ravel(),weights=np.repeat(p,3),minlength=n)
    order=np.argsort(-marginal,kind='stable')
    pool={1<<j for j in range(n)}
    for k in range(1,n+1):pool.add(sum(1<<int(j) for j in order[:k]))
    for l in np.unique(lines[np.isfinite(lines)]):
        pool.add(sum(1<<int(j) for j in np.flatnonzero(lines==l)))
    pool=sorted(pool)
    a=np.array([[bool(b>>k&1) for k in range(n)] for b in pool])
    comb=np.array(list(combinations_with_replacement(range(len(pool)),3)),dtype=np.int16)
    mask=np.zeros((len(comb),len(key)),bool)
    for u,v,w in permutations(range(3)):
        mask |= a[comb[:,0,None],key[:,u]] & a[comb[:,1,None],key[:,v]] & a[comb[:,2,None],key[:,w]]
    return comb,a,mask

def bands(points):
    return np.searchsorted([1,2,4,8,16,32],points,side='left')

def evaluate(p,o,indices):
    i=np.asarray(indices,int);x=p[i];v=o[i];co=1/np.sum(1/v)
    return dict(pts=len(i),prob=float(x.sum()),co=float(co),flat=float(np.mean(x*v)),dutch=float(x.sum()*co))

def choose(p,o,n,kind,lines):
    """Before any label: best candidate per family, point band, and allocation.
    Disjoint tickets inside each candidate; duplicate slot representations don't double count."""
    p=np.asarray(p,float);o=np.asarray(o,float)
    if len(p)!=len(outcomes(n,kind)) or len(o)!=len(p) or not np.isclose(p.sum(),1) or np.any(p<0) or np.any(~np.isfinite(o)) or np.any(o<1):
        raise ValueError('invalid probability/price book')
    fam,m=fixed(n,kind);values=np.stack([np.ones(len(p)),p,1/o,p*o],axis=1).astype(np.float32)
    stats=m@values
    masks=lambda i:m.indices[m.indptr[i]:m.indptr[i+1]]
    allresults=[]
    def pick(fam,stats,get):
        valid=stats[:,0]>0
        pts=np.rint(stats[:,0]).astype(int);band=bands(pts)
        for f in np.unique(fam):
            for b in np.unique(band[(fam==f)&valid]):
                ix=np.flatnonzero(valid&(fam==f)&(band==b))
                mass=stats[ix,1];co=1/stats[ix,2];flat=stats[ix,3]/pts[ix]
                for mode,e in [('flat',flat),('dutch',mass*co)]:
                    i=ix[np.argmax(e)]
                    t=np.asarray(get(i),int);d=evaluate(p,o,t)
                    allresults.append((str(f),int(b),mode,t,d))
    pick(fam,stats,masks)
    if kind=='trio':
        _,_,mask=dynamic_trio(n,p,lines)
        x=mask.astype(np.float32)@values
        pick(np.full(len(mask),'formation'),x,lambda i:np.flatnonzero(mask[i]))
    return allresults

def self_test():
    n=5;key=outcomes(n,'exacta')
    p=np.ones(len(key))/len(key);o=np.full(len(key),15.)
    assert len(fixed(n,'exacta')[0])==n*3*(2**(n-1)-1)
    for f,b,m,t,d in choose(p,o,n,'exacta',np.full(n,np.nan)):
        assert len(set(t))==d['pts'] and np.isclose(d['flat'],.75) and np.isclose(d['dutch'],.75)
        if f=='reverse':assert set(map(tuple,key[t]))=={tuple(reversed(q)) for q in key[t]}
        if f=='first_axis':assert len(set(key[t,0]))==1
        if f=='second_axis':assert len(set(key[t,1]))==1
    key=outcomes(n,'trio');p=np.ones(len(key))/len(key);o=np.full(len(key),7.5)
    for f,b,m,t,d in choose(p,o,n,'trio',np.full(n,np.nan)):
        assert len(set(t))==d['pts'] and np.isclose(d['flat'],.75) and np.isclose(d['dutch'],.75)
    # Unequal odds: equal-return and equal-stake EV differ.
    d=evaluate(np.array([.1,.3,.6]),np.array([20.,4.,2.]),[0,1])
    assert np.isclose(d['flat'],1.6) and np.isclose(d['dutch'],.4/(.05+.25))
if __name__=='__main__':
    self_test();print('Formation invariants passed')
