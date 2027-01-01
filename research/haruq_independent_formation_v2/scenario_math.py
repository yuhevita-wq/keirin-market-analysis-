"""Feasible third-place role groups and probability algebra."""
import numpy as np
from functools import lru_cache
from itertools import permutations,combinations
GROUPS=11
# 0..2 same line as first (head / second / third+)
# 3..5 same line as second only; 6..8 other line; 9 singleton; 10 unknown
def third_group(line,role,candidate,first,second):
    l=np.take_along_axis(line,candidate,axis=1)
    p=np.take_along_axis(role,candidate,axis=1)
    a=np.take_along_axis(line,first[:,None],axis=1)
    b=np.take_along_axis(line,second[:,None],axis=1)
    n=np.sum((l[:,:,None]==line[:,None,:])&np.isfinite(line[:,None,:]),axis=2)
    rel=np.where(l==a,0,np.where(l==b,1,2))
    pos=np.where(p==1,0,np.where(p==2,1,2))
    g=rel*3+pos
    g=np.where(n==1,9,g)
    return np.where(np.isfinite(l)&np.isfinite(p)&np.isfinite(a)&np.isfinite(b),g,10).astype(np.int8)
@lru_cache(None)
def keys(n):
    pair=np.array(list(permutations(range(n),2)),int)
    c=np.array([[i for i in range(n) if i not in k] for k in pair],int)
    comb=list(combinations(range(n),3));lookup={v:i for i,v in enumerate(comb)}
    ix=np.array([[lookup[tuple(sorted((*p,int(i))))] for i in z] for p,z in zip(pair,c)],int)
    return pair,c,ix
def grouped_softmax(v,mask):
    v=np.where(mask,v,-np.inf);hi=v.max(axis=1,keepdims=True)
    e=np.exp(v-hi);return e/e.sum(axis=1,keepdims=True)
def role_mix(group_prob,within_logits,g):
    # group_prob contains ONLY feasible groups, normalized over each pair.
    ans=np.zeros_like(within_logits,dtype=float)
    for c in range(GROUPS):
        mask=g==c;ok=mask.any(1)
        if not ok.any():continue
        ans[ok]+=group_prob[ok,c,None]*grouped_softmax(within_logits[ok],mask[ok])
    assert np.allclose(ans.sum(1),1,atol=2e-6)
    return ans
def marginalize(p1,p2,p3,ix,n):
    q2=(p1[:,keys(n)[0][:,0]]*p2).reshape(len(p1),-1)
    q3=np.zeros((len(p1),len(list(combinations(range(n),3)))),float)
    v=q2[:,:,None]*p3
    for j,k in enumerate(ix.ravel()):q3[:,k]+=v.reshape(len(p1),-1)[:,j]
    assert np.allclose(q2.sum(1),1,atol=2e-6) and np.allclose(q3.sum(1),1,atol=2e-6)
    return q2,q3
def self_test():
    line=np.array([[1,1,1,2,3,3,3]],float);role=np.array([[1,2,3,1,1,2,3]],float)
    c=np.array([[2,3,4,5,6]])
    g=third_group(line,role,c,np.array([0]),np.array([1]))
    assert g.tolist()==[[2,9,6,7,8]]
    q=np.zeros((1,GROUPS));q[0,[2,9,6,7,8]]=.2
    assert np.allclose(role_mix(q,np.zeros_like(c,float),g),.2)
    for n in range(5,10):
        pair,c,ix=keys(n)
        p1=np.ones((1,n))/n;p2=np.ones((1,len(pair)))/(n-1);p3=np.ones((1,len(pair),n-2))/(n-2)
        a,b=marginalize(p1,p2,p3,ix,n)
        assert np.allclose(a,1/len(pair)) and np.allclose(b,1/b.size)
    print('Scenario group feasibility and exacta/trio marginal invariants passed')
if __name__=='__main__':self_test()
