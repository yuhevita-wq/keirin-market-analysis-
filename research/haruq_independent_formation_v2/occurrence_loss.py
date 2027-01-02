"""Proper grouped scores at individual and pre-race structural group level.
Neither group definition nor optimization admits odds or market probabilities.
"""
import numpy as np

def partition_codes(groups,sizes):
    rid=np.repeat(np.arange(len(sizes)),sizes)
    return [rid*16+g.astype(int) for g in groups.T]

def soft(v,sizes):
    st=np.r_[0,np.cumsum(sizes)[:-1]]
    e=np.exp(v-np.repeat(np.maximum.reduceat(v,st),sizes))
    return e/np.repeat(np.add.reduceat(e,st),sizes)

def make_score(y,sizes,groups):
    y=np.asarray(y,float);sizes=np.asarray(sizes,int)
    assert len(y)==sizes.sum()==len(groups) and np.all((groups>=0)&(groups<16))
    assert np.all(np.add.reduceat(y,np.r_[0,np.cumsum(sizes)[:-1]])==1)
    codes=partition_codes(groups,sizes)
    truth=[np.bincount(c,weights=y,minlength=int(c.max())+1)[c] for c in codes]
    weight=1/len(codes)
    def objective(logits,ds=None):
        p=soft(logits,sizes);grad=p-y
        for c,t in zip(codes,truth):
            mass=np.bincount(c,weights=p,minlength=int(c.max())+1)[c]
            grad+=weight*(p-t*p/np.maximum(mass,1e-300))
        # Positive upper bound on diagonal curvature of individual plus grouped logloss.
        return grad,np.maximum(2*p*(1-p),1e-6)
    def loss(p):
        individual=-np.log(np.maximum(p[y==1],1e-300)).mean()
        coarse=[]
        for c in codes:
            mass=np.bincount(c,weights=p,minlength=int(c.max())+1)[c]
            coarse.append(-np.log(np.maximum(mass[y==1],1e-300)).mean())
        return individual,float(np.mean(coarse))
    return objective,loss

def fit_occurrence(x,y,sizes,groups,rounds,threads):
    import lightgbm as lgb
    objective,_=make_score(y,sizes,groups)
    common=dict(max_bin=31,min_data_in_leaf=200,feature_pre_filter=False,num_threads=threads,verbosity=-1,force_col_wise=True)
    ds=lgb.Dataset(x,label=y,free_raw_data=True,params=common)
    params=dict(common,objective=objective,metric='None',learning_rate=.04,num_leaves=31,max_depth=8,lambda_l2=18,feature_fraction=.8,max_delta_step=1.5,seed=2027)
    return lgb.train(params,ds,num_boost_round=rounds)

def smoke():
    rng=np.random.default_rng(2027);sizes=np.array([5,7,4]);y=np.zeros(sizes.sum());y[[4,8,12]]=1
    g=rng.integers(0,3,size=(len(y),3));v=rng.normal(size=len(y))
    obj,loss=make_score(y,sizes,g);a,h=obj(v)
    for i in range(len(v)):
        d=np.zeros(len(v));d[i]=1e-5
        numerical=(sum(loss(soft(v+d,sizes)))-sum(loss(soft(v-d,sizes))))*len(sizes)/(2e-5)
        assert abs(a[i]-numerical)<1e-6,(i,a[i],numerical)
    assert np.all(h>0)
    assert np.allclose(np.add.reduceat(a,np.r_[0,np.cumsum(sizes)[:-1]]),0)
    # Rare observed winner must be pushed UP, not suppressed.
    v[4]=-20
    assert obj(v)[0][4]<0
    print('Group probability gradient, conservation, rare-event response verified')
if __name__=='__main__':smoke()
