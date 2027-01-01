"""Shared grouped categorical boosting used by BOTH production training and smoke tests.
No odds, market probabilities or returns accepted here.
"""
import gc
import numpy as np
import lightgbm as lgb

def softmax(v,sizes):
    st=np.r_[0,np.cumsum(sizes)[:-1]]
    mx=np.maximum.reduceat(v,st)
    e=np.exp(v-np.repeat(mx,sizes))
    return e/np.repeat(np.add.reduceat(e,st),sizes)

def fitgroup(x,y,sizes,configs,threads=4,min_leaf=200):
    sizes=np.asarray(sizes,dtype=int)
    y=np.asarray(y,dtype=np.float32)
    assert len(x)==len(y)==sizes.sum()
    assert np.all(np.add.reduceat(y,np.r_[0,np.cumsum(sizes)[:-1]])==1)
    def objective(pred,ds):
        p=softmax(pred,sizes)
        return p-y,np.maximum(p*(1-p),1e-6)
    # Settings which affect bin construction MUST match training settings.
    common=dict(max_bin=31,min_data_in_leaf=min_leaf,feature_pre_filter=False,
                num_threads=threads,verbosity=-1,force_col_wise=True)
    ds=lgb.Dataset(x,label=y,free_raw_data=True,params=common)
    ds.construct()
    del x
    gc.collect()
    models={}
    for name,leaves,rounds in configs:
        params=dict(common,objective=objective,metric='None',learning_rate=.04,
                    num_leaves=leaves,max_depth=8,lambda_l2=18,feature_fraction=.8,
                    max_delta_step=1.5,seed=2027)
        models[name]=lgb.train(params,ds,num_boost_round=rounds)
    return models
