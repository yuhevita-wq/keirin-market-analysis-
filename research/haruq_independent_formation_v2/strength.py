"""Day-synchronous rating and form features derived solely from prior official results."""
import numpy as np
from collections import defaultdict,deque
from scipy.special import expit

NAMES=['rating_slow','rating_fast','rating_gap','days_since','career_n']
for k in (5,15,45):
    NAMES += [f'last{k}_{x}' for x in ('n','win','second','third','top2','top3','rank','opponent','surprise')]
NAMES += ['prior_venue_n','prior_venue_win','prior_venue_top2','prior_venue_top3','prior_venue_rank','prior_role_n','prior_role_win','prior_role_top2','prior_role_top3','prior_role_rank','prior_grade_n','prior_grade_win','prior_grade_top2','prior_grade_top3','prior_grade_rank','prior_phase_n','prior_phase_win','prior_phase_top2','prior_phase_top3','prior_phase_rank']
def features(ids,cars,rank,dates,track,role,grade,phase):
    n=len(ids);out=np.full((n,9,len(NAMES)),np.nan,np.float32)
    maxid=int(ids.max())+1
    slow=np.zeros(maxid);fast=np.zeros(maxid);counts=np.zeros(maxid,int);last=np.full(maxid,-1,int)
    hist=defaultdict(lambda:deque(maxlen=45));context=defaultdict(lambda:np.zeros(5,float));pending=[]
    days=np.array(dates,dtype='datetime64[D]').astype('int64')
    def apply():
        for player,day,rs,rf,v,keys in pending:
            slow[player]+=rs;fast[player]+=rf;counts[player]+=1;last[player]=day
            hist[player].append(v)
            for key in keys:context[key]+=np.array([1,v[0],v[3],v[4],v[5]])
    prev=-1
    for r in range(n):
        day=days[r]
        if day!=prev:apply();pending=[];prev=day
        num=int(np.count_nonzero(cars[r]));ii=ids[r,:num];rr=np.asarray(rank[r,:num],float)
        valid=(ii>0)&np.isfinite(rr);sr=slow[ii];fr=fast[ii]
        for j,player in enumerate(ii):
            if player<=0:continue
            keys=[(int(player),typ,float(val)) if np.isfinite(val) else None for typ,val in enumerate((track[r],role[r,j],grade[r],phase[r]))]
            v=[sr[j],fr[j],fr[j]-sr[j],day-last[player] if last[player]>=0 else np.nan,counts[player]]
            h=np.asarray(hist[player],float)
            for k in (5,15,45):
                if len(h):a=h[-k:];v.extend([len(a),*np.mean(a,axis=0)])
                else:v.extend([0]+[np.nan]*8)
            for key in keys:
                t=context[key] if key is not None else np.zeros(5)
                v.extend([t[0],*(t[1:]/t[0] if t[0] else [np.nan]*4)])
            out[r,j]=v
            other=valid & (np.arange(num)!=j) & (rr!=rr[j])
            if not valid[j] or not other.any():continue
            wins=(rr[j]<rr[other]).astype(float)
            ds=np.mean(wins-expit(sr[j]-sr[other]));df=np.mean(wins-expit(fr[j]-fr[other]))
            # Fixed slow/fast ratings are features, not direct probability forecasts.
            obs=[float(rr[j]==1),float(rr[j]==2),float(rr[j]==3),float(rr[j]<=2),float(rr[j]<=3),(rr[j]-1)/max(1,num-1),float(np.mean(sr[other])),float(ds)]
            pending.append((int(player),day,.14*ds,.55*df,obs,[k for k in keys if k is not None]))
    return out

if __name__=='__main__':
    ids=np.tile(np.arange(1,10),(3,1));c=ids.copy();rank=c.copy()
    x=features(ids,c,rank,['2023-01-01','2023-01-01','2023-01-02'],np.ones(3),np.ones((3,9)),np.ones(3),np.ones(3))
    assert np.all(x[:2,:,0]==0) and x[2,0,0]>0 and x[2,-1,0]<0
    assert x[2,0,NAMES.index('last5_n')]==2 and x[2,0,NAMES.index('last5_win')]==1
    print('day-synchronous ratings and history test passed')
