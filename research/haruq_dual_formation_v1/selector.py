"""Shadow formation selector: no wagering, accepts a normalized pre-race distribution and actual quote book.
The training audit produces a calibration table; without it no candidate is approved.
"""
import numpy as np
import pandas as pd
from forms import choose,outcomes,dynamic_trio

def layout(n,kind,family,ii,p,lines,cars):
    tickets=outcomes(n,kind)[ii];car=lambda a: [int(cars[j]) for j in sorted(set(a))]
    if kind=='exacta':
        if family=='first_axis':return {'first':car(tickets[:,0]),'second':car(tickets[:,1])}
        if family=='second_axis':return {'first':car(tickets[:,0]),'second':car(tickets[:,1])}
        common=set(tickets[0])
        for v in tickets:common &=set(v)
        a=min(common);b=set(tickets.ravel())-{a}
        return {'axis':car([a]),'partners':car(b),'reverse':True}
    if family=='box':return {'box':car(tickets.ravel())}
    if family=='two_axis':
        common=set(tickets[0])
        for v in tickets:common &=set(v)
        first,second=sorted(common)[:2]
        return {'slots':[car([first]),car([second]),car(set(tickets.ravel())-{first,second})]}
    comb,a,mask=dynamic_trio(n,p,lines)
    target=np.zeros(mask.shape[1],bool);target[ii]=True
    j=int(np.flatnonzero(np.all(mask==target,axis=1))[0])
    return {'slots':[car(np.flatnonzero(a[k])) for k in comb[j]]}

def table_factor(table):
    lookup={}
    for r in table.itertuples(index=False):
        lookup[r.level,r.key]=float(r.factor)
    levels=['mode+family+band+co_band','mode+family+band','mode+family','mode']
    def factor(mode,family,band,cb):
        parts=[mode,family,str(band),str(cb)]
        for level,num in zip(levels,[4,3,2,1]):
            key=(level,'|'.join(parts[:num]))
            if key in lookup:return max(0.,min(1.,lookup[key]))
        return 0.
    return factor

def select(cars,kind,p,quotes,lines,calibration,mode,threshold=1.4):
    """Return shadow-eligible nonoverlapping formations after fixed candidate selection.
    p MUST be obtained with the selected probability model; selection factor audited separately.
    quotes: dict car tuple -> decimal odds. No imputation or missing prices.
    """
    cars=tuple(map(int,cars));n=len(cars)
    if len(set(cars))!=n or tuple(sorted(cars))!=cars or mode not in ('flat','dutch'):raise ValueError('invalid roster or allocation')
    keys=[tuple(cars[j] for j in k) for k in outcomes(n,kind)]
    if set(keys)!=set(quotes):return {'status':'incomplete_odds','formations':[]}
    o=np.array([quotes[k] for k in keys],float);p=np.asarray(p,float);lines=np.asarray(lines,float)
    factor=table_factor(calibration)
    eligible=[]
    for family,band,m,ii,z in choose(p,o,n,kind,lines):
        if m!=mode:continue
        cb=int(np.searchsorted([3,5,10,20,50,100,300],z['co'],side='right'))
        f=factor(m,family,band,cb);ev=z[m]*f
        if ev>=threshold:eligible.append((ev,family,ii,z,f))
    used=set();result=[]
    for ev,family,ii,z,f in sorted(eligible,key=lambda x:(-x[0],len(x[2]),x[1])):
        if used.intersection(ii):continue
        used.update(ii)
        result.append(dict(kind=kind,family=family,formation=layout(n,kind,family,ii,p,lines,cars),tickets=[keys[j] for j in ii],prob=z['prob'],combined_odds=z['co'],flat_ev=z['flat'],dutch_ev=z['dutch'],correction_factor=f,conservative_ev=ev,points=len(ii)))
    return {'status':'shadow_only_unvalidated','allocation':mode,'formations':result}

if __name__=='__main__':
    for kind in ['exacta','trio']:
        n=5;car=list(range(1,6));keys=[tuple(car[j] for j in k) for k in outcomes(n,kind)]
        p=np.ones(len(keys))/len(keys);o={k:len(keys)*2. for k in keys}
        cal=pd.DataFrame([dict(level='mode',key='flat',factor=.8)])
        s=select(car,kind,p,o,np.full(n,np.nan),cal,'flat')
        assert s['formations']
        tickets=[t for f in s['formations'] for t in f['tickets']]
        assert len(set(tickets))==len(tickets)
        assert all(f['conservative_ev']>=1.4 for f in s['formations'])
        assert not select(car,kind,p,o,np.full(n,np.nan),pd.DataFrame(columns=['level','key','factor']),'flat')['formations']
    print('Shadow formation selector tests passed')
