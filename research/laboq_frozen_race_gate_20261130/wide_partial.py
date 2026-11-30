"""Partial theory replay: documented wide rank-3 anchor vs ranks 1,2.
NOT an exact v56 reconstruction. The smoothing is the prior GitHub baseline
(20 pseudo-starts at field-average 3/n), not verified as deployed formula.
No odds at decision time available in this study; do not use final odds as input.
"""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import os
sys.path.insert(0, os.environ['RUNNER_TEMP'])
from train import prepare, published_inputs, load, winning_keys

def build(cache):
    prepare(cache)
    lines, paid = published_inputs(cache)
    rows=[]
    coverage=dict(races_seen=0,no_lines=0,unsettled=0,short_history=0,eligible=0)
    for race_id, day, cars, x, groups, outcome, counts, hits in load(cache,lines):
        if day < '2025-04-01': continue
        coverage['races_seen']+=1
        if min(groups)<0:
            coverage['no_lines']+=1;continue
        n=len(cars)
        winners=winning_keys(cars,outcome)['wide']
        official=paid.get(race_id,{}).get('wide',{})
        if set(official)!=winners:
            coverage['unsettled']+=1;continue
        same_counts=np.rint(np.expm1(x[:,5])).astype(int)
        if not np.all(same_counts>0):
            coverage['short_history']+=1;continue
        # Confirmed rank rule; smoothing variant explicitly provisional.
        rate=(x[:,:3].sum(axis=1)*same_counts+20*3/n)/(same_counts+20)
        ranked=sorted(range(n),key=lambda i:(-rate[i],cars[i]))
        a,b,c=ranked[:3]
        pair=lambda i,j:'-'.join(map(str,sorted((cars[i],cars[j]))))
        tickets=[pair(a,c),pair(b,c)]
        payout=sum(official.get(k,0) for k in tickets)
        sizes=sorted([int((groups==g).sum()) for g in set(groups)],reverse=True)
        f=[n,len(sizes),max(sizes),sizes.count(1),rate[a],rate[b],rate[c],
           rate[a]-rate[b],rate[b]-rate[c],rate.std(),same_counts.min(),
           same_counts.mean(),int(groups[a]==groups[b]),int(groups[a]==groups[c]),
           int(groups[b]==groups[c])]
        for i in [a,b,c]:
            f.extend(x[i].tolist())
        rows.append(dict(race_id=race_id,date=day,month=day[:7],tickets=';'.join(tickets),
                         stake=200,payout=payout,**{f'f{i}':float(v) for i,v in enumerate(f)}))
        coverage['eligible']+=1
    return pd.DataFrame(rows),coverage

def stats(d, mask):
    t=d.loc[mask];s=int(t.stake.sum());p=int(t.payout.sum())
    return dict(races=len(t),stake=s,payout=p,profit=p-s,roi=100*p/s if s else None,
                hits=int((t.payout>0).sum()),profit_without_max=p-s-int(t.payout.max()) if len(t) else 0)
def model(name):
    m={'hist':HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=10,random_state=42),
       'rf':RandomForestRegressor(n_estimators=100,max_depth=6,min_samples_leaf=40,n_jobs=2,random_state=42),
       'ridge':Ridge(alpha=20)}[name]
    return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m)
def main():
    cache=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    d,cov=build(cache)
    assert len(d)>0
    d=d.sort_values(['date','race_id'])
    features=[k for k in d if k.startswith('f')]
    monthly=[];ledger=[]
    # Earlier months train; most recent two months select model/threshold; next month untouched.
    months=sorted(d.month.unique())
    for i in range(5,len(months)):
        month=months[i];tr=d[d.month<months[i-2]];va=d[d.month.isin(months[i-2:i])];te=d[d.month==month].copy()
        if len(tr)<500 or len(va)<100:continue
        best=(0,None,None);fitted={}
        for name in ['hist','rf','ridge']:
            m=model(name).fit(tr[features],(tr.payout-tr.stake)/tr.stake)
            fitted[name]=m
            s=m.predict(va[features])
            for t in np.unique(np.r_[0.,np.quantile(s,np.linspace(0,1,21))]):
                v=stats(va,s>=t)
                if v['races']>=20 and v['profit_without_max']>0 and v['profit']>best[0]:
                    best=(v['profit'],name,float(t))
        if best[1] is None:
            te['score']=np.nan;te['buy']=False
        else:
            te['score']=fitted[best[1]].predict(te[features]);te['buy']=te.score>=best[2]
        monthly.append(dict(month=month,train=len(tr),validation=len(va),model=best[1],threshold=best[2],
                            all_buy=stats(te,np.ones(len(te),bool)),gate=stats(te,te.buy)))
        ledger.append(te)
    assert ledger,'no evaluation months'
    z=pd.concat(ledger)
    report=dict(status='partial_documented_wide_theory_not_exact_v56',coverage=cov,
                assumption='same-class rate smoothed with 20 field-average pseudo-starts; tie by car',
                odds_features=False,monthly=monthly,all_buy=stats(z,np.ones(len(z),bool)),
                gate=stats(z,z.buy),no_buy=stats(z,np.zeros(len(z),bool)))
    z.to_csv(out/'race_ledger.csv',index=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
