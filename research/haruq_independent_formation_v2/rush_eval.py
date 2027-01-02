"""Same race, same final odds; virtual equal stakes; only aggregate outputs."""
import sys,os,subprocess,pickle,gzip,json,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd
from collections import Counter,defaultdict
from forms import outcomes,choose
from prices import Prices
a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--frozen',type=Path,required=True);a.add_argument('--rush',type=Path,required=True);a=a.parse_args()
assert hashlib.sha256(a.frozen.read_bytes()).hexdigest()==(a.out/'freeze_sha.txt').read_text()
with gzip.open(a.frozen,'rb') as f:
    cfg=pickle.load(f);assert cfg['odds_used'] is False
    rows=[]
    while (r:=pickle.load(f)) is not None:rows.append(r)
p=Prices(Path('.'),'trio')
try:books=p.load(2026,{r['id']:(r['day'],r['cars'],r['finish']) for r in rows})
finally:p.close()
json.dump(dict(p.audit),open(a.out/'price_audit.json','w'))
proc=subprocess.Popen(['node',str(a.rush/'rush_run.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
agg=defaultdict(lambda:np.zeros(8));prob=defaultdict(lambda:np.zeros(3));audit=Counter();cross=defaultdict(lambda:np.zeros(6))
def score(key,ix,estimate,p,o,h):
    if not len(ix):return
    ix=np.asarray(ix,int);assert len(set(ix))==len(ix) and (ix>=0).all()
    hit=int(h in ix);stake=len(ix)
    agg[key]+=np.array([1,stake,hit,o[h]*hit,estimate*stake,p[ix].sum(),hit,1])
for r in rows:
    o=books.get(r['id'])
    if o is None:continue
    keys=['-'.join(str(r['cars'][j]) for j in v) for v in outcomes(r['n'],'trio')]
    req={k:r[k] for k in ['id','phase','grade','card']};req['keys']=keys;req['odds']=dict(zip(keys,map(float,o)))
    for k in ['core','lab','focus']:req[k]=r[k].astype(float).tolist()
    proc.stdin.write(json.dumps(req,allow_nan=False)+'\n');proc.stdin.flush();v=json.loads(proc.stdout.readline())
    if 'error'in v:audit[v['error']]+=1;continue
    audit['matched']+=1;h=r['hit'];m=np.asarray(v['marketP']);norm=1/o;norm/=norm.sum()
    for k,p0 in [('core',r['core']),('lab',r['lab']),('focus',r['focus']),('rush_market',m),('raw_market',norm)]:
        q=np.asarray(p0,float);q/=q.sum();y=np.arange(len(q))==h
        prob[k]+=np.array([1,-np.log(max(q[h],1e-15)),np.square(q-y).sum()])
    # Published RUSH's native rules and both independent models on the same qualified races.
    for mode,z in v['rush'].items():
        n=len(z['ix']);assert n in (4,6)
        if z['qualified']:
            score(('rush_native',mode),z['ix'],z['estimate'],m,o,h)
            for k in ['core','lab','focus']:
                q=r[k];zz=v['fixed'][k+'_'+str(n)]
                score((k+'_same_rush_participation',mode),zz['ix'],zz['estimate'],q,o,h)
                # Probability forecast on SAME selected RUSH tickets, diagnostic only.
                ix=z['ix'];cross[(mode,k)]+=np.array([1,n,q[ix].sum(),int(h in ix),np.dot(q[ix],o[ix]),o[h]*int(h in ix)])
            ix=z['ix'];cross[(mode,'rush_market')]+=np.array([1,n,m[ix].sum(),int(h in ix),np.dot(m[ix],o[ix]),o[h]*int(h in ix)])
        # All races, identical width and no gate, tests formation choice independent of participation.
        score(('rush_ungated',mode),z['ix'],z['estimate'],m,o,h)
    for k in ['core','lab','focus']:
        q=r[k]
        for n in [4,6]:
            z=v['fixed'][k+'_'+str(n)];score((k+'_fixed_all',str(n)),z['ix'],z['estimate'],q,o,h)
        # Native lab policy: choose highest EV in each family/width then disjoint union, threshold 1.4.
        cand=sorted([(z['flat'],len(ix),family,ix) for family,b,mode,ix,z in choose(q,o,r['n'],'trio',r['line']) if mode=='flat' and z['flat']>=1.4],key=lambda z:(-z[0],z[1],z[2]))
        used=set()
        for ev,pts,fam,ix in cand:
            if used.intersection(ix):continue
            used.update(ix)
        if used:
            ix=sorted(used);score((k+'_lab_native','flat'),ix,float(np.mean(q[ix]*o[ix])),q,o,h)
    if audit['matched']%500==0:print('MATCHED',audit['matched'],flush=True)
proc.stdin.close();assert proc.wait()==0
assert audit['matched']>1000,audit
df=pd.DataFrame([list(k)+list(v) for k,v in agg.items()],columns=['strategy','mode','races','points','hits','return_units','estimated_return_units','pred_hits','actual_hits','count'])
df['participation']=df.races/audit['matched'];df['roi']=df.return_units/df.points;df['estimated_roi']=df.estimated_return_units/df.points;df['hit_rate']=df.hits/df.races;df.to_csv(a.out/'paired_policy.csv',index=False)
pd.DataFrame([list(k)+list(v) for k,v in cross.items()],columns=['mode','prob_model','races','points','pred_hits','actual_hits','ev_units','return_units']).to_csv(a.out/'same_rush_tickets.csv',index=False)
pd.DataFrame([[k,*v] for k,v in prob.items()],columns=['model','races','nll_sum','brier_sum']).to_csv(a.out/'paired_probability.csv',index=False)
json.dump(dict(candidate_card_races=len(rows),verified_odds=len(books),matched=audit['matched'],rejected=dict(audit),period='2026-04-01 to 2026-06-30; archived cards and final odds; not a virgin RUSH test',rush_commit='4d2289601bcf5b49bb6608466f5e92229fb4f1ca'),open(a.out/'comparison_config.json','w'),indent=2)
print(df.to_string(index=False))
