"""Matched RUSH replay, flexible alternative widths. No policy chosen on evaluated months."""
import hashlib,gzip,pickle,json,subprocess,argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np,pandas as pd
from forms import outcomes
from prices import Prices
a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--frozen',type=Path,required=True);a.add_argument('--rush',type=Path,required=True);a=a.parse_args()
assert hashlib.sha256(a.frozen.read_bytes()).hexdigest()==(a.out/'freeze_sha.txt').read_text()
with gzip.open(a.frozen,'rb') as f:
    cfg=pickle.load(f);assert cfg['odds_used'] is False
    rows=[]
    while (r:=pickle.load(f)) is not None: rows.append(r)
p=Prices(Path('.'),'trio')
try:books=p.load(2026,{r['id']:(r['day'],r['cars'],r['finish']) for r in rows})
finally:p.close()
json.dump(dict(p.audit),open(a.out/'price_audit.json','w'))
proc=subprocess.Popen(['node',str(a.rush/'guard_run.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
# All policies evaluated on identical overall population; baseline replayed on each selected cohort and matching stake.
agg=defaultdict(lambda:np.zeros(17));changes=defaultdict(Counter);population=Counter();reject=Counter()
def metrics(z,o,h):
    ix=np.array(z['ix'],int);k=len(ix);assert k>=2 and len(set(ix))==k
    if z['mode']=='integer':s=np.array(z['stakes'],float)
    elif z['mode']=='flat':s=np.ones(k)
    elif z['mode']=='dutch':s=(1/o[ix])/(1/o[ix]).sum()*k
    else:raise ValueError(z['mode'])
    hit=int(h in ix);B=s.sum();pay=float((s*o[ix])[ix==h].sum())
    return np.array([1,B,hit,pay,int(hit and pay<B-1e-6),int(hit and abs(pay-B)<=1e-6),int(pay>B+1e-6),z['coreEV']*B,z['coreP'],z['overlap']])
for r in rows:
    o=books.get(r['id'])
    if o is None:continue
    # Provider quotes are decimal tenths; undo floating storage noise, not the quote.
    raw=np.asarray(o,dtype=np.float64);o=np.round(raw,1)
    assert np.allclose(raw,o,rtol=1e-7,atol=1e-5), 'unexpected non-tenth odds'
    keys=['-'.join(str(r['cars'][j]) for j in v) for v in outcomes(r['n'],'trio')]
    req={k:r[k] for k in ['id','phase','grade','card']};req['keys']=keys;req['odds']=dict(zip(keys,map(float,o)));req['core']=r['core'].astype(float).tolist();req['hit']=r['hit']
    proc.stdin.write(json.dumps(req,allow_nan=False)+'\n');proc.stdin.flush();v=json.loads(proc.stdout.readline())
    if 'error'in v:reject[v['error']]+=1;continue
    mm=r['day'][:7];population[mm]+=1;h=r['hit']
    old=v['guard']['rush_original_flat'];b=metrics(old,o,h)
    for name,z in v['guard'].items():
        m=metrics(z,o,h)
        if name.startswith(('original_flat_','original_fractional_','original_integer_no_trigami','nearest_','one_change_','same_family_','flex_')):assert not m[4] and not m[5],(name,m)
        if name.startswith(('nearest_','one_change_','same_family_','flex_')):assert z['coreP']+1e-7>=old['coreP']
        match_stake=m[1]/b[1]
        # Control hit/profit classification preserved under equal scale.
        control=np.array([b[2],b[3]*match_stake,b[6],int(b[2] and not m[2]),int(m[2] and not b[2]),int(b[6] and not m[6]),int(m[6] and not b[6])])
        agg[(mm,name)]+=np.r_[m,control]
        changes[(mm,name)][(6-z["overlap"],len(z["ix"])-z["overlap"],len(z["ix"]))]+=1
    if sum(population.values())%500==0:print('MATCHED',sum(population.values()),flush=True)
proc.stdin.close();assert proc.wait()==0
assert sum(population.values())>1000,(population,reject)
cols=['races','stake','hits','payout','trigami_hits','break_even_hits','profit_hits','expected_payout','predicted_hits','overlap_sum','matched_baseline_hits','matched_baseline_payout','matched_baseline_profit_hits','lost_hits','recovered_hits','lost_profit_hits','recovered_profit_hits']
d=pd.DataFrame([list(k)+list(v) for k,v in agg.items()],columns=['month','policy']+cols)
d['population']=d.month.map(population);d['roi']=d.payout/d.stake;d['baseline_roi_same_cohort']=d.matched_baseline_payout/d.stake
d['hit_rate']=d.hits/d.races;d['hit_rate_all']=d.hits/d.population
d['prediction_roi']=d.expected_payout/d.stake
d.to_csv(a.out/'rush_guard_monthly.csv',index=False)
pd.DataFrame([(m,p,*k,v) for (m,p),c in changes.items() for k,v in c.items()],columns=['month','policy','removed_tickets','added_tickets','points','races']).to_csv(a.out/'rush_guard_changes.csv',index=False)
json.dump(dict(population=dict(population),matched=sum(population.values()),reject=dict(reject),baseline_width=6,alternative_width='variable; no fixed ceiling',criterion='original RUSH control; alternatives require CORE mass >= original and zero losing/break-even hits at recorded prices; no fit',comparison='fixed 100-yen stakes, fractional reference, simulated fixed integer totals 12/18/30 units; no actual purchases',period='2026 Apr-Jun previously inspected retrospective sample; no independent confirmation',production=False),open(a.out/'rush_guard_config.json','w'),indent=2)
g=d.groupby('policy')[cols].sum();g['roi']=g.payout/g.stake;g['same_cohort_baseline_roi']=g.matched_baseline_payout/g.stake;g['hit_rate']=g.hits/g.races
print(g[['races','hits','roi','same_cohort_baseline_roi','hit_rate','trigami_hits','lost_hits','recovered_hits']].to_string(),flush=True)
