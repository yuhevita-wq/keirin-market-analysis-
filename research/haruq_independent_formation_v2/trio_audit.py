"""Audit strict trigami, break-even, profitable hit and recovered/lost winners."""
import os,sys,subprocess,pickle,gzip,json,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd
from collections import Counter,defaultdict
from forms import outcomes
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
proc=subprocess.Popen(['node',str(a.rush/'trio_run.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
agg=defaultdict(lambda:np.zeros(11));pairs=defaultdict(lambda:np.zeros(8));width=defaultdict(lambda:np.zeros(3));audit=Counter();feas=defaultdict(lambda:np.zeros(3))
def scored(ix,o,h,mode,p,est,robust):
    ix=np.asarray(ix,int);k=len(ix);hit=int(h in ix);co=1/np.sum(1/o[ix])
    stake=k # 100 per point nominal equal total for both; fractional dutch reference
    payout=(o[h] if mode=='flat' else co*k)*hit
    return np.array([1,k,hit,int(hit and payout<stake-1e-6),int(hit and abs(payout-stake)<=1e-6),int(payout>stake+1e-6),payout,est*stake,robust*stake,p[ix].sum(),stake])
for r in rows:
    o=books.get(r['id'])
    if o is None:continue
    keys=['-'.join(str(r['cars'][j]) for j in v) for v in outcomes(r['n'],'trio')]
    req={k:r[k] for k in ['id','phase','grade','card']};req['keys']=keys;req['odds']=dict(zip(keys,map(float,o)));req['core']=r['core'].astype(float).tolist();req['hit']=r['hit']
    proc.stdin.write(json.dumps(req,allow_nan=False)+'\n');proc.stdin.flush();v=json.loads(proc.stdout.readline())
    if 'error'in v:audit[v['error']]+=1;continue
    audit['matched']+=1;h=r['hit'];q=r['core'].astype(float);month=r['day'][:7];out={}
    for mode in ['formation','return']:
        z=v['rush'][mode];ix=z['ix'];p0=float(np.mean(q[ix]*o[ix]));x=scored(ix,o,h,'flat',q,p0,z['estimate'])
        out['rush_actual_'+mode+'_all']=x
        if z['qualified']:out['rush_actual_'+mode]=x
    sel=v['select']
    for name,z in sel['result'].items():
        x=scored(z['ix'],o,h,z['mode'],q,z['coreEV'],z['rushEV'])
        if 'no_trigami' in name or 'ev14' in name:assert not x[3] and not x[4],(name,x)
        out[name]=x
        feas[(month,name)]+=np.array([1,sel['available'][name],int(sel['hitFeasible'].get(name,False))])
    for name,x in out.items():
        agg[(month,name)]+=x;width[(month,name,int(x[1]))]+=np.array([1,x[5],x[6]])
    # Common population: lost/recovered PROFITABLE winning outcomes, not merely more hits.
    for old,new in [('core_variable_ev14','core_probability_ev14'),('core_variable_ev14','core_absolute_net_ev14'),('core6_ev14','core_probability_ev14'),('core6_ev14','core_absolute_net_ev14'),('rush_actual_formation','core_probability_ev14'),('rush_actual_formation','core_absolute_net_ev14'),('rush6_unconstrained','rush6_no_trigami'),('rush6_no_trigami','rush_variable_no_trigami'),('consensus6_no_trigami','consensus_variable_no_trigami'),('core6_ev14','core_variable_ev14'),('agreement6_ev14','agreement_variable_ev14'),('agreement6_dutch_ev14','agreement_variable_dutch_ev14'),('rush_actual_formation','agreement_variable_ev14'),('rush_actual_return','agreement_variable_ev14')]:
        b=out.get(old,np.zeros(11));c=out.get(new,np.zeros(11));pairs[(month,old,new)]+=np.array([1,int(b[0] and c[0]),int(b[5] and c[5]),int(not b[5] and c[5]),int(b[5] and not c[5]),b[6],c[6],int(not b[0] and c[0])])
    if audit['matched']%500==0:print('MATCHED',audit['matched'],flush=True)
proc.stdin.close();assert proc.wait()==0
assert audit['matched']>1000,audit
cols=['races','points','hits','trigami_hits','break_even_hits','profit_hits','return_units','core_ev_units','rush_ev_units','core_pred_hits','stake_units']
d=pd.DataFrame([list(k)+list(v) for k,v in agg.items()],columns=['month','policy']+cols);d['roi']=d.return_units/d.stake_units;d['profit_hit_rate']=d.profit_hits/d.races;d.to_csv(a.out/'trio_policy_monthly.csv',index=False)
pd.DataFrame([list(k)+list(v) for k,v in pairs.items()],columns=['month','old','new','all_races','both_participate','both_profit_hit','recovered_profit_hit','lost_profit_hit','old_return','new_return','new_only_participation']).to_csv(a.out/'trio_recovered_lost.csv',index=False)
pd.DataFrame([list(k)+list(v) for k,v in width.items()],columns=['month','policy','points','races','profit_hits','return_units']).to_csv(a.out/'trio_width.csv',index=False)
pd.DataFrame([list(k)+list(v) for k,v in feas.items()],columns=['month','policy','races_with_candidate','valid_candidates','races_with_actual_profitable_eligible_candidate']).to_csv(a.out/'trio_feasibility.csv',index=False)
json.dump(dict(matched=audit['matched'],coverage=dict(audit),period='2026 Apr-Jun archived final odds, exploratory (RUSH previously inspected period)',model='frozen independent CORE; RUSH median economic score only',dutch='fractional equal payout, not rounded 100-yen allocations',production=False),open(a.out/'trio_audit_config.json','w'),indent=2)
print(d.groupby('policy')[cols].sum().assign(roi=lambda x:x.return_units/x.stake_units).to_string(),flush=True)
