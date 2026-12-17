def export(h):
 return [float(h._baseline_prediction.item()),[[[int(n['feature_idx']),float(n['num_threshold']),int(n['missing_go_to_left']),int(n['left']),int(n['right']),float(n['value'])] for n in p[0].nodes] for p in h._predictors]]
import keirin_data as kd,json,pandas as pd,numpy as np,itertools,hashlib,os
from sklearn.ensemble import HistGradientBoostingClassifier
def get(start,end):
 rows=[]
 for r in kd.iter_races(start,end):
  f=r['features'];d=f['race'];i=r['race_id'];b=r['final_odds']
 
  es={str(int(e['car_no'])):e for e in f['entries']}
  p={k:1/v[0] for k,v in b['3rentan'].items()}
  total=sum(p.values())
  from collections import Counter
  probs={m:Counter() for m in b}
  for k,v in p.items():
   a,c,e=k.split('-');v/=total
   probs['3rentan'][k]=v
   probs['2shatan'][a+'-'+c]+=v
   probs['2shafuku']['-'.join(sorted([a,c]))]+=v
   probs['3renpuku']['-'.join(sorted([a,c,e]))]+=v
   for pair in itertools.combinations(sorted([a,c,e]),2):probs['wide']['-'.join(pair)]+=v
  for m,book in b.items():
   if 'waku' in m:continue
   y=r['labels']['payout_yen'][m]
   for k,(o,h) in book.items():
    if o<3.5 or (o>10 and probs[m][k]<0.10):continue
    a=[es[z] for z in k.split('-')]
    row=[i,d['race_date'],m,k,o,h,y.get(k,0),probs[m][k],int(a[0]['line_id']==a[1]['line_id']),len(es)]
    for e in a:row.extend([e['score'],e['line_position'],e['line_size'],e['win_rate'],e['top3_rate']])
    rows.append(row)
 q=pd.DataFrame(rows,columns=['id','day','market','key','odds','hi','pay','market_p','line','n']+['f'+str(k) for k in range(15)])
 return q
def digest(t):
 return hashlib.sha256(''.join(sorted(f'{i},{m},{k},{p:.8f}\n' for i,m,k,p in zip(t.id,t.market,t.key,t.p))).encode()).hexdigest()
if __name__=='__main__':
 os.makedirs('monte-out',exist_ok=True)
 for start in reversed(pd.date_range('2023-07','2026-07',freq='4MS')):
  a,b,c=[(start+pd.DateOffset(months=k)).strftime('%Y-%m') for k in [-4,0,4]]
  q=get(a+'-01',(start+pd.DateOffset(months=4)-pd.Timedelta(days=1)).strftime('%Y-%m-%d') if b!='2026-07' else '2026-10-31')
  x=pd.get_dummies(q.drop(columns=['id','day','key','pay']))
  tr=q.day<b;ts=q.day>=b
  h=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=10,min_samples_leaf=150,l2_regularization=10,random_state=42).fit(x[tr],q.pay[tr]>0)
  t=q[ts].copy();t['p']=h.predict_proba(x[ts])[:,1]
  hashes={col:digest(t.sort_values(col,ascending=False).drop_duplicates('id')) for col in ['p','market_p']}
  print(b,len(t),hashes,flush=True)
  with open('monte-out/'+b+'.json','w') as out:json.dump(dict(cols=list(x.columns),trees=export(h),hashes=hashes),out,separators=(',',':'))
  del x,q,t
