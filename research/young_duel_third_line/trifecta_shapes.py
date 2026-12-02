
"""V4: learn ordered line formations, then riders within each formation.
All payout data is evaluation-only. Historical date splits are not virgin holdout.
"""
import itertools, collections, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
import train as v1
import similarity as v2
import conflict as v3

OUT=Path('artifacts/third_line_trifecta_shapes')
OUT.mkdir(parents=True,exist_ok=True)
GROUPS=['CCC_F','CCC_R','CCX_F','CCX_R','CXC_F','CXC_R','CXX_F','CXX_R','CXY']
FAMILIES=['CCC','CCX','CXC','CXX','CXY']
KEYS=['position','line','size','age','term','score','win_rate','top2_rate','top3_rate','b_count_per_start','s_count_per_start','nige_count_per_start','makuri_count_per_start','sashi_count_per_start','mark_count_per_start','style_escape','style_both']
def shape_group(r,t):
    (a,i),(b,j),(c,k)=[r['map'][n] for n in t]
    assert a==2
    if b==2:
        return ('CCC' if c==2 else 'CCX')+('_F' if i<j else '_R')
    if c==2:return 'CXC'+('_F' if i<k else '_R')
    if b==c:return 'CXX'+('_F' if j<k else '_R')
    return 'CXY'
def family(g):return g.split('_')[0]
def make_candidates(r):
    cars=list(r['riders']); ix={n:i for i,n in enumerate(cars)}
    ts=[(a,b,c) for a in r['lines'][2] for b in cars if b!=a for c in cars if c!=a and c!=b]
    ns=np.asarray([[ix[n] for n in t] for t in ts])
    g=np.asarray([GROUPS.index(shape_group(r,t)) for t in ts])
    exact=[v1.shape(r,t) for t in ts]
    rr=np.asarray([[v1.rider(r,n).get(k,np.nan) for k in KEYS] for n in cars],dtype=np.float32)
    aa,bb,cc=[rr[ns[:,i]] for i in range(3)]
    sc=KEYS.index('score')
    line=KEYS.index('line')
    pos=KEYS.index('position')
    head=np.asarray([[v1.rider(r,l[0]).get(k,np.nan) for k in KEYS] for l in r['lines']],dtype=np.float32)
    ctx=np.concatenate([head.flatten(),np.asarray([len(cars),int(r['id'][-2:])],dtype=np.float32)])
    xx=np.column_stack([aa,bb,cc,g,aa[:,sc]-bb[:,sc],aa[:,sc]-cc[:,sc],bb[:,sc]-cc[:,sc],
                       aa[:,line]==bb[:,line],aa[:,line]==cc[:,line],bb[:,line]==cc[:,line],
                       aa[:,pos]-bb[:,pos],aa[:,pos]-cc[:,pos],bb[:,pos]-cc[:,pos],
                       np.broadcast_to(ctx,(len(ts),len(ctx)))])
    return ts,g,exact,xx.astype(np.float32)
def normalize(x):
    x=np.asarray(x,dtype=float); s=x.sum()
    return x/s if s>0 else np.ones(len(x))/len(x)
def rank(p,ts,k,mask=None):
    valid=np.arange(len(ts)) if mask is None else np.flatnonzero(mask)
    return sorted(valid,key=lambda i:(-p[i],ts[i]))[:k]
def accum(z,ix,actual,win,payout,ts):
    z['races']+=1; z['points']+=len(ix)
    hit=actual in [ts[j] for j in ix]
    z['hits']+=int(hit);z['c_wins']+=int(win);z['conditional_hits']+=int(win and hit)
    if payout is not None:
        z['settled']+=1;z['stake']+=100*len(ix);z['return']+=payout*int(hit)
def finish(z):
    d=dict(z); d['hit_rate']=z['hits']/z['races'] if z['races'] else None
    d['conditional_hit_rate']=z['conditional_hits']/z['c_wins'] if z['c_wins'] else None
    d['roi']=z['return']/z['stake'] if z['stake'] else None
    d['coverage']=z['settled']/z['races'] if z['races'] else None
    return d
def main():
    races=v1.load(); rec,pays=v3.resultdata()
    hist=collections.defaultdict(lambda:collections.deque(maxlen=60)); duo=collections.defaultdict(lambda:collections.deque(maxlen=30))
    rs=[]; fs=[]; bases=[]; ages=[]
    for date,rr in itertools.groupby(races,key=lambda r:r['date']):
        rr=list(rr)
        for r in rr:
            base,_,_=v2.vec(r)
            rs.append(r);bases.append(base)
            fs.append({**base,**v1.features(r),**v3.collision(r),**v3.hist_features(r,hist,duo)})
            ages.append(max(v1.rider(r,l[0])['age'] for l in r['lines'][:2]))
        for r in rr:v3.update_history(r,rec,hist,duo)
    F=v1.frame(fs); B=v1.frame(bases)
    dates=np.asarray([r['date'] for r in rs]);age=np.asarray(ages)
    wins=np.asarray([r['win'] for r in rs],dtype=bool)
    tr=(dates>='2025-04-01')&(dates<'2026-01-01')
    va=(dates>='2026-01-01')&(dates<'2026-07-01')&(age<=28)
    te=(dates>='2026-07-01')&(age<=28)
    ix=np.flatnonzero(tr&wins)
    print('Races',len(rs),'training C wins',len(ix),'validation',va.sum(),'test',te.sum(),flush=True)
    labels=np.asarray([GROUPS.index(shape_group(rs[i],rs[i]['order'])) for i in ix])
    sm=HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=12,min_samples_leaf=35,learning_rate=.06,l2_regularization=5,random_state=42).fit(F.iloc[ix],labels)
    prior=collections.Counter(); xx=[]; yy=[]
    for i in ix:
        r=rs[i]; ts,g,exact,x=make_candidates(r); actual=tuple(r['order'])
        prior[v1.shape(r,actual)]+=1
        xx.append(x); yy.append(np.asarray([int(t==actual) for t in ts],dtype=np.int8))
    X=np.concatenate(xx);y=np.concatenate(yy);del xx,yy
    direct=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=23,min_samples_leaf=45,learning_rate=.07,l2_regularization=4,random_state=42).fit(X,y)
    del X,y
    wm=v3.model(B.loc[tr],wins[tr].astype(int)); wp=wm.predict_proba(B)[:,1]
    thresholds={str(q):float(np.quantile(wp[va],1-q/100)) for q in (10,20,30)}
    report={'scope':'7/9 riders, exactly three lines, A/B two youngest heads, C remaining line; C win primary. Both young heads <=28 in evaluation only.',
      'periods':{'warmup':'2025 Jan-Mar','train':'2025 Apr-Dec','validation':'2026 Jan-Jun','test':'2026 Jul-Oct (reused exploratory)'},
      'train_c_wins':len(ix),'train_group_counts':dict(collections.Counter(GROUPS[j] for j in labels)),
      'thresholds':thresholds,'splits':{},'limitations':['Actual tactical duel not directly observed.','No current odds used; payout is evaluation only.','Historical card snapshot provenance not independently verified.','Evaluation dates previously examined; no untouched holdout.','Third line only second/third is descriptive only, not the main C-win prediction.']}
    group_probs=sm.predict_proba(F); rows=[]; validation_losses={}
    for split,mask in [('validation',va),('test',te)]:
        stats=collections.defaultdict(collections.Counter); group_stats=collections.defaultdict(collections.Counter)
        actual_groups=collections.Counter();exact_counts=collections.Counter();only_one_positions=collections.Counter()
        losses=collections.defaultdict(list); hit_groups=collections.Counter()
        for i in np.flatnonzero(mask):
            r=rs[i]; actual=tuple(r['order']); ts,g,exact,x=make_candidates(r)
            z=np.clip(direct.predict_proba(x)[:,1],1e-8,1-1e-8); pdirect=normalize(z/(1-z))
            pg=np.full(len(GROUPS),1e-8);pg[sm.classes_.astype(int)]=group_probs[i]
            feasible=np.unique(g); pg[[j for j in range(len(pg)) if j not in feasible]]=0
            pg=normalize(pg); ph=np.zeros(len(ts))
            for j in feasible:
                ixg=np.flatnonzero(g==j); ph[ixg]=pg[j]*normalize(pdirect[ixg])
            priorp=normalize([prior[e]+.5 for e in exact])
            pp={'direct':pdirect,'hierarchy':ph,'blend':(ph+pdirect)/2,'empirical':priorp}
            if wins[i]:
                true=shape_group(r,actual); actual_groups[true]+=1
                exact_counts[v1.shape(r,actual)]+=1
                hit_groups['n']+=1;hit_groups['top1']+=int(GROUPS[np.argmax(pg)]==true)
                hit_groups['top2']+=int(GROUPS.index(true) in np.argsort(-pg)[:2])
                for k,p in pp.items():losses[k].append(-math.log(max(p[ts.index(actual)],1e-12)))
            loc=[j+1 for j,n in enumerate(actual) if r['map'][n][0]==2]
            if len(loc)==1:only_one_positions[str(loc[0])]+=1
            masses={f:float(sum(pg[j] for j in feasible if family(GROUPS[j])==f)) for f in FAMILIES}
            fams=sorted(FAMILIES,key=lambda f:(-masses[f],f))
            group_fams=np.asarray([family(GROUPS[j]) for j in g])
            # Family-restricted portfolios preserve possible forward/reverse and cross orders.
            policies={k:(p,None) for k,p in pp.items()}
            policies['family1']=(ph,group_fams==fams[0])
            policies['family2']=(ph,np.isin(group_fams,fams[:2]))
            for f in FAMILIES:policies['only_'+f]=(ph,group_fams==f)
            payout=pays.get((r['id'],'3連単',actual))
            chosen=['all']+[q for q,t in thresholds.items() if wp[i]>=t]
            row={'race_id':r['id'],'split':split,'p_C_win':float(wp[i]),'actual_shape':v1.shape(r,actual),
                 'actual_C_win':bool(wins[i]),'payout':payout,'predicted_family':fams[0]}
            row.update({'p_'+f:masses[f] for f in FAMILIES})
            for name,(p,m) in policies.items():
                for k in (5,8,10):
                    ids=rank(p,ts,k,m)
                    if k==8:row[name+'_8']=' '.join('-'.join(map(str,ts[j])) for j in ids)
                    if not ids:continue
                    for sel in chosen:
                        accum(stats[(name,k,sel)],ids,actual,wins[i],payout,ts)
                    if wins[i]:
                        true=shape_group(r,actual)
                        gs=group_stats[(name,k,true)]
                        gs['n']+=1;gs['hits']+=int(actual in [ts[j] for j in ids])
            rows.append(row)
        avg={k:float(np.mean(v)) for k,v in losses.items()}
        if split=='validation':validation_losses=avg
        report['splits'][split]={'n':int(mask.sum()),'C_wins':int((mask&wins).sum()),'actual_groups':dict(actual_groups),
         'exact_role_counts':dict(exact_counts),'one_C_rider_position_counts':dict(only_one_positions),
         'shape_top1':hit_groups['top1']/hit_groups['n'],'shape_top2':hit_groups['top2']/hit_groups['n'],
         'conditional_logloss':avg,'portfolios':{'|'.join(map(str,k)):finish(v) for k,v in stats.items()},
         'conditional_by_actual_group':{'|'.join(map(str,k)):dict(v) for k,v in group_stats.items()}}
    report['validation_selected_probability_model']=min(validation_losses,key=validation_losses.get)
    pd.DataFrame(rows).to_csv(OUT/'predictions.csv',index=False)
    joblib.dump({'shape_model':sm,'shape_columns':list(F.columns),'direct_model':direct,'candidate_keys':KEYS,
       'groups':GROUPS,'empirical_prior':dict(prior),'win_model':wm,'win_columns':list(B.columns),'thresholds':thresholds,
       'selected':report['validation_selected_probability_model']},OUT/'models.joblib')
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    summary={'selected':report['validation_selected_probability_model'],'train_c_wins':len(ix),'splits':{}}
    for s,z in report['splits'].items():
        summary['splits'][s]={k:z[k] for k in ['n','C_wins','actual_groups','one_C_rider_position_counts','shape_top1','shape_top2','conditional_logloss']}
        summary['splits'][s]['portfolios']={k:v for k,v in z['portfolios'].items() if k.split('|')[1] in ['5','8','10'] and k.split('|')[2] in ['all','20']}
    print(json.dumps(summary,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
