"""V3: chronological tactical history, separate event labels and conditional podium.
No race-day results or final odds are used as pre-race features."""
import json, re, itertools, collections, zipfile, csv, io, math
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
import train as v1
import similarity as v2
OUT=Path('artifacts/young_conflict_third_line')
OUT.mkdir(parents=True,exist_ok=True)
C=collections.Counter()
def norm(x):return v1.src.norm(x)
def identity(e):
    return (norm(e.get('player_name')).replace(' ',''),norm(e.get('prefecture')),norm(e.get('term')),norm(e.get('class')))
def resultdata():
    records={};conflicts=set(); pays={};bad=set()
    def consume(payload):
        for x in payload['results']:
            if not v1.src.eligible(x):continue
            k=(norm(x.get('race_id')),norm(x.get('car_no')))
            sig=tuple(norm(x.get(f)) for f in ('finish_position','sb','winning_method'))
            comment=norm(x.get('result_comment'))
            if k in records:
                old=records[k]
                if old[0][0]!=sig[0]:conflicts.add(k)
                elif any(a and b and a!=b for a,b in zip(old[0][1:],sig[1:])):conflicts.add(k)
                elif sum(bool(t) for t in sig)+bool(comment)<=sum(bool(t) for t in old[0])+bool(old[1]):continue
            records[k]=(sig,comment)
    def payouts(rows):
        for x in rows:
            rid=norm(x.get('race_id')); typ=norm(x.get('ticket_type')); comb=norm(x.get('combination'))
            if typ not in ('2車単','2車複','ワイド','3連複','3連単') or not re.fullmatch(r'[1-9](?:[-=][1-9])+',comb):continue
            try: val=int(norm(x.get('payout_yen')).replace(',',''))
            except ValueError:continue
            if val<=0 or norm(x.get('status'))!='paid':continue
            ns=tuple(map(int,re.split('[-=]',comb)))
            if len(ns)!=len(set(ns)) or len(ns)!=(3 if typ.startswith('3') else 2):continue
            if typ in ('2車複','ワイド','3連複'):ns=tuple(sorted(ns))
            key=(rid,typ,ns)
            if key in pays and pays[key]!=val:bad.add(key)
            pays[key]=val
    for p in v1.src.folders():
        _,payload=v1.src.csv_set(p);consume(payload)
        f=p/'payouts.csv'
        if f.exists():
            with f.open(encoding='utf-8-sig',newline='') as h:payouts(csv.DictReader(h))
    for p in v1.src.archives():
        for _,payload in v1.src.zipped_sets(p):consume(payload)
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.rsplit('/',1)[-1]=='payouts.csv':
                    with z.open(n) as h,io.TextIOWrapper(h,encoding='utf-8-sig',newline='') as f:payouts(csv.DictReader(f))
    for k in conflicts:records.pop(k,None)
    for k in bad:pays.pop(k,None)
    C['result_keys']=len(records);C['result_conflicts']=len(conflicts);C['payout_keys']=len(pays);C['payout_conflicts']=len(bad)
    return records,pays
def rate(a,b):return a/b if b else np.nan
def valid_id(e):
    k=identity(e)
    return k if all(k) else None
def basic(r,n):return v1.rider(r,n)
def hist_features(r,hist,duohist):
    f={}; heads=[l[0] for l in r['lines']]
    histories=[]
    for n in heads:
        k=valid_id(r['riders'][n]); rows=hist.get(k,()) if k else ()
        histories.append(rows)
    for i,rows in enumerate(histories):
        for win in (10,30,60):
            z=list(rows)[-win:]
            f[f'h{i}_{win}_n']=len(z)
            for j,key in enumerate(('back','start','top3','win','escape','makuri','other_head_back','other_head_top3','third_win','both_heads_out')):
                a=[v[j] for v in z if np.isfinite(v[j])]
                f[f'h{i}_{win}_{key}']=float(np.mean(a)) if a else np.nan
    for i in (0,1):
        rows=list(histories[i])[-60:]
        # Learn response to an aggressive opposing leader using historical pre-race rates.
        for cut in (.35,.55):
            z=[v for v in rows if np.isfinite(v[10]) and v[10]>=cut]
            tag=f'h{i}_opp_pressure_{int(cut*100)}'
            f[tag+'_n']=len(z)
            for j,key in ((0,'back'),(2,'top3'),(3,'win'),(6,'other_back'),(8,'third_win'),(9,'both_out')):
                vals=[v[j] for v in z if np.isfinite(v[j])]
                f[tag+'_'+key]=float(np.mean(vals)) if vals else np.nan
    a,b=[valid_id(r['riders'][n]) for n in heads[:2]]
    key=tuple(sorted((a,b))) if a and b and a!=b else None
    z=list(duohist.get(key,()))[-30:] if key else []
    f['pair_prior_n']=len(z)
    for i,k in enumerate(('third_win','both_out','explicit_duel')):
        vals=[x[i] for x in z if np.isfinite(x[i])]
        f['pair_prior_'+k]=float(np.mean(vals)) if vals else np.nan
    return f
def update_history(r,rec,hist,duohist):
    heads=[l[0] for l in r['lines']];actual=r['order'];both=int(not any(n in actual for n in heads[:2]))
    if r['accident']:return
    for i,n in enumerate(heads):
        k=valid_id(r['riders'][n]); d=rec.get((r['id'],str(n)))
        if not k or d is None:continue
        (_,sb,wm),comment=d
        # S/B absence is treated as unknown unless at least one race result has B/S.
        valid_sb=any('B' in (rec.get((r['id'],str(m)),(('','',''),''))[0][1].upper()) for m in r['riders'])
        valid_s=any('S' in (rec.get((r['id'],str(m)),(('','',''),''))[0][1].upper()) for m in r['riders'])
        other=heads[1-i] if i<2 else None
        o=rec.get((r['id'],str(other))) if other else None
        hist[k].append((int('B' in sb.upper()) if valid_sb else np.nan,int('S' in sb.upper()) if valid_s else np.nan,int(n in actual),int(n==actual[0]),int(wm=='逃'),int(wm=='捲'),int('B' in o[0][1].upper()) if o and valid_sb else np.nan,int(other in actual) if other else np.nan,r['win'],both,basic(r,other)['b_count_per_start'] if other is not None else np.nan))
    a,b=[valid_id(r['riders'][n]) for n in heads[:2]]
    if a and b and a!=b:duohist[tuple(sorted((a,b)))].append((r['win'],both,float(r['evidence']) if r['evidence'] is not None else np.nan))
def collision(r):
    a,b,c=[basic(r,l[0]) for l in r['lines']]
    d={}
    ks=['b_count_per_start','s_count_per_start','nige_count_per_start','makuri_count_per_start','sashi_count_per_start','mark_count_per_start']
    for k in ks:
        x,y,z=a[k],b[k],c[k]
        d['both_min_'+k]=np.minimum(x,y);d['both_max_'+k]=np.maximum(x,y);d['product_'+k]=x*y;d['c_minus_max_'+k]=z-np.maximum(x,y)
    am,bm,cm=map(v2.method,(a,b,c))
    for i,k in enumerate(v2.METHODS):
        d['both_share_'+k]=am[i]*bm[i]
        d['c_share_'+k]=cm[i]
        for j,l in enumerate(v2.METHODS):
            if j>=i:d['cross_'+k+'_'+l]=am[i]*bm[j]+(am[j]*bm[i] if j!=i else 0)
    for k in v2.STRENGTH:
        gap=abs(a[k]-b[k]);d['gap_'+k]=gap
        for t in ('b_count_per_start','nige_count_per_start','makuri_count_per_start'):
            d['interaction_'+k+'_'+t]=np.minimum(a[t],b[t])/(1+gap)
    return d
def model(X,y):
    if len(set(y))<2:return None
    return HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,min_samples_leaf=35,learning_rate=.06,l2_regularization=4,random_state=42).fit(X,y)
def metrics(y,p):
    return v2.metric(y,p) if len(y) else {}
def main():
    races=v1.load();rec,pays=resultdata()
    hist=collections.defaultdict(lambda:collections.deque(maxlen=60));duohist=collections.defaultdict(lambda:collections.deque(maxlen=30))
    # Same date is blocked, same class identity is required, all history rows precede target date.
    rs=[]; base=[]; coll=[]; history=[]; labels=[]
    for date,rr in itertools.groupby(races,key=lambda r:r['date']):
        rr=list(rr)
        for r in rr:
            x,_,_=v2.vec(r);rs.append(r);base.append(x);coll.append(collision(r));history.append(hist_features(r,hist,duohist))
            heads=[l[0] for l in r['lines'][:2]]
            out=sum(n in r['order'] for n in heads)
            labels.append({'third_win':r['win'],'third_win_both_out':int(r['win'] and out==0),'third_win_one_left':int(r['win'] and out==1),'third_win_both_left':int(r['win'] and out==2),'both_out':int(out==0),'explicit_duel':r['evidence'] if r['evidence'] is not None else np.nan})
        for r in rr:update_history(r,rec,hist,duohist)
    B=pd.DataFrame(base);D=pd.DataFrame(coll);H=pd.DataFrame(history);Y=pd.DataFrame(labels)
    A=pd.concat([B,D],axis=1); F=pd.concat([B,D,H],axis=1); assert F.columns.is_unique
    # Burn-in Jan-Mar; all later data is time-split; no same day/future outcomes used.
    dates=np.array([r['date'] for r in rs]); age=B['pair_age_max'].to_numpy()
    tr=(dates>='2025-04-01')&(dates<'2026-01-01');va=(dates>='2026-01-01')&(dates<'2026-07-01');te=dates>='2026-07-01'
    report={'audit':dict(C),'source_races':len(rs),'periods':{'warmup':'2025 Jan-Mar','train':'2025 Apr-Dec','validation':'2026 Jan-Jun','test':'2026 Jul-Oct (previously seen, exploratory)'},'metrics':{},'selection':{},'conditional':{},'settlement':{},'limitations':['Actual duel not directly observed; comment keyword positives incomplete and lack of keyword is not proof of no duel.','Both young heads missing podium is outcome proxy not actual duel.','Card snapshot provenance unverified; all history features same-class and strictly earlier date.','No novel November holdout found. This test was previously consulted.','Historical flat-stake payout checks only; no pre-race odds model or guaranteed profit.']}
    # Separate direct outcomes; only validation chooses feature set, test is reporting.
    models={};preds={}; selected={}
    for target in Y.columns:
        y=Y[target].to_numpy(); known=np.isfinite(y); report['metrics'][target]={};preds[target]={};models[target]={}
        if (tr&known&(y==1)).sum()<30:
            report['metrics'][target]['skipped']='insufficient positives';continue
        for k,X in [('base',B),('collision',A),('history',F)]:
            m=model(X.loc[tr&known],y[tr&known].astype(int))
            if m is None:continue
            p=m.predict_proba(X)[:,1];models[target][k]=m;preds[target][k]=p
            report['metrics'][target][k]={}
            for s,mask in [('validation',va),('test',te)]:
                for lim in (25,28,30,100):
                    ix=mask&known&(age<=lim);report['metrics'][target][k][f'{s}_age{lim}']=metrics(y[ix].astype(int),p[ix])
        if preds[target]:
            best=min(preds[target],key=lambda k:report['metrics'][target][k]['validation_age28'].get('logloss',99))
            selected[target]=best;report['metrics'][target]['validation_selected']=best
    # Conditional ordered podium distribution: train on C wins, evaluate all candidate orders without actual order at inference.
    fs=F.to_dict('records'); cols=[]; stages=[]
    for j in range(3):
        xx=[]; yy=[]
        for i,r in enumerate(rs):
            if not tr[i] or not r['win']:continue
            prev=r['order'][:j]
            for n in v1.options(r,prev):
                xx.append(v1.candidate(r,n,prev,fs[i])); yy.append(int(n==r['order'][j]))
        X=v1.frame(xx);cols.append(list(X.columns));stages.append(model(X,np.array(yy)))
    def expand(r,i,paths,j):
        rows=[]; groups=[]
        for prev,p in paths:
            ns=v1.options(r,prev);start=len(rows)
            rows.extend(v1.candidate(r,n,prev,fs[i]) for n in ns);groups.append((prev,p,ns,start))
        p=stages[j].predict_proba(v1.frame(rows,cols[j]))[:,1];p=np.clip(p,1e-9,1-1e-9);p=p/(1-p)
        out=[]
        for prev,w,ns,start in groups:
            z=p[start:start+len(ns)];z=z/z.sum()
            out.extend((prev+(n,),float(w*q)) for n,q in zip(ns,z))
        return out
    winp=preds['third_win'][selected['third_win']]
    jointp=preds['third_win_both_out'][selected['third_win_both_out']]
    # selection cutoffs are fixed validation quantiles (not optimized on return).
    valid_youth=va&(age<=28); rules={}
    for key,p in [('third_win',winp),('third_win_both_out',jointp)]:
        for fraction in (.1,.2,.3):
            rules[f'{key}_top{int(fraction*100)}']=(key,float(np.quantile(p[valid_youth],1-fraction)))
    for s,mask in [('validation',va),('test',te)]:
        baseix=mask&(age<=28)
        report['selection'][s]={}
        for rule,(key,threshold) in rules.items():
            p=winp if key=='third_win' else jointp;ix=baseix&(p>=threshold)
            report['selection'][s][rule]={'threshold':threshold,'n':int(ix.sum()),'eligible':int(baseix.sum()),'third_wins':int(Y.loc[ix,'third_win'].sum()),'third_win_rate':float(Y.loc[ix,'third_win'].mean()) if ix.any() else None,'both_out_and_third_win_rate':float(Y.loc[ix,'third_win_both_out'].mean()) if ix.any() else None}
    # Audit payout consistency and completeness independently of selected combinations.
    byrace=collections.defaultdict(dict)
    for (rid,typ,t),val in pays.items():byrace[(rid,typ)][t]=val
    counts={'2車単':4,'2車複':3,'ワイド':3,'3連複':5,'3連単':5}
    def ticketdist(paths,typ):
        d=collections.defaultdict(float)
        for t,p in paths:
            if typ=='3連単':keys=[t]
            elif typ=='3連複':keys=[tuple(sorted(t))]
            elif typ=='2車単':keys=[t[:2]]
            elif typ=='2車複':keys=[tuple(sorted(t[:2]))]
            else:keys=[tuple(sorted(x)) for x in itertools.combinations(t,2)]
            for k in keys:d[k]+=p
        return d
    def winning(r,typ):
        t=tuple(r['order'])
        if typ=='3連単':return {t}
        if typ=='3連複':return {tuple(sorted(t))}
        if typ=='2車単':return {t[:2]}
        if typ=='2車複':return {tuple(sorted(t[:2]))}
        return {tuple(sorted(x)) for x in itertools.combinations(t,2)}
    allout=[];settle=collections.defaultdict(collections.Counter);cond=collections.defaultdict(collections.Counter)
    for i,r in enumerate(rs):
        if not (va[i] or te[i]) or age[i]>28:continue
        s='validation' if va[i] else 'test'
        paths=[((),1.)]
        for j in range(3):paths=expand(r,i,paths,j)
        paths.sort(key=lambda z:-z[1]);actual=tuple(r['order'])
        if r['win']:
            cond[s]['n']+=1
            cond[s]['logloss_sum']+=-math.log(max(dict(paths).get(actual,0),1e-12))
            for k in (1,3,5,10):cond[s][f'top{k}']+=int(actual in [t for t,p in paths[:k]])
        row={'race_id':r['id'],'date':r['date'],'split':s,'age_max':float(age[i]),'p_third_win':float(winp[i]),'p_third_win_both_out':float(jointp[i]),'actual_third_win':r['win'],'actual_shape':v1.shape(r,actual),'conditional_top_order':'-'.join(map(str,paths[0][0]))}
        for typ,n in counts.items():
            d=ticketdist(paths,typ);tickets=sorted(d,key=lambda t:(-d[t],t))[:n]
            row[typ]=' '.join('-'.join(map(str,t)) for t in tickets)
            pay=byrace[(r['id'],typ)];complete=set(pay)==winning(r,typ)
            for rule,(key,threshold) in rules.items():
                p=winp[i] if key=='third_win' else jointp[i]
                if p<threshold:continue
                a=settle[(s,rule,typ)];a['selected']+=1
                if not complete:a['missing_or_ambiguous_payout']+=1;continue
                a['settled']+=1;a['stake']+=100*len(tickets);ret=sum(pay.get(t,0) for t in tickets)
                a['return']+=ret;a['hit']+=int(ret>0)
        allout.append(row)
    for s,d in cond.items():
        n=d['n'];report['conditional'][s]={'n':n,'logloss':d['logloss_sum']/n,**{f'top{k}_accuracy':d[f'top{k}']/n for k in (1,3,5,10)}}
    for (s,rule,typ),d in settle.items():
        report['settlement'].setdefault(s,{}).setdefault(rule,{})[typ]={**dict(d),'coverage':d['settled']/d['selected'],'roi':d['return']/d['stake'] if d['stake'] else None,'hit_rate':d['hit']/d['settled'] if d['settled'] else None}
    pd.DataFrame(allout).to_csv(OUT/'predictions.csv',index=False)
    joblib.dump({'models':models,'selected':selected,'columns':{'base':list(B.columns),'collision':list(A.columns),'history':list(F.columns)},'conditional':stages,'conditional_columns':cols,'rules':rules},OUT/'models.joblib')
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,allow_nan=False),flush=True)
if __name__=='__main__':main()
