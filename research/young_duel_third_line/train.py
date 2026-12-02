"""Independent research. Outcome proxy is NOT proof of an actual duel."""
import sys, json, re, itertools, collections
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import joblib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/rider_condition_2026_backfill'))
import build_union as src
OUT=Path('artifacts/young_duel_third_line')
OUT.mkdir(parents=True,exist_ok=True)
audit=collections.Counter()
fields=['age','term','score','s_count','b_count','nige_count','makuri_count','sashi_count','mark_count','first_count','second_count','third_count','outside_count','win_rate','top2_rate','top3_rate']
duel_rx=re.compile(r'踏み合|踏合|先行争|主導権争|叩き合|叩合|もがき合|モガキ合|突っ張り合|突張り合|先行競争')
def num(v):
    try:return float(src.norm(v))
    except (ValueError,TypeError):return np.nan
def car(x):return int(src.norm(x['car_no']))
def clean(payload):
    entries=collections.defaultdict(list); results=collections.defaultdict(list)
    for row in payload['entries']:
        if src.eligible(row):entries[src.norm(row['race_id'])].append(row)
    for row in payload['results']:
        if src.eligible(row):results[src.norm(row['race_id'])].append(row)
    for rid,es in entries.items():
        audit['source_race_rows']+=1
        try:
            riders={car(e):e for e in es}
            rs={car(e):e for e in results[rid]}
            if len(riders)!=len(es) or len(rs)!=len(results[rid]) or len(riders) not in (7,9) or set(riders)!=set(rs):raise ValueError('incomplete')
            forms={src.norm(e.get('predicted_line_formation')) for e in es if src.norm(e.get('predicted_line_formation'))}
            if len(forms)!=1:raise ValueError('no_consistent_formation')
            form=forms.pop()
            if not re.fullmatch(r'[1-9](?:[-/][1-9])*',form):raise ValueError('unparsed_formation')
            lines=[list(map(int,x.split('-'))) for x in form.split('/')]
            flat=sum(lines,[])
            if len(flat)!=len(set(flat)) or set(flat)!=set(riders):raise ValueError('invalid_line')
            if len(lines)!=3:raise ValueError('not_three_lines')
            ranks=[(num(x.get('finish_position')),n) for n,x in rs.items()]
            podium=[n for p,n in sorted(ranks,key=lambda z:z[0] if np.isfinite(z[0]) else 99) if p in (1,2,3)]
            if len(podium)!=3 or sorted(p for p,n in ranks if p in (1,2,3))!=[1,2,3]:raise ValueError('invalid_podium')
            if any(not np.isfinite(num(riders[l[0]].get('age'))) or not np.isfinite(num(riders[l[0]].get('term'))) for l in lines):raise ValueError('missing_front_age_term')
            lines.sort(key=lambda l:(num(riders[l[0]].get('age')),-num(riders[l[0]].get('term'))))
            if (num(riders[lines[1][0]].get('age')),num(riders[lines[1][0]].get('term')))==(num(riders[lines[2][0]].get('age')),num(riders[lines[2][0]].get('term'))):raise ValueError('ambiguous_pair')
            e=es[0]; date=src.actual_date(rid)
            if not date:raise ValueError('date')
            if any(src.norm(x.get('class')).startswith('L') for x in es):raise ValueError('girls')
            mapping={n:(i,j) for i,l in enumerate(lines) for j,n in enumerate(l)}
            comments=[src.norm(rs[l[0]].get('result_comment')) for l in lines[:2]]
            accident=any(re.search('落|失|棄|欠',src.norm(x.get('finish_text'))) for x in rs.values())
            rec={'id':rid,'date':date,'type':src.norm(e.get('race_type')),'class':src.norm(e.get('class_scope')) or src.norm(e.get('class')),'track':src.norm(e.get('track')),'lines':lines,'riders':riders,'order':podium,'map':mapping,'comments':comments,'accident':bool(accident),'win':int(podium[0] in lines[2]),'evidence':int(any(duel_rx.search(c) for c in comments)) if all(comments) else None}
            yield rec
        except (ValueError,KeyError,TypeError) as exc:audit[str(exc)]+=1
def load():
    found={}; conflicts=set()
    batches=itertools.chain((src.csv_set(p) for p in src.folders()),(x for p in src.archives() for x in src.zipped_sets(p)))
    for source,payload in batches:
        print('source',source,flush=True)
        for rec in clean(payload):
            rid=rec['id']
            if rid in conflicts:continue
            if rid in found:
                old=found[rid]
                if old['order']!=rec['order'] or old['lines']!=rec['lines']:
                    conflicts.add(rid);found.pop(rid);continue
                audit['duplicates']+=1
                if sum(bool(c) for c in old['comments'])>=sum(bool(c) for c in rec['comments']):continue
            found[rid]=rec
    audit['conflicts']=len(conflicts)
    audit['unique_three_line_races']=len(found)
    return sorted(found.values(),key=lambda x:(x['date'],x['id']))
def rider(r,n):
    e=r['riders'][n]; i,j=r['map'][n]
    x={k:num(e.get(k)) for k in fields}
    starts=sum(x[k] for k in ['first_count','second_count','third_count','outside_count'])
    x['start_count']=starts
    for k in ['b_count','s_count','nige_count','makuri_count','sashi_count','mark_count']:
        x[k+'_per_start']=x[k]/starts if starts>0 else np.nan
    x.update({'line':i,'position':j+1,'size':len(r['lines'][i]),'style_escape':int(src.norm(e.get('style'))=='逃'),'style_both':int(src.norm(e.get('style'))=='両')})
    return x
def features(r):
    x={'cars':len(r['riders']),'race_no':int(r['id'][-2:]),'meeting_day':int(r['id'][10:12])}
    for k,pat in [('challenge','チャレンジ'),('final','決勝'),('semi','準決'),('qual','予選'),('sclass','S'),('aclass','A')]:
        x[k]=int(pat in (r['class'] if k.endswith('class') else r['type']))
    for i,l in enumerate(r['lines']):
        for j,n in enumerate(l):
            for k,v in rider(r,n).items():x[f'L{i}P{j}_{k}']=v
        x[f'L{i}_size']=len(l)
    for k in fields+['b_count_per_start','nige_count_per_start','makuri_count_per_start']:
        a,b,c=[rider(r,l[0]).get(k,np.nan) for l in r['lines']]
        x['pair_gap_'+k]=abs(a-b);x['pair_mean_'+k]=(a+b)/2;x['third_gap_'+k]=c-(a+b)/2
    return x
def frame(rows,cols=None):
    f=pd.DataFrame(rows)
    return f.reindex(columns=cols) if cols is not None else f.reindex(sorted(f.columns),axis=1)
def fit(x,y):
    if len(set(y))!=2:raise RuntimeError('no two classes')
    return HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=40,learning_rate=.06,l2_regularization=3,random_state=7).fit(x,y)
def split(r):
    return 'train' if r['date']<'2026-01-01' else ('validation' if r['date']<'2026-07-01' else 'test')
def scores(y,p):
    y=np.array(y); p=np.array(p)
    return {'n':len(y),'positives':int(y.sum()),'base_rate':float(y.mean()),'auc':float(roc_auc_score(y,p)) if len(set(y))==2 else None,'average_precision':float(average_precision_score(y,p)) if y.sum() else None,'brier':float(brier_score_loss(y,p))}
def candidate(r,n,prev,base):
    x=dict(base)
    for k,v in rider(r,n).items():x['candidate_'+k]=v
    for j,p in enumerate(prev):
        for k,v in rider(r,p).items():x[f'prior{j}_'+k]=v
        x[f'same{j}']=int(r['map'][n][0]==r['map'][p][0])
    return x
def options(r,prev):
    return [n for n in (r['lines'][2] if not prev else r['riders']) if n not in prev]
def shape(r,order):
    return '-'.join('ABC'[r['map'][n][0]]+str(r['map'][n][1]+1) for n in order)
def main():
    races=load()
    # Continuous age/term in model, no youth cutoff fitted on test.
    groups={s:[r for r in races if split(r)==s] for s in ('train','validation','test')}
    if min(map(len,groups.values()))<100:raise RuntimeError(str(audit))
    fs={r['id']:features(r) for r in races}
    train=groups['train']; X=frame([fs[r['id']] for r in train]); cols=list(X.columns)
    win=fit(X,[r['win'] for r in train])
    report={'audit':dict(audit),'scope':'7/9 riders, exactly three published lines, two youngest line heads by age then term; not a verified duel','periods':{'train':'2025','validation':'2026 Jan-Jun','test':'2026 Jul-Oct'},'splits':{},'finish_shapes':{},'duel_evidence':{},'limitations':['Post-race comments provide weak positive evidence, not exhaustive true duel labels.','Historical card timestamps are later acquisition; original pre-race snapshot authenticity requires independent audit.','No odds or betting return evaluation.']}
    evidence_train=[r for r in train if r['evidence'] is not None]
    evidence_model=None
    if sum(r['evidence'] for r in evidence_train)>=30 and len(set(r['evidence'] for r in evidence_train))==2:
        evidence_model=fit(frame([fs[r['id']] for r in evidence_train],cols),[r['evidence'] for r in evidence_train])
    for s,rr in groups.items():
        p=win.predict_proba(frame([fs[r['id']] for r in rr],cols))[:,1]
        out=scores([r['win'] for r in rr],p)
        out['constant_train_rate_brier']=float(brier_score_loss([r['win'] for r in rr],np.full(len(rr),np.mean([r['win'] for r in train]))))
        out['age_sensitivity']={}
        for limit in (23,25,28,30,35,100):
            sub=[i for i,r in enumerate(rr) if max(num(r['riders'][l[0]].get('age')) for l in r['lines'][:2])<=limit]
            if sub:out['age_sensitivity'][str(limit)]=scores([rr[i]['win'] for i in sub],p[sub])
        report['splits'][s]=out
        er=[r for r in rr if r['evidence'] is not None]
        evidence={'comments_available':len(er),'explicit_word_matches':sum(r['evidence'] for r in er),'examples':[{'race_id':r['id'],'comments':r['comments'],'third_win':r['win']} for r in er if r['evidence']][:50]}
        if evidence_model is not None and er:evidence['metrics']=scores([r['evidence'] for r in er],evidence_model.predict_proba(frame([fs[r['id']] for r in er],cols))[:,1])
        evidence['joint_counts_by_age']={}
        for limit in (23,25,28,30,35,100):
            sub=[r for r in er if max(num(r['riders'][l[0]].get('age')) for l in r['lines'][:2])<=limit]
            evidence['joint_counts_by_age'][str(limit)]={'n':len(sub),'explicit_duel_words':sum(r['evidence'] for r in sub),'explicit_duel_words_and_third_win':sum(r['evidence']*r['win'] for r in sub),'third_win':sum(r['win'] for r in sub)}
        report['duel_evidence'][s]=evidence
        w=[r for r in rr if r['win']]
        report['finish_shapes'][s]={'n':len(w),'counts':dict(collections.Counter(shape(r,r['order']) for r in w)),'accident_wins':sum(r['accident'] for r in w),'explicit_duel_word_wins':dict(collections.Counter(shape(r,r['order']) for r in w if r['evidence']==1)),'age_25_or_younger_wins':dict(collections.Counter(shape(r,r['order']) for r in w if max(num(r['riders'][l[0]].get('age')) for l in r['lines'][:2])<=25))}
    models=[]; stagecols=[]
    for stage in range(3):
        xx=[]; yy=[]
        for r in train:
            if not r['win']:continue
            prev=r['order'][:stage]
            for n in options(r,prev):
                xx.append(candidate(r,n,prev,fs[r['id']]));yy.append(int(n==r['order'][stage]))
        f=frame(xx); cc=list(f.columns);models.append(fit(f,yy));stagecols.append(cc)
    def extend(r,paths,stage):
        rows=[]; groups=[]
        for prev,weight in paths:
            ns=options(r,prev)
            start=len(rows)
            rows.extend(candidate(r,n,prev,fs[r['id']]) for n in ns)
            groups.append((prev,weight,ns,start))
        v=models[stage].predict_proba(frame(rows,stagecols[stage]))[:,1]
        v=np.clip(v,1e-8,1-1e-8); v=v/(1-v)
        out=[]
        for prev,weight,ns,start in groups:
            w=v[start:start+len(ns)]; w=w/w.sum()
            out.extend((prev+(n,),weight*float(p)) for n,p in zip(ns,w))
        return out
    # Stage probability conditioned on third-line victory; enumerate without replacement.
    for s in ('validation','test'):
        rr=[r for r in groups[s] if r['win']]
        counters=collections.Counter(); logloss=[]; predictions=[]
        for r in rr:
            a=extend(r,[((),1.)],0)
            ab=extend(r,a,1)
            abc=extend(r,ab,2)
            abc.sort(key=lambda z:-z[1]); actual=tuple(r['order'])
            d=dict(abc);logloss.append(-np.log(max(d[actual],1e-12)))
            for k in (1,3,5,10):counters[k]+=int(actual in [t for t,p in abc[:k]])
            predictions.append({'race_id':r['id'],'date':r['date'],'actual':shape(r,actual),'predicted':shape(r,abc[0][0]),'p_actual':d[actual]})
        report['finish_shapes'][s]['conditional_order_topk_accuracy']={str(k):counters[k]/len(rr) for k in (1,3,5,10)} if rr else {}
        report['finish_shapes'][s]['conditional_logloss']=float(np.mean(logloss)) if rr else None
        pd.DataFrame(predictions).to_csv(OUT/f'{s}_conditional_predictions.csv',index=False)
    joblib.dump({'win':win,'columns':cols,'conditional':models,'conditional_columns':stagecols,'weak_evidence':evidence_model},OUT/'models.joblib')
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report['splits'],ensure_ascii=False),flush=True)
if __name__=='__main__':main()
