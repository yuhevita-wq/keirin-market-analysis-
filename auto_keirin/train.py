"""Research only. No real transactions. Model inputs are card fields only."""
import json, itertools, os, random
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor

OUT=Path('history')
MARKETS='wide 2shatan 2shafuku 3rentan 3renpuku 2wakutan 2wakufuku'.split()
DATES=['2024-01-01','2025-01-01','2025-07-01','2026-01-01','2026-07-01']
NAMES='ワイド 2車単 2車複 3連単 3連複 2枠単 2枠複'.split()

def card(f):
    es=sorted(f['entries'],key=lambda x:int(x['car_no']))
    assert [int(e['car_no']) for e in es]==list(range(1,len(es)+1))
    a=np.array([[float(e[k]) for k in 'score win_rate top2_rate top3_rate b_count s_count nige_count makuri_count sashi_count mark_count age term line_size line_position'.split()] for e in es])
    l=np.array([int(e['line_id']) for e in es])
    same=l[:,None]==l
    lead=same & (a[:,13]==1)
    assert (lead.sum(1)==1).all()
    r=f['race']
    meta=[len(es),len(set(l)),int(r['race_no']),np.ptp(a[:,0]),np.std(a[:,0]),*[(x in r['race_type']) for x in ['予選','準決','決勝','一般','選抜','特選']],*[r['meeting_grade']==x for x in ['F1','F2','G3','G2','G1']]]
    return np.c_[a,a[:,:5]-a[:,:5].mean(0),lead@a[:,[0,1,4,6,7]],same@a[:,0]/same.sum(1),np.broadcast_to(meta,(len(es),len(meta)))],l

def options(n,m,t):
    p=t[:,:3 if m.startswith('3') or m=='wide' else 2]+1
    if 'waku' in m:p=np.where(p<=3,p,(p-4)//2+4)
    q=[p] if m!='wide' else [p[:,[i,j]] for i,j in [(0,1),(0,2),(1,2)]]
    if not m.endswith('tan'):q=[np.sort(v,axis=1) for v in q]
    keys,idx=np.unique(np.vstack(q),axis=0,return_inverse=True)
    return ['-'.join(map(str,v)) for v in keys],idx.reshape(len(q),-1)

def candidates(pred,lines,meta,n,cfg):
    t=np.array(list(itertools.permutations(range(n),3)))
    i,j,k=t.T
    w=pred[:,i,0]*pred[:,j,1]*pred[:,k,2]
    w*=np.exp(cfg['line']*((lines[:,i]==lines[:,j]).astype(float)+.5*(lines[:,j]==lines[:,k])))
    w/=w.sum(1,keepdims=True)
    for m in MARKETS[:7 if n==9 else 5]:
        keys,idx=options(n,m,t)
        p=np.zeros((len(w),len(keys)))
        for ix in idx:
            for b,z in enumerate(ix):p[:,z]+=w[:,b]
        rank=np.argsort(-p,axis=1,kind='stable')[:,:cfg['width']]
        prob=np.take_along_axis(p,rank,axis=1)
        x=np.stack([prob,np.broadcast_to(np.arange(rank.shape[1]),rank.shape),*[
            np.broadcast_to(z[:,None],rank.shape) for z in [prob[:,0],prob[:,1],(p*p).sum(1),*meta.T]]],axis=2)
        yield m,x,np.array(keys)[rank]

def stats(pay,mask):
    a=np.where(mask,pay,0)
    cost=100*int(mask.sum())
    nr=int(mask.any(1).sum())
    hit=int((a.sum(1)>0).sum())
    ret=int(a.sum())
    return dict(eligible=len(pay),races=nr,tickets=cost//100,hits=hit,hit_rate=round(100*hit/max(nr,1),2),stake=cost,returned=ret,profit=ret-cost,roi=round(100*ret/cost,3) if cost else None,without_best=round(100*(ret-a.sum(1).max(initial=0))/cost,3) if cost else None)

def trial(rows,cfg,test=False):
    fit=[];y=[];groups=defaultdict(list)
    for d,x,l,label in rows:
        if d<DATES[0]:
            fit.append(x)
            order=list(map(int,label['finish_order']))
            y.extend(min(3,order.index(i+1)) for i in range(len(x)))
        elif d<DATES[1] or (d>=DATES[-1])==test:
            groups[len(x)].append((d,x,l,label['payout_yen']))
    model=HistGradientBoostingClassifier(max_iter=cfg['iters'],max_leaf_nodes=cfg['leaves'],l2_regularization=cfg['reg'],early_stopping=False,random_state=42)
    model.fit(np.concatenate(fit),y)
    print('rank model fitted',len(fit),flush=True)
    tables=defaultdict(list)
    for n,g in groups.items():
        for start in range(0,len(g),2048):
            dates,x,l,pays=zip(*g[start:start+2048])
            pred=model.predict_proba(np.vstack(x)).reshape(-1,n,4)
            for m,X,keys in candidates(pred,np.array(l),np.array(x)[:,0,25:],n,cfg):
                pay=np.array([[int(a[m].get(k,0)) for k in ks] for a,ks in zip(pays,keys)])
                tables[m].append((np.array(dates),X,pay))
    result={}
    for m in MARKETS:
        dates,X,pay=[np.concatenate(z) for z in zip(*tables[m])]
        train=dates<DATES[1]
        reg=DecisionTreeRegressor(max_leaf_nodes=cfg['nodes'],min_samples_leaf=max(80,int(train.sum()*cfg['frac'])),random_state=42)
        reg.fit(X[train].reshape(-1,X.shape[-1]),np.minimum(pay[train].ravel(),cfg['cap']))
        est=reg.predict(X.reshape(-1,X.shape[-1])).reshape(pay.shape)
        select=est>=cfg['threshold']
        parts={}
        for a,b in ([(DATES[-1],'9999')] if test else zip(DATES[1:-1],DATES[2:])):
            v=(dates>=a)&(dates<b)
            parts[a]=stats(pay[v],select[v])
        v=~train
        total=stats(pay[v],select[v])
        base=stats(pay[v],np.ones_like(pay[v],bool))
        score=min((z['without_best'] or 0) for z in parts.values()) if min(z['races'] for z in parts.values())>=100 else None
        result[m]=dict(total=total,all_top_k=base,periods=parts,score=score)
        print(m,total,flush=True)
    return result

SPACE=dict(iters=[30,50,75],leaves=[7,15,31],reg=[1,10,50],line=[-.25,0,.25,.5,.8],width=[2,3,5,8,12],nodes=[8,16,32,64],frac=[.02,.06,.12,.25],cap=[5000,20000,1000000],threshold=[65,70,75,80,85,90,100,110])
def choose(history):
    rng=random.Random(1733+len(history))
    best=sorted((z for z in history if z['score'] is not None),key=lambda z:z['score'],reverse=True)
    while True:
        cfg={k:rng.choice(v) for k,v in SPACE.items()}
        if not history:cfg.update(threshold=75,width=5,cap=1000000,line=0)
        elif best and len(history)%3:
            parent=rng.choice(best[:5])['config']
            for k in rng.sample(list(SPACE),6):cfg[k]=parent[k]
        if all(h['config']!=cfg for h in history):return cfg

def load_data(end):
    import keirin_data as kd
    counts=Counter();rows=[]
    for r in kd.iter_races(end=end):
        f=r['features'];d=f['race']['race_date']
        assert d<=end
        counts[d[:7]]+=1
        rows.append((d,*card(f),r['labels']))
        if len(rows)%10000==0:print(len(rows),'verified',flush=True)
    assert counts==Counter({k:v for k,v in kd.manifest()['months'].items() if k<=end[:7]})
    return rows

def save(p,z):
    p.write_text(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    history=[json.loads(p.read_text()) for p in sorted(OUT.glob('trial-*.json'))]
    num=len(history)+1
    lock=OUT/'frozen.json'
    audit=OUT/'audit.json'
    if lock.exists() and not audit.exists():
        frozen=json.loads(lock.read_text())
        result=trial(load_data('2026-10-31'),frozen['config'],True)
        save(audit,dict(frozen=frozen,market_result=result[frozen['market']]))
    cfg=choose(history)
    print('trial',num,cfg,flush=True)
    rows=load_data('2026-06-30')
    results=trial(rows,cfg)
    winner=max(results,key=lambda m:results[m]['score'] if results[m]['score'] is not None else -1)
    record=dict(number=num,config=cfg,score=results[winner]['score'],market=winner,results=results,rows=len(rows),source=os.getenv('GITHUB_SHA'),run=os.getenv('GITHUB_RUN_ID'))
    save(OUT/f'trial-{num:07}.json',record)
    history.append(record)
    valid=[h for h in history if h['score'] is not None]
    if num>=12 and valid and not lock.exists():
        best=max(valid,key=lambda h:h['score'])
        save(lock,{k:best[k] for k in ['number','market','config','score']})
    report=['# 競輪 自動学習｜第%d回'%num,'','探索用の過去検証。各点100円。最大払戻を除く列は、そのレースの投資を残した保守的な数値。','',
    '|券種|今回の購入R|的中R|点数|収支 円|回収率 %|最大払戻を除く %|選別前 %|探索最高の回|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,name in zip(MARKETS,NAMES):
        a=results[m];z=a['total']
        top=max((h for h in history if h['results'][m]['score'] is not None),key=lambda h:h['results'][m]['score'],default=None)
        report.append('|'+ '|'.join(str(t) if t is not None else '—' for t in [name,z['races'],z['hits'],z['tickets'],z['profit'],z['roi'],z['without_best'],a['all_top_k']['roi'],top['number'] if top else None])+'|')
    report+=['','探索は2025年上期・下期・2026年上期。各期100購入R以上の候補を、各期の最大払戻を除いた回収率の最低値で比較。最高の回は採用を意味しません。','']
    if audit.exists():
        z=json.loads(audit.read_text())
        report+=['## 固定候補の初回限定検証（2026年7〜10月）','',str(z['frozen']),'',str(z['market_result']['total'])]
    else:report+=['最終検証は候補固定後の次回に一度だけ実施。']
    (OUT/'README.md').write_text('\n'.join(report)+'\n')
