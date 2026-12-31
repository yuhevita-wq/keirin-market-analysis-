"""Export verified ATLAS runner/result history for the shared CORE v1.1 runtime."""
import csv, gzip, hashlib, json, re, unicodedata, datetime as dt
from collections import defaultdict
from pathlib import Path
ROOT=Path('data/haruq_atlas/readable')
OUT=Path('data/haruq_atlas/core_feed')
START='2026-12-01'
CLASSES=['A3','A2','A1','S2','S1','SS']
LAG='score age gear b_count s_count nige_count makuri_count sashi_count mark_count first_count second_count third_count outside_count win_rate top2_rate top3_rate'.split()
PHASES=[['初日特選','初特選'],['二次予選','二予選','二予'],['準決勝'],['決勝'],['選抜'],['特選','特秀','特別優秀'],['予選','一予選','一次予選'],['一般','敗者']]
def norm(x):return ''.join(unicodedata.normalize('NFKC',str(x or '')).split())
def num(x):
    try:
        a=float(x)
        return a if abs(a)!=float('inf') and a==a else None
    except (ValueError,TypeError):return None
def integer(s):
    try:return int(s)
    except (ValueError,TypeError):return None
def encode(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def read(p,name,summary):
    path=p/(name+'.csv.gz')
    data=path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==summary['sha256'][path.name],path
    return list(csv.DictReader(gzip.decompress(data).decode('utf-8').splitlines()))
def group(rows):
    out=defaultdict(list)
    for r in rows:out[r['race_id']].append(r)
    return out
def extract(p,s):
    races=read(p,'races',s);entries=group(read(p,'entries',s));results=group(read(p,'results',s))
    ids={r['race_id'] for r in races}
    assert len(ids)==len(races)==len(s['saved_ids']) and ids==set(s['saved_ids'])==set(entries)==set(results)
    out=[]
    for r in sorted(races,key=lambda x:(x.get('start_time',''),x['race_id'])):
        rid=r['race_id'];d=s['date'];ee=sorted(entries[rid],key=lambda x:int(x['car_no']));rr={int(x['car_no']):x for x in results[rid]}
        assert r['race_date']==d and re.fullmatch(r'\d{16}',rid)
        first=dt.date(int(rid[2:6]),int(rid[6:8]),int(rid[8:10]))
        assert (first+dt.timedelta(days=int(rid[10:12])-1)).isoformat()==d
        n=len(ee);assert 5<=n<=9 and n==len(rr)==len(results[rid])==int(r['entry_count'])
        assert set(rr)=={int(e['car_no']) for e in ee}
        typ=norm(r['race_type']);phase=next((i for i,a in enumerate(PHASES) if any(t in typ for t in a)),-1)
        lines=defaultdict(list);rows=[]
        for e in ee:
            c=int(e['car_no']);q=rr[c];assert e['race_date']==q['race_date']==d and norm(e['player_name'])==norm(q['player_name'])
            key='|'.join([norm(e['player_name']),norm(e['prefecture']),str(int(re.match(r'\d+',norm(e['term']))[0]))])
            rank=integer(q['finish_position']);rank=rank if rank is not None and 1<=rank<=n else None
            cl=CLASSES.index(norm(e['class']));li=integer(e.get('line_id'));pos=integer(e.get('line_position'))
            if li is not None and pos is not None:lines[li].append((pos,c))
            stamp=e.get('captured_at_utc') or r.get('captured_at_utc')
            capture=dt.datetime.fromisoformat(stamp).astimezone(dt.timezone(dt.timedelta(hours=9))).date().isoformat() if stamp else None
            rows.append([c,key,cl,rank,{'逃':0,'両':1,'追':2}.get(norm(e.get('style'))),[num(e.get(k)) for k in LAG],capture])
        ls=[[c for _,c in sorted(v)] for _,v in sorted(lines.items())]
        if r.get('line_status')!='published' or sorted(c for l in ls for c in l)!=sorted(rr) or any([i for i,c in sorted(v)]!=list(range(1,len(v)+1)) for v in lines.values()):ls=[]
        out.append([rid,phase,rows,ls])
    return out
def main():
    index=json.loads((ROOT/'daily-index.json').read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    days=[];months=defaultdict(list);seen=set()
    for d in index['days']:
        day=d['date']
        if day<START:continue
        p=ROOT/day[:7]/day
        if not (p/'summary.json').exists():continue
        s=json.loads((p/'summary.json').read_text())
        assert s['date']==day
        rows=extract(p,s)
        assert not seen.intersection(x[0] for x in rows)
        seen.update(x[0] for x in rows)
        days.append({'date':day,'races':len(rows),'complete':bool(s['complete']),'missing':len(s['missing_ids'])})
        months[day[:7]].append([day,rows])
    refs={}
    for month,rows in sorted(months.items()):
        data=gzip.compress(encode(rows),mtime=0);sha=hashlib.sha256(data).hexdigest()
        name=f'{month}-{sha[:16]}.json.gz'
        path=OUT/name
        if not path.exists():path.write_bytes(data)
        refs[month]={'file':name,'sha256':sha}
    manifest={'schema':1,'start':START,'target_through':index['target_through'],'days':days,'months':refs,'races':len(seen)}
    (OUT/'index.json').write_bytes(encode(manifest)+b'\n')
    print('CORE_FEED',len(seen),'races',len(days),'days',len(refs),'months')
if __name__=='__main__':main()
