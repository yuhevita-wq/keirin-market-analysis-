"""Reconstruct ONLY published pre-race line forecasts for missing S-grade cards.
Uses the same public source/parser as existing archive collector. No inferred lines.
Task target file contains salted-free 80-bit identity digests, not names or ranks.
"""
import base64,collections,concurrent.futures,datetime as dt,gzip,hashlib,json,os,re,subprocess,threading,time,unicodedata
from pathlib import Path
from urllib.parse import urlsplit
import requests
from bs4 import BeautifulSoup
from source import base
from source.line import read_card_lines
from integrity import same_race
stop=threading.Event()
TARGET=Path('targets.json.gz.b64');OUT=Path('s-line-recovery.json.gz')
def norm(s):return ''.join(unicodedata.normalize('NFKC',str(s)).split())
def h(s):return hashlib.sha256(norm(s).encode()).hexdigest()[:20]
def get(u):
 if stop.is_set():raise RuntimeError('source paused')
 assert urlsplit(u).hostname=='keirin.kdreams.jp'
 r=requests.get(u,timeout=15,allow_redirects=False,headers={'User-Agent':'HaruQ Archive Research/1.0','Accept-Language':'ja'})
 if r.status_code in (403,429):stop.set();raise RuntimeError('provider rate-limit/access refusal')
 r.raise_for_status();time.sleep(.35)
 return r.content.decode('utf8','replace')
def daily(d):
 u=base.KDREAMS_DAILY.format(year=d.year,month=d.month,day=d.day);s=BeautifulSoup(get(u),'lxml');found={}
 for a in s.select('a[href*="/racedetail/"]'):
  p=urlsplit(a['href']).path;m=re.fullmatch(r'/([a-z0-9_-]+)/racedetail/(\d{16})/?',p)
  if m and dt.datetime.strptime(m[2][2:10],'%Y%m%d').date()+dt.timedelta(days=int(m[2][10:12])-1)==d:found[m[2]]='https://keirin.kdreams.jp'+p.rstrip('/')+'/'
 if not found:raise RuntimeError('daily empty')
 return found
def one(d,rid,url,target):
 try:
  html=get(url);s=BeautifulSoup(html,'lxml');title=unicodedata.normalize('NFKC',s.title.get_text(' ',strip=True))
  t=re.search(r'レース詳細\s*\|\s*.+?\s+\d+R\s+(.+?)\s*\|',title)[1]
  meta,rows=base.extract_entries(html,base.RaceRef(str(d),int(rid[-2:]),url),require_target_label=False)
  if meta['race_date']!=str(d) or meta['race_id']!=rid or not same_race(title,meta['track'].replace('競輪',''),int(rid[-2:])):raise ValueError('race identity')
  if any(re.search('欠車|欠場|出走取消',r['player_profile']) for r in rows):raise ValueError('absent')
  if not any(norm(r['class']).startswith('S') for r in rows):return {'status':'not_s'}
  if any(not norm(r['class']).startswith('S') for r in rows):raise ValueError('mixed grade')
  got={}
  for r in rows:
   n=int(r['car_no']);key='|'.join([norm(r['player_name']),norm(r['prefecture']),re.sub(r'\D','',norm(r['term']))])
   got[str(n)]=[h(key),norm(r['class'])]
  if 'by_car' in target:
   if {k:v[0] for k,v in got.items()}!=target['by_car']:raise ValueError('car/rider identity mismatch')
  elif sorted(v[0] for v in got.values())!=target['hashes']:raise ValueError('feed identity mismatch')
  ll=read_card_lines(s,rows)
  if ll.get('line_status')!='published' or sorted(sum(ll['lines'],[]))!=sorted(map(int,got)):raise ValueError('published line not verified')
  return {'status':'ok','type':t,'track':meta['track'],'lines':ll['lines'],'provider':ll.get('line_provider',''),'riders':got,'url':url}
 except Exception as exc:return {'status':'error','reason':type(exc).__name__+':'+str(exc)[:70]}
def publish(out):
 OUT.write_bytes(gzip.compress(json.dumps(out,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode(),mtime=0))
 subprocess.run(['git','add',str(OUT)],check=True)
 if subprocess.run(['git','diff','--cached','--quiet']).returncode==1:
  subprocess.run(['git','commit','-m','Checkpoint verified S-grade line recovery'],check=True)
  subprocess.run(['git','push','origin','HEAD:research/all-race-s-grade-validation-20261222'],check=True)
def main():
 targets=json.loads(gzip.decompress(base64.b64decode(TARGET.read_bytes())));out=json.load(gzip.open(OUT,'rt')) if OUT.exists() else {}
 # Process Sept/Oct before the Nov/Dec independent sample.
 days=sorted(targets);start=time.time()
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for k,day in enumerate(days):
   if stop.is_set():break
   d=dt.date.fromisoformat(day);current=out.setdefault(day,{})
   todo={rid:x for rid,x in targets[day].items() if rid not in current or current[rid]['status']=='error'}
   if not todo:continue
   try:urls=daily(d)
   except Exception as e:print('DAY_FAIL',day,type(e).__name__,str(e)[:50],flush=True);continue
   jobs={pool.submit(one,d,rid,urls[rid],v):rid for rid,v in todo.items() if rid in urls}
   for rid in todo:
    if rid not in urls:current[rid]={'status':'error','reason':'not found in date schedule'}
   for ft in concurrent.futures.as_completed(jobs):current[jobs[ft]]=ft.result()
   if k%7==6 or day in ('2026-10-31','2026-12-21') or stop.is_set():publish(out)
   counts=collections.Counter(v['status'] for v in current.values())
   print('DAY',day,'target',len(targets[day]),dict(counts),'elapsed',round(time.time()-start,1),flush=True)
 publish(out)
 print('SUMMARY',dict(collections.Counter(v['status'] for rr in out.values() for v in rr.values())),flush=True)
 if stop.is_set():print('Source refused connection; no retry/bypass in this run',flush=True)
if __name__=='__main__':main()
