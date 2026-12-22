"""All-race Lab only. Public racecard and official result ranks; no odds or payouts retained."""
import concurrent.futures,collections,datetime as dt,gzip,json,os,re,subprocess,time,unicodedata,threading
from pathlib import Path
from urllib.parse import urlsplit
import requests
from bs4 import BeautifulSoup
from source import base,result
from integrity import same_race
JST=dt.timezone(dt.timedelta(hours=9))
START=dt.date(2026,11,1);FILE=Path('history.json.gz')
stop=threading.Event()
def norm(value):return ''.join(unicodedata.normalize('NFKC',str(value)).split())
def get(url):
 if stop.is_set():raise ValueError('source throttled')
 assert urlsplit(url).hostname=='keirin.kdreams.jp'
 r=requests.get(url,timeout=12,allow_redirects=False,headers={'User-Agent':'HaruQ Archive Research/1.0','Accept-Language':'ja'})
 if r.status_code==429:stop.set();raise ValueError('rate limit')
 r.raise_for_status();time.sleep(.12)
 return r.content.decode('utf-8','replace')
def daily(day):
 u=base.KDREAMS_DAILY.format(year=day.year,month=day.month,day=day.day);s=BeautifulSoup(get(u),'lxml');found={}
 for a in s.select('a[href*="/racedetail/"]'):
  p=urlsplit(a['href']).path;m=re.fullmatch(r'/([a-z0-9_-]+)/racedetail/(\d{16})/?',p)
  if m and dt.datetime.strptime(m[2][2:10],'%Y%m%d').date()+dt.timedelta(days=int(m[2][10:12])-1)==day:
   found[m[2]]='https://keirin.kdreams.jp'+p.rstrip('/')+'/'
 if not found:raise ValueError('schedule empty')
 return found
def one(day,item):
 rid,url=item
 try:
  html=get(url);meta,es=base.extract_entries(html,base.RaceRef(str(day),int(rid[-2:]),url),require_target_label=False)
  if meta['race_date']!=str(day) or meta['race_id']!=rid:raise ValueError('card identity')
  if any(norm(e['class']).startswith('L') for e in es):return rid,'girl',[]
  entries={int(e['car_no']):e for e in es}
  if len(entries)!=len(es):raise ValueError('duplicate car')
  soup=BeautifulSoup(get(result.result_url(url)),'lxml')
  if base.page_race_date(soup)!=str(day) or rid not in str(soup) or not same_race(soup.title.get_text(' ',strip=True),meta['track'].replace('競輪',''),int(rid[-2:])):raise ValueError('result identity')
  finish=result.parse_result_rows(soup)
  if len(set(x['car_no'] for x in finish))!=len(finish):raise ValueError('duplicate result')
  if any(len([row for row in finish if row['finish_position']==pos])!=1 for pos in (1,2,3)):raise ValueError('top ranks not confirmed')
  rows=[]
  for row in finish:
   n=row['car_no'];e=entries[n]
   if norm(row['player_name'])!=norm(e['player_name']):raise ValueError('rider name mismatch')
   rank=row['finish_position']
   if not isinstance(rank,int) or not 1<=rank<=9:continue
   key='|'.join([norm(e['player_name']),unicodedata.normalize('NFKC',str(e['prefecture'])).strip(),re.sub(r'\D','',norm(e['term']))])
   if not key.split('|')[-1] or not key.split('|')[1]:raise ValueError('rider identity missing')
   rows.append([key,rank])
  if len({x[0] for x in rows})!=len(rows) or len(rows)<3:raise ValueError('incomplete identity')
  return rid,'ok',rows
 except Exception as exc:return rid,'error',type(exc).__name__+':'+str(exc)[:50]
def publish(db):
 FILE.write_bytes(gzip.compress(json.dumps(db,ensure_ascii=False,separators=(',',':')).encode(),mtime=0))
 subprocess.run(['git','add',str(FILE)],check=True)
 check=subprocess.run(['git','diff','--cached','--quiet'])
 if check.returncode==1:
  subprocess.run(['git','commit','-m','Update exact finish history for all-race lab'],check=True)
  subprocess.run(['git','push','origin','HEAD:all-race-boost-history-v1'],check=True)
 elif check.returncode:raise RuntimeError('git diff')
def main():
 db=json.loads(gzip.decompress(FILE.read_bytes())) if FILE.exists() else {}
 today=dt.datetime.now(JST).date()
 days=[today-dt.timedelta(days=i) for i in range(1,(today-START).days+1)]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for day in days:
   if stop.is_set():break
   d=str(day);prev=db.get(d,{});old=dict(prev.get('races',{}));skipped=set(prev.get('skipped',[]))
   if prev and prev['total']==len(old) and day<today-dt.timedelta(days=2):continue
   try:urls=daily(day)
   except Exception as e:print('DAY_FAIL',d,str(e)[:80],flush=True);continue
   if not set(old)<=set(urls) or not skipped<=set(urls):print('SOURCE_MISMATCH',d,flush=True);continue
   errs=collections.Counter()
   for rid,status,data in pool.map(lambda x:one(day,x),[(i,u) for i,u in urls.items() if i not in old and i not in skipped]):
    if status=='ok':old[rid]=data
    elif status=='girl':skipped.add(rid)
    else:errs[data]+=1
   x={'total':len(urls)-len(skipped),'races':old,'skipped':sorted(skipped)}
   if len(old) or len(skipped):db[d]=x;publish(db)
   print('DAY',d,'exact',len(old),'total',len(urls)-len(skipped),'errors',errs.most_common(4),flush=True)
 if stop.is_set():print('Stopped on source rate-limit; next scheduled run resumes.',flush=True)
if __name__=='__main__':main()
