#!/usr/bin/env python3
"""Extended historical rider archive. Originals and production code stay untouched."""
import argparse, calendar, csv, gzip, io, json, re, time, zipfile
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin
import requests
from requests.adapters import HTTPAdapter
from bs4 import BeautifulSoup
from keirin_market_analysis import s_yosen_2025 as base
from keirin_market_analysis import line_formation_2025 as lines
from keirin_market_analysis import results_payouts_2025 as result_parser
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/rider_condition_2025_2026h1'))
import collect_2026_gap as old
START, END=date(2021,1,1),date(2026,12,21)
DEST=ROOT/'data/rider_history_extended'
INDEX=DEST/'archive_index.json.gz'
LANE=['predicted_line_formation','line_status','line_provider','line_source']
EF=old.ENTRY_FIELDS+LANE+['line_id','line_position','line_size','line_role','player_id_source','historical_snapshot_status']
RF=old.RACE_FIELDS+LANE+['historical_snapshot_status']
TF=old.RESULT_FIELDS
def txt(x):return old.norm(x)
def rid_day(rid):return old.rid_day(rid)
def valid_date(rid,row):
    d=rid_day(rid)
    return d and START<=d<=END and txt(row.get('race_date'))==d.isoformat()
def is_men(r):
    c=txt(r.get('class')).upper()
    return c.startswith(('A','S')) or c.startswith(('Ａ','Ｓ'))
def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def scan_archive():
    # Only named raw roots, not study predictions, aliases, odds or fabricated fixtures.
    d=ROOT/'data'
    roots=[d/str(y) for y in range(2021,2027)]+[d/x for x in ('2026_h1','2026_future_block1','a_class_12','a3_challenge','grade_races','rider_condition_2026_backfill','rider_condition_gap_2026')]
    known={}; counts=Counter(); errors=[]
    def consume(races,entries,results,source):
        er=defaultdict(dict); rr=defaultdict(dict); race_map={}
        for r in races:
            rid=txt(r.get('race_id'))
            if valid_date(rid,r):race_map[rid]=r
        for r in entries:
            rid=txt(r.get('race_id')); car=txt(r.get('car_no'))
            if rid in race_map and valid_date(rid,r) and re.fullmatch('[1-9]',car):
                if car in er[rid]:er[rid][car]=None
                else:er[rid][car]=r
        for r in results:
            rid=txt(r.get('race_id')); car=txt(r.get('car_no'))
            if rid in race_map and valid_date(rid,r) and re.fullmatch('[1-9]',car):
                if car in rr[rid]:rr[rid][car]=None
                else:rr[rid][car]=r
        for rid,r in race_map.items():
            e,f=er[rid],rr[rid]
            if not (5<=len(e)<=9 and e.keys()==f.keys() and all(e.values()) and all(f.values()) and all(is_men(x) for x in e.values())):continue
            if any(not txt(x.get('player_name')) for x in e.values()):continue
            if txt(r.get('entry_count')).isdigit() and int(r['entry_count'])!=len(e):continue
            if any(txt(f[c].get('player_name')) and txt(f[c].get('player_name')).replace(' ','')!=txt(e[c].get('player_name')).replace(' ','') for c in e):continue
            lane=all(txt(x.get('line_position')) and txt(x.get('line_size')) for x in e.values())
            quality=sum(bool(txt(x.get(k))) for x in e.values() for k in ('score','s_count','b_count','win_rate','top2_rate','top3_rate'))
            item={'source':source,'entries':len(e),'line_available':lane,'stat_fields_present':quality}
            # Prefer a source that publishes lines and more of the requested statistics.
            if rid not in known or (lane,quality)>(known[rid]['line_available'],known[rid]['stat_fields_present']):known[rid]=item
            counts[source]+=1
    for root in roots:
        if not root.exists():continue
        for card in sorted(root.rglob('races.csv')):
            p=card.parent
            if not (p/'entries.csv').is_file() or not (p/'results.csv').is_file():continue
            try:consume(read_csv(card),read_csv(p/'entries.csv'),read_csv(p/'results.csv'),str(p.relative_to(ROOT)))
            except Exception as ex:errors.append([str(p.relative_to(ROOT)),str(ex)[:200]])
        if root.name!='grade_races':continue
        for p in sorted(root.rglob('*.zip')):
            try:
                with zipfile.ZipFile(p) as z:
                    names=set(z.namelist())
                    for a in sorted(n for n in names if n.rsplit('/',1)[-1]=='races.csv'):
                        prefix=a.rpartition('/')[0]; prefix=prefix+'/' if prefix else ''
                        if not all(prefix+k+'.csv' in names for k in ('entries','results')):continue
                        def read(k):
                            with z.open(prefix+k+'.csv') as f:
                                return list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline='')))
                        consume(read('races'),read('entries'),read('results'),str(p.relative_to(ROOT))+'!'+prefix)
            except Exception as ex:errors.append([str(p.relative_to(ROOT)),str(ex)[:200]])
    DEST.mkdir(parents=True,exist_ok=True)
    with gzip.open(INDEX,'wt',encoding='utf-8') as f:json.dump(known,f,ensure_ascii=False,sort_keys=True)
    summary={'period':[str(START),str(END)],'unique_existing_complete_races':len(known),'existing_rider_rows':sum(x['entries'] for x in known.values()),'existing_races_with_lines':sum(x['line_available'] for x in known.values()),'races_by_year':dict(Counter(str(rid_day(r).year) for r in known)),'source_counts_non_additive':dict(counts),'source_errors':errors,'not_nationwide_certified':True}
    (DEST/'archive_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ARCHIVE_AUDIT',json.dumps({k:v for k,v in summary.items() if k!='source_counts_non_additive'},ensure_ascii=False),flush=True)
class SourceBlocked(BaseException):pass
def collect(start,end,pause,resume=False):
    old.DAY_LOW,old.DAY_HIGH=START,END
    with gzip.open(INDEX,'rt',encoding='utf-8') as f:known=json.load(f)
    out=DEST/'batches'/f'{start:%Y%m%d}_{end:%Y%m%d}'
    deferred=set()
    if resume:
        prior=out
        saved=json.loads((prior/'summary.json').read_text(encoding='utf-8'))
        if saved.get('blocked_or_stopped')!='15 consecutive failures; stop and investigate instead of continuing requests':
            raise RuntimeError('resume only permitted for investigated consecutive parse failures')
        failures=read_csv(prior/'failures.csv')
        allowed_reasons=('CollectorError: race date not found on race page','ResultPayoutError: result table not found','ValueError: race identity/date mismatch')
        if not failures or any(not all(part.strip() in allowed_reasons for part in r['reason'].split(' | ')) for r in failures):
            raise RuntimeError('unclassified failure, investigate manually')
        # Retain the interrupted batch unchanged. Do not request its saved races or failed URLs again.
        saved_races=read_csv(prior/'races.csv')
        saved_entries=read_csv(prior/'entries.csv')
        saved_results=read_csv(prior/'results.csv')
        ek={(r['race_id'],r['car_no']) for r in saved_entries}
        rk={(r['race_id'],r['car_no']) for r in saved_results}
        assert len(ek)==len(saved_entries)==len(saved_results)==len(rk) and ek==rk
        assert {r['race_id'] for r in saved_races}=={r[0] for r in ek}
        for r in saved_races:
            known[r['race_id']]={'source':str(prior.relative_to(ROOT))}
        deferred={r['race_id'] for r in failures}
        out=prior.with_name(prior.name+'_resume')
    if (out/'summary.json').exists():raise RuntimeError('immutable batch already saved')
    sess=base.make_session(); sess.mount('https://',HTTPAdapter(max_retries=0))
    def fetch(url):
        time.sleep(pause)
        try:return base.fetch_html(sess,url)
        except requests.HTTPError as ex:
            if ex.response is not None and ex.response.status_code in (401,403,429):raise SourceBlocked(f'publisher HTTP {ex.response.status_code}; stop without bypass')
            raise
    records={}; discovery_fail=[]; unmapped={}; conflicts=[]; failure=[]; skipped=0; girls=0
    races=[]; entries=[]; results=[]; blocked=''; last=None
    def one(rid,ref,grade_by_track):
        problems=[]
        for url in old.odds_urls(ref.url):
            try:
                html=fetch(url); ref0=base.RaceRef(discovered_on=ref.discovered_on,race_no=int(rid[-2:]),url=url)
                frozen=base.TARGET_RACE_TYPE; base.TARGET_RACE_TYPE=ref.race_type
                try:r,e=base.extract_entries(html,ref0,require_target_label=False)
                finally:base.TARGET_RACE_TYPE=frozen
                if r['race_id']!=rid or not valid_date(rid,r):raise ValueError('race identity/date mismatch')
                cars={str(x['car_no']) for x in e}
                if not 5<=len(cars)<=9 or len(cars)!=len(e):raise ValueError('entrant count mismatch')
                if any(txt(x.get('class')).upper().startswith('L') for x in e):return None
                if not all(is_men(x) and txt(x.get('player_name')) for x in e):raise ValueError('unverified class/name')
                grade=grade_by_track.get(txt(r.get('track')).removesuffix('競輪'),'')
                # Grade is not guessed from class or race type.
                r['meeting_grade']=grade
                ls={'status':'not_published','formation':'','provider':'','riders':{}}
                try:
                    ls=lines.parse_line_formation_html(html)
                    if ls['status']=='published' and {str(x) for x in ls['riders']}!=cars:ls={'status':'car_mismatch','formation':'','provider':'','riders':{}}
                except Exception:ls={'status':'parse_error','formation':'','provider':'','riders':{}}
                for x in [r,*e]:
                    x.update({'meeting_grade':grade,'predicted_line_formation':ls['formation'],'line_status':ls['status'],'line_provider':ls['provider'],'line_source':url,'historical_snapshot_status':'historical_page_retrieved_later_not_timestamp_verified'})
                # Do not infer an official rider ID from name, term or profile text.
                for x in e:
                    x.update(ls['riders'].get(int(x['car_no']),{}));x['player_id_source']='not_verified'
                result_url=result_parser.result_url(url)
                fs=result_parser.parse_result_rows(BeautifulSoup(fetch(result_url),'lxml'))
                fc=[str(x['car_no']) for x in fs]
                if len(fc)!=len(set(fc)) or set(fc)!=cars:raise ValueError('result car mismatch')
                by={str(x['car_no']):x for x in e}
                for x in fs:
                    if txt(x.get('player_name')) and txt(x['player_name']).replace(' ','')!=txt(by[str(x['car_no'])]['player_name']).replace(' ',''):raise ValueError('entry/result rider name mismatch')
                    x.update({'race_id':rid,'race_date':r['race_date'],'track':r['track'],'race_no':r['race_no'],'race_type':r['race_type'],'result_source_url':result_url,'result_source':'楽天Kドリームス','captured_at_utc':datetime.now(timezone.utc).isoformat()})
                return r,e,fs
            except Exception as ex:problems.append(f'{type(ex).__name__}: {str(ex)[:130]}')
        raise ValueError(' | '.join(problems)[:750])
    try:
        for day in (start+timedelta(days=x) for x in range((end-start).days+1)):
            last=str(day);url=base.KDREAMS_DAILY.format(year=day.year,month=day.month,day=day.day)
            try:
                html=fetch(url)
                refs,cf,ids=old.candidate_sources(html,url,day)
                cf=[c for c in cf if rid_day(c[0])==day];conflicts.extend(cf)
                grades=old.a3_challenge.discover_meeting_grades_from_daily_html(html)
                for rid in ids-set(refs):
                    if rid_day(rid)==day:unmapped[rid]=url
                for rid,(kind,ref) in refs.items():
                    if rid_day(rid)==day:records.setdefault(rid,(ref,grades))
            except Exception as ex:discovery_fail.append({'date':str(day),'url':url,'reason':str(ex)[:350]})
        consecutive=0
        for i,(rid,(ref,grades)) in enumerate(sorted(records.items())):
            if rid in known:skipped+=1;continue
            if rid in deferred:continue
            last=rid
            try:
                v=one(rid,ref,grades)
                if v is None:girls+=1
                else:r,e,f=v;races.append(r);entries.extend(e);results.extend(f)
                consecutive=0
            except Exception as ex:
                failure.append({'race_id':rid,'race_date':str(rid_day(rid)),'stage':'full_race','url':ref.url,'reason':str(ex)[:750]})
                consecutive+=1
                if consecutive>=15:raise SourceBlocked('15 consecutive failures; stop and investigate instead of continuing requests')
            if i%30==0:print('PROGRESS',i+1,len(records),'new',len(races),'skip archived',skipped,'fail',len(failure),flush=True)
    except SourceBlocked as ex:blocked=str(ex)
    keys=lambda rr:{(str(x['race_id']),str(x['car_no'])) for x in rr}
    assert len(keys(entries))==len(entries)==len(results)==len(keys(results)) and keys(entries)==keys(results)
    ridset={str(x['race_id']) for x in races}
    assert len(ridset)==len(races) and not ridset.intersection(known)
    assert all(start<=rid_day(r)<=end for r in ridset)
    old.emit(out/'races.csv',RF,races);old.emit(out/'entries.csv',EF,entries);old.emit(out/'results.csv',TF,results);old.emit(out/'failures.csv',old.FAIL_FIELDS,failure)
    old.emit(out/'unmapped.csv',['race_id','source_url'],[{'race_id':k,'source_url':v} for k,v in sorted(unmapped.items())])
    summary={'period':[str(start),str(end)],'discovered_men_candidates':len(records),'archived_skipped':skipped,'new_full_result_races':len(races),'new_rider_rows':len(entries),'new_races_with_lines':sum(r['line_status']=='published' for r in races),'line_status_counts':dict(Counter(r['line_status'] for r in races)),'failures':len(failure),'deferred_prior_failed_races':len(deferred),'unmapped_daily_links':len(unmapped),'daily_discovery_failures':discovery_fail,'conflicts':conflicts,'girls_excluded':girls,'blocked_or_stopped':blocked,'last_processed':last,'incomplete':bool(blocked or failure or discovery_fail or unmapped or deferred),'historical_snapshot_status':'not contemporaneously verified','nationwide_completeness_certified':False}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('BATCH_REPORT',json.dumps({k:v for k,v in summary.items() if k not in ('conflicts','daily_discovery_failures')},ensure_ascii=False),flush=True)
    if blocked or not records or not (skipped or races):return 2
    return 0
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['index','collect']);p.add_argument('--start');p.add_argument('--end');p.add_argument('--pause',type=float,default=1.0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.mode=='index':scan_archive();return 0
    start,end=date.fromisoformat(a.start),date.fromisoformat(a.end)
    if not START<=start<=end<=END or (end-start).days>15 or a.pause<1:p.error('batch max 16 days; pause >=1 second')
    return collect(start,end,a.pause,a.resume)
if __name__=='__main__':raise SystemExit(main())
