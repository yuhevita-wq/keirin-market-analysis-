"""Durable encrypted full-race collection. Public logs contain counts, not odds."""
import argparse,calendar,gzip,hashlib,json,os,re,subprocess,tempfile,time
from collections import Counter
from datetime import date,timedelta
from pathlib import Path
import requests
from odds_market import collect_all_odds as odds
from odds_market.full_race_pilot import collect,MARKETS

def sha(b):return hashlib.sha256(b).hexdigest()
def api():
    s=requests.Session()
    s.headers.update({"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
    return s
def root():return "https://api.github.com/repos/"+os.environ["GH_REPO"]
def pages(s,url):
    for n in range(1,101):
        for attempt in range(4):
            try:
                r=s.get(url,params={"per_page":100,"page":n},timeout=(20,60));r.raise_for_status()
                break
            except (requests.Timeout,requests.ConnectionError,requests.HTTPError) as e:
                response=getattr(e,"response",None)
                if response is not None and response.status_code not in (408,429,500,502,503,504):raise
                if attempt==3:raise
                delay=15*(2**attempt)
                if response is not None and response.headers.get("Retry-After","").isdigit():
                    delay=max(delay,int(response.headers["Retry-After"]))
                time.sleep(delay)
        items=r.json()
        yield from items
        if len(items)<100:return
    raise RuntimeError("pagination limit")
def release(s,key):
    tag="haruq-full-race-v1-"+key
    for item in pages(s,root()+"/releases"):
        if item["tag_name"]==tag:
            if not item["draft"]:raise RuntimeError("refuse published release")
            return item
    r=s.post(root()+"/releases",json={"tag_name":tag,"target_commitish":os.environ["GITHUB_SHA"],"name":tag,"draft":True,"body":"Encrypted historical full-race archive. Do not publish."},timeout=60);r.raise_for_status()
    return r.json()
def assets(s,rel):
    return {a["name"]:a for a in pages(s,root()+"/releases/"+str(rel["id"])+"/assets")}
def read(s,a):
    url=root()+"/releases/assets/"+str(a["id"])
    for attempt in range(5):
        try:
            r=s.get(url,headers={"Accept":"application/octet-stream"},timeout=(20,120))
            r.raise_for_status()
            b=r.content
            if a.get("digest") and a["digest"]!="sha256:"+sha(b):
                raise ValueError("asset digest mismatch")
            return b
        except (requests.Timeout,requests.ConnectionError,requests.exceptions.ChunkedEncodingError,requests.HTTPError) as e:
            response=getattr(e,"response",None)
            if response is not None and response.status_code not in (408,429,500,502,503,504):raise
            if attempt==4:raise
            delay=15*(2**attempt)
            if response is not None:
                retry_after=response.headers.get("Retry-After","")
                if retry_after.isdigit():delay=max(delay,int(retry_after))
            print("GitHub asset read retry",a["id"],attempt+1,type(e).__name__,flush=True)
            time.sleep(delay)
def upload(s,rel,p):
    expected=sha(p.read_bytes())
    # Never blindly re-POST after an ambiguous upload result; reconcile by name.
    for attempt in range(3):
        try:
            with p.open("rb") as f:
                r=s.post(rel["upload_url"].split("{")[0],params={"name":p.name},headers={"Content-Type":"application/octet-stream"},data=f,timeout=(20,120))
            r.raise_for_status()
            asset=r.json()
        except (requests.Timeout,requests.ConnectionError,requests.HTTPError) as e:
            response=getattr(e,"response",None)
            if response is not None and response.status_code not in (408,422,429,500,502,503,504):raise
            asset=assets(s,rel).get(p.name)
            if asset is None:
                if attempt==2:raise
                delay=15*(2**attempt)
                if response is not None and response.headers.get("Retry-After","").isdigit():
                    delay=max(delay,int(response.headers["Retry-After"]))
                print("GitHub upload retry",attempt+1,type(e).__name__,flush=True)
                time.sleep(delay)
                continue
        if sha(read(s,asset))!=expected:raise ValueError("upload readback mismatch")
        return asset
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def encode(records,p,cert,tmp):
    plain=tmp/"plain.jsonl.gz"
    with gzip.open(plain,"wt",encoding="utf-8") as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
    h=sha(plain.read_bytes())
    # Same public certificate and CMS format as the existing archive.
    subprocess.run(["openssl","cms","-encrypt","-binary","-aes-256-gcm","-in",str(plain),"-outform","DER","-out",str(p),str(cert)],check=True)
    plain.unlink()
    return h
def valid_checkpoint(s,item,all_assets,day):
    if item.get("date")!=day or item.get("schema")!="haruq_full_race_day_v1" or item.get("blocked") or not item.get("discovery_complete"):return False
    if item["discovered"]!=item["complete_races"]+item["girls_excluded"]+len(item["failures"]):return False
    if item["complete_races"]:
        a=all_assets.get(item["asset_name"])
        if not a or sha(read(s,a))!=item["ciphertext_sha256"]:return False
    return True
def main():
    p=argparse.ArgumentParser();p.add_argument("--month",required=True);a=p.parse_args()
    if not re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])",a.month) or not "2025-01"<=a.month<="2026-11":p.error("outside scope")
    day=date.fromisoformat(a.month+"-01");ndays=calendar.monthrange(day.year,day.month)[1]
    out=Path("full-race-audit");out.mkdir(exist_ok=True)
    s=api();rel=release(s,a.month);existing=assets(s,rel)
    cert=Path("odds_market/vault_public_cert.pem").resolve()
    source=requests.Session();source.headers["User-Agent"]="Keirin-Research-Odds-Collector/1.0"
    run=os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    report=[];seen=set();blocked=False
    for offset in range(ndays):
        d=day+timedelta(days=offset);ds=str(d)
        matches=sorted((x for n,x in existing.items() if n.startswith("day-"+ds+"-") and n.endswith(".json")),key=lambda x:x["id"],reverse=True)
        prior=None
        for x in matches:
            obj=json.loads(read(s,x))
            if valid_checkpoint(s,obj,existing,ds):prior=obj;break
        if prior:
            ids=set(prior["race_ids"])
            if len(ids)!=prior["complete_races"] or seen.intersection(ids):raise ValueError("duplicate resumed race")
            seen.update(ids);report.append(prior)
            dump(out/"summary.json",{"month":a.month,"days":report})
            print(ds,"resumed",prior["complete_races"],"missing",len(prior["failures"]),flush=True)
            continue
        records=[];failed=[];girls=0;discovered=0;discovery_complete=False
        try:
            urls=odds.discover(source,d,2)
            discovered=len(urls);discovery_complete=bool(urls)
        except Exception as e:
            if isinstance(e,requests.HTTPError) and e.response is not None and e.response.status_code in (403,429):blocked=True
            failed.append({"race_id":None,"reason":"index "+type(e).__name__+": "+str(e)[:180]})
            urls={}
        for rid,url in sorted(urls.items()):
            if blocked:break
            try:
                records.append(collect(source,rid,url,d,""))
            except odds.ExcludedRace:girls+=1
            except Exception as e:
                failed.append({"race_id":rid,"reason":type(e).__name__+": "+str(e)[:180]})
                if isinstance(e,requests.HTTPError) and e.response is not None and e.response.status_code in (403,429):blocked=True
        if discovery_complete and not blocked:
            retry=[]
            for f in failed:
                rid=f["race_id"]
                if blocked or rid not in urls:retry.append(f);continue
                try:records.append(collect(source,rid,urls[rid],d,""))
                except odds.ExcludedRace:girls+=1
                except Exception as e:
                    retry.append({"race_id":rid,"reason":type(e).__name__+": "+str(e)[:180],"initial_reason":f["reason"]})
                    if isinstance(e,requests.HTTPError) and e.response is not None and e.response.status_code in (403,429):blocked=True
            failed=retry
        ids={r["race_id"] for r in records}
        if len(ids)!=len(records) or seen.intersection(ids):raise ValueError("duplicate race")
        seen.update(ids)
        counts=Counter()
        for r in records:
            for k,m in r["odds"]["markets"].items():counts[k]+=len(m["quotes"])
        item={"schema":"haruq_full_race_day_v1","date":ds,"discovered":discovered,"discovery_complete":discovery_complete,"girls_excluded":girls,"complete_races":len(records),"race_ids":sorted(ids),"market_rows":dict(counts),"entries":sum(len(r["entries"]) for r in records),"result_rows":sum(len(r["results"]["finish_rows"]) for r in records),"payout_rows":sum(len(r["results"]["payout_rows"]) for r in records),"failures":failed,"blocked":blocked}
        if not blocked and discovery_complete and len(records)+girls+len(failed)!=discovered:raise ValueError("day counts mismatch")
        with tempfile.TemporaryDirectory() as t:
            tmp=Path(t)
            if records:
                dest=tmp/f"full-race-{ds}-{run}.jsonl.gz.p7m"
                item["plaintext_sha256"]=encode(records,dest,cert,tmp)
                item.update(asset_name=dest.name,ciphertext_sha256=sha(dest.read_bytes()),ciphertext_bytes=dest.stat().st_size)
                asset=upload(s,rel,dest);item["asset_id"]=asset["id"]
            cp=tmp/f"day-{ds}-{run}.json";dump(cp,item);upload(s,rel,cp)
        report.append(item);dump(out/"summary.json",{"month":a.month,"days":report})
        print(ds,"discovered",discovered,"complete",len(records),"girls",girls,"missing",len(failed),flush=True)
        if blocked or not discovery_complete:break
    total=sum(x["complete_races"] for x in report)
    if total!=len(seen):raise ValueError("monthly ID mismatch")
    complete_calendar=len(report)==ndays and all(x["discovery_complete"] and not x["blocked"] for x in report)
    market=Counter()
    for x in report:market.update(x["market_rows"])
    summary={"schema":"haruq_full_race_month_v1","month":a.month,"release_id":rel["id"],"complete_calendar":complete_calendar,"complete_races":total,"remaining_failures":sum(len(x["failures"]) for x in report),"market_rows":dict(market),"days":report,"cipher":"CMS AES-256-GCM DER","price_phase":"final","history_joined":False}
    dump(out/"summary.json",summary)
    path=out/f"month-{a.month}-{run}.json";dump(path,summary);upload(s,rel,path)
    print(json.dumps({k:v for k,v in summary.items() if k!="days"},ensure_ascii=False),flush=True)
    if not complete_calendar or not total:raise SystemExit("Incomplete calendar or source access; retained checkpoints.")
    if summary["remaining_failures"]:print("::warning::Some races missing; see daily failure ledger.")
if __name__=="__main__":main()
