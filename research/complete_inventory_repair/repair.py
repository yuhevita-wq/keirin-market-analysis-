"""Repair only the red cells of the frozen 2023 inventory; never replace accepted races."""
import csv,gzip,json,os,re,sys,tempfile,subprocess,hashlib,time
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit,urlunsplit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"complete_race_inventory"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"complete_inventory_bias"))
import build as B
from audit import grade,race_type,cls,only
from keirin_market_analysis import s_yosen_2025 as C
from keirin_market_analysis.line_formation_2025 import parse_line_formation_html
from keirin_market_analysis.results_payouts_2025 import parse_result_page,result_url
from odds_market.collect_all_odds import parse_all,FIELDS
BASE=Path("research/complete_race_inventory/dataset")
CERT=Path("odds_market/vault_public_cert.pem")
REPORT=json.loads((BASE/"report-2023.json").read_text())
OUT=Path("repair-output");OUT.mkdir(exist_ok=True)
MONTH=sys.argv[1] if len(sys.argv)>1 else ""
def clear(src,k,d,sha=None):
    if sha and B.digest(src.read_bytes())!=sha:raise RuntimeError("source checksum mismatch")
    p=d/"clear.gz"
    subprocess.run(["openssl","cms","-decrypt","-binary","-inform","DER","-in",str(src),"-recip",str(CERT),"-inkey",str(k),"-out",str(p)],check=True,capture_output=True)
    return p
def records(src,k,d,sha=None):
    p=clear(src,k,d,sha)
    try:
        with gzip.open(p,"rt",encoding="utf-8") as f:
            for l in f:yield json.loads(l)
    finally:p.unlink(missing_ok=True)
def prepare(k,d):
    rejected={x["race_id"]:x["reasons"] for x in records(BASE/REPORT["excluded_ledger"]["file"],k,d,REPORT["excluded_ledger"]["sha256"])}
    accepted={}
    for a in REPORT["files"]:
        if a["file"].startswith(MONTH):
            for x in records(BASE/a["file"],k,d,a["sha256"]):accepted[x["race_id"]]=x
    dates={};types=defaultdict(set);grades=defaultdict(set);meet=defaultdict(set);urls=defaultdict(set);cal={}
    for p in sorted(Path("data/nationwide_calendar").glob("2023-*/race_index.csv.gz")):
        with gzip.open(p,"rt",encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                rid=r["race_id"];cal[rid]=race_type(r.get("race_type"));dates[rid]=r["race_date"]
                if r.get("odds_page_url"):urls[rid].add(r["odds_page_url"])
    for src,files,z in B.packages():
        for r in B.rows(files,z,"races"):
            if not B.year_day(r,2023):continue
            rid=B.key(r);dates.setdefault(rid,r["race_date"])
            t=race_type(r.get("race_type"));g=grade(r.get("meeting_grade"))
            if t:types[rid].add(t)
            if g:grades[rid].add(g);meet[rid[:10]].add(g)
            if r.get("source_url"):urls[rid].add(r["source_url"])
    for rid,x in accepted.items():
        r=x["features"]["race"];dates[rid]=r["race_date"];g=grade(r["meeting_grade"])
        if g:meet[rid[:10]].add(g)
    target={}
    for rid,why in rejected.items():
        day=dates.get(rid,"")
        if not day.startswith(MONTH):continue
        t=cal.get(rid) or only(types[rid]);c=cls(t)
        if c!="A3" and not(c=="S" and MONTH<="2023-03"):continue
        g=only(grades[rid])
        if g=="unknown":g=only(meet[rid[:10]])
        possible=set()
        for u in urls[rid]:
            p=urlsplit(u)
            if p.scheme=="https" and p.netloc=="keirin.kdreams.jp" and "/racedetail/"+rid+"/" in p.path:
                possible.add(urlunsplit((p.scheme,p.netloc,p.path,"pageType=odds","")))
        target[rid]={"day":day,"type":t,"class":c,"grade":g,"url":next(iter(possible)) if len(possible)==1 else None,"old_reasons":why}
    return target,accepted
def saved_books(target,k,d):
    books={};bad=set();stats=Counter()
    for fp,day,cert in B.odds_files(2023):
        if not day.startswith(MONTH):continue
        p=clear(fp,k,d);stats["decrypted_files"]+=1
        try:
            grouped=defaultdict(list)
            with gzip.open(p,"rt",encoding="utf-8-sig",newline="") as f:
                rd=csv.DictReader(f)
                if tuple(rd.fieldnames or ())!=FIELDS:raise RuntimeError("odds schema")
                for r in rd:
                    if r["race_id"] in target:grouped[r["race_id"]].append(r)
            for rid,rs in grouped.items():
                v=B.book(rs)
                if v is None:bad.add(rid);continue
                old=books.get(rid)
                if old and (old[0],old[1])!=(day,v):bad.add(rid)
                else:books[rid]=(day,v,str(fp))
        finally:p.unlink()
    for rid in bad:books.pop(rid,None)
    return books,bad,stats
def obtain(item,books,bad,existing):
    rid,t=item;day=t["day"];url=t["url"]; stage="source"
    try:
        if not url:raise ValueError("missing_or_conflicting_source_url")
        if t["grade"] in ("unknown","conflict"):raise ValueError("missing_or_conflicting_meeting_grade")
        if rid in bad:raise ValueError("conflicting_or_invalid_archived_odds")
        session=C.make_session()
        stage="racecard";time.sleep(.6);html=C.fetch_html(session,url)
        ref=C.RaceRef(discovered_on=day,race_no=int(rid[-4:]),url=url)
        meta,entries=C.extract_entries(html,ref,require_target_label=False)
        if meta["race_id"]!=rid or meta["race_date"]!=day:raise ValueError("card_id_date_mismatch")
        meta.update(race_type=t["type"],meeting_grade=t["grade"])
        classes={B.norm(e["class"]) for e in entries}
        if (t["class"]=="A3" and classes!={"A3"}) or (t["class"]=="S" and not all(c.startswith("S") for c in classes)):raise ValueError("rider_class_mismatch")
        stage="line";line=parse_line_formation_html(html)
        meta.update(predicted_line_formation=line["formation"],line_status=line["status"])
        obj,why=B.card(meta,{int(e["car_no"]):e for e in entries})
        if why:raise ValueError(why)
        oldcards,oldfinish,oldpays,bc,bf,bp,podium=existing
        if rid in bc or rid in bf or rid in bp:raise ValueError("conflicting_existing_source")
        if rid in oldcards and B.stable(B.snapshot_core(oldcards[rid][0]))!=B.stable(B.snapshot_core(obj)):
            # A complete archived card has priority; never silently replace it.
            obj=oldcards[rid][0]
        n=len(obj["entries"]);stage="result";time.sleep(.6);res,pay=parse_result_page(C.fetch_html(session,result_url(url)))
        rr=[(B.integer(r["finish_position"]),B.integer(r["car_no"])) for r in res]
        if len(rr)!=n or {p for p,c in rr}!=set(range(1,n+1)) or {c for p,c in rr}!=set(range(1,n+1)):raise ValueError("nonstandard_or_incomplete_finish")
        order=[c for p,c in sorted(rr)]
        if rid in podium and tuple(order[:3])!=podium[rid]:raise ValueError("verified_podium_mismatch")
        if rid in oldfinish and order!=oldfinish[rid][0]:raise ValueError("archived_finish_mismatch")
        stage="payout";pays,invalid=B.payouts_for(pay)
        if invalid or set(pays)!=B.expected_payouts(order,n):raise ValueError("incomplete_or_invalid_actual_payout")
        if any(pays.get(q)!=v for q,v in oldpays.get(rid,{}).items()):raise ValueError("archived_payout_mismatch")
        stage="odds"
        if rid in books:
            date,(nn,prices),osrc=books[rid]
            if date!=day or nn!=n:raise ValueError("archived_odds_card_mismatch")
        else:
            raw=[dict(zip(FIELDS,r)) for r in parse_all(html,rid)]
            v=B.book(raw)
            if v is None or v[0]!=n:raise ValueError("incomplete_new_all_offered_odds")
            nn,prices=v;osrc=url
        ex=B.expected(n)
        if set(prices)!=set(ex) or any(set(prices[m])!={"-".join(map(str,q)) for q in keys} for m,keys in ex.items()):raise ValueError("odds_grid_mismatch")
        rec={"race_id":rid,"features":obj,"final_odds":prices,"labels":{"finish_order":order,"payout_yen":{m:{"-".join(map(str,q)):v for (mm,q),v in pays.items() if mm==m} for m in prices}},"source":{"card":oldcards[rid][1] if rid in oldcards and obj is oldcards[rid][0] else url,"finish":result_url(url),"payout":[result_url(url)],"odds":osrc,"repair":"2023 red cells"},"price_phase":"final"}
        return rid,rec,None
    except Exception as e:
        return rid,None,{"stage":stage,"error":str(e)[:220]}
def main():
    if MONTH not in ("2023-01","2023-02","2023-03","2023-04"):raise ValueError("invalid month")
    secret=os.environ.pop("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM","")
    if not secret:raise RuntimeError("missing key")
    with tempfile.TemporaryDirectory() as dd:
        d=Path(dd);k=d/"key.pem";fd=os.open(k,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f:f.write(secret.replace("\r\n","\n"))
        secret=""
        target,accepted=prepare(k,d)
        expected={"2023-01":871,"2023-02":822,"2023-03":845,"2023-04":441}
        if len(target)!=expected[MONTH]:raise RuntimeError("target count does not match frozen audit: "+str(len(target)))
        print("REPAIR_TARGET",MONTH,len(target),flush=True)
        books,bad,stats=saved_books(target,k,d)
        cards,finishes,pays,bc,bf,bp,seen,why,ps,podium,srcstats=B.load_sources(2023)
        existing=(cards,finishes,pays,bc,bf,bp,podium)
        new={};fail={};progress=0;outcomes=Counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for rid,rec,err in pool.map(lambda t:obtain(t,books,bad,existing),sorted(target.items())):
                progress+=1
                if rec:
                    assert rid not in accepted and rid in target
                    new[rid]=rec;outcomes[target[rid]["class"]]+=1
                else:fail[rid]=err
                if progress%100==0:print("REPAIR_PROGRESS",MONTH,progress,len(new),len(fail),flush=True)
        assert len(new)+len(fail)==len(target)
        delta=d/"delta.gz"
        with gzip.open(delta,"wt",encoding="utf-8") as f:
            for rid,x in sorted(new.items()):f.write(B.stable(x)+"\n")
        out=OUT/(MONTH+"-delta.jsonl.gz.p7m");B.seal(delta,out,CERT)
        # Failure IDs and detailed errors are kept inside encrypted ledger.
        ledger=d/"ledger.gz"
        with gzip.open(ledger,"wt",encoding="utf-8") as f:
            for rid,err in sorted(fail.items()):f.write(B.stable({"race_id":rid,**err})+"\n")
        lo=OUT/(MONTH+"-failures.jsonl.gz.p7m");B.seal(ledger,lo,CERT)
        report={"month":MONTH,"target":len(target),"targets_by_class":dict(Counter(x["class"] for x in target.values())),"added":len(new),"added_by_class":dict(outcomes),"failed":len(fail),"failure_stages":dict(Counter(x["stage"] for x in fail.values())),"old_odds":len(books),"archive_invalid":len(bad),"delta":{"file":out.name,"sha256":B.digest(out.read_bytes())},"failure_ledger":{"file":lo.name,"sha256":B.digest(lo.read_bytes())}}
        (OUT/(MONTH+"-repair.json")).write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print("REPAIR_RESULT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
