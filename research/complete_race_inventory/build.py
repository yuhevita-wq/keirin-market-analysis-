"""Strict inventory of saved keirin data; no model, no betting simulation.
Only complete records are exported. Plaintext exists only in runner temp storage.
"""
import csv, gzip, hashlib, io, itertools, json, math, os, re, sqlite3, subprocess, sys, tempfile, unicodedata, zipfile
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from odds_market.collect_all_odds import expected, FIELDS
DATA=ROOT/"data"
OUT=ROOT/"complete-race-inventory-output"
OUT.mkdir(exist_ok=True)
LAST="2026-10-31"
ID=re.compile(r"^[0-9]{16}$")
NUM="age term gear score s_count b_count nige_count makuri_count sashi_count mark_count first_count second_count third_count outside_count win_rate top2_rate top3_rate".split()
TEXT="player_name prefecture class style".split()
META="race_date track meeting_grade race_no race_type start_time deadline".split()
BETS={"trifecta":"3rentan","trio":"3renpuku","exacta":"2shatan","quinella":"2shafuku","wide":"wide","frame_exacta":"2wakutan","frame_quinella":"2wakufuku","3連単":"3rentan","3連複":"3renpuku","2車単":"2shatan","2車複":"2shafuku","ワイド":"wide","2枠単":"2wakutan","2枠複":"2wakufuku"}
BETS.update({v:v for v in list(BETS.values())})
UNORDERED={"3renpuku","2shafuku","wide","2wakufuku"}
ROOTS=["2021","2022","2023","2024","2025","2026_h1","2026_future_block1","a_class_12","a3_challenge","grade_races","g3","unarchived_races_v1","rider_condition_2026_backfill","rider_condition_gap_2026","new_archive","nationwide","historical","extra_races"]
def norm(x):return unicodedata.normalize("NFKC",str(x or "")).strip()
def number(x):
    try:
        v=float(norm(x).replace(",",""))
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None
def integer(x):
    v=number(x)
    return int(v) if v is not None and v.is_integer() else None
def key(r):return norm(r.get("race_id"))
def seq(x):return tuple(map(int,re.findall(r"[0-9]+",norm(x))))
def stable(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"))
def digest(b):return hashlib.sha256(b).hexdigest()
def year_day(r,year):
    day=norm(r.get("race_date"))
    return bool(ID.fullmatch(key(r)) and re.fullmatch(r"20\d\d-\d\d-\d\d",day) and day.startswith(str(year)) and day<=LAST)
def csv_rows(f):
    return csv.DictReader(f)
def read_file(p):
    op=gzip.open if p.suffix==".gz" else open
    with op(p,"rt",encoding="utf-8-sig",newline="") as f:yield from csv_rows(f)
def packages():
    # Canonical roots, not their all_classes duplicate copies. Include all
    # discovered CSV/GZIP/ZIP bundles with a recorded race or result table.
    names={"races.csv","entries.csv","results.csv","payouts.csv","races.csv.gz","entries.csv.gz","results.csv.gz","payouts.csv.gz"}
    folders=set();zips=set()
    for r in ROOTS:
        root=DATA/r
        if not root.exists():continue
        for p in root.rglob("*"):
            if p.is_file() and p.name in names:folders.add(p.parent)
            elif p.is_file() and p.suffix==".zip":zips.add(p)
    for p in sorted(folders):
        files={k:next((p/(k+s) for s in (".csv",".csv.gz") if (p/(k+s)).is_file()),None) for k in ("races","entries","results","payouts")}
        yield str(p.relative_to(ROOT)),files,None
    for p in sorted(zips):
        with zipfile.ZipFile(p) as z:
            groups=defaultdict(dict)
            for n in z.namelist():
                base=Path(n).name
                if base in names:groups[str(Path(n).parent)][base.split(".")[0]]=n
            for prefix,files in sorted(groups.items()):
                yield str(p.relative_to(ROOT))+"!"+prefix,files,z
def rows(files,z,k):
    p=files.get(k)
    if p is None:return
    if z is None:yield from read_file(p);return
    with z.open(p) as raw:
        stream=gzip.GzipFile(fileobj=raw) if p.endswith(".gz") else raw
        with io.TextIOWrapper(stream,encoding="utf-8-sig",newline="") as f:yield from csv_rows(f)
def line_for(r,es):
    text=norm(r.get("predicted_line_formation"))
    status=norm(r.get("line_status")).lower()
    if not text or status!="published":return None
    try:
        lines=[tuple(map(int,g.split("-"))) for g in text.split("/")]
        flat=list(itertools.chain.from_iterable(lines))
        if len(flat)!=len(set(flat)) or set(flat)!=set(es):return None
        return lines
    except ValueError:return None
def card(r,es):
    n=len(es)
    if n not in (5,6,7,9) or set(es)!=set(range(1,n+1)):return None,"unsupported_or_incomplete_entries"
    ec=integer(r.get("entry_count"))
    if ec is not None and ec!=n:return None,"entry_count_mismatch"
    if not all(norm(r.get(k)) for k in META):return None,"missing_race_metadata"
    if "ガールズ" in norm(r.get("race_type")) or any(norm(e.get("class")).startswith("L") for e in es.values()):return None,"girls_not_in_archive_scope"
    lines=line_for(r,es)
    if lines is None:return None,"missing_or_invalid_published_line"
    result=[]
    for c,e in sorted(es.items()):
        if not all(norm(e.get(k)) for k in TEXT):return None,"missing_rider_identity_or_style"
        if "欠車" in norm(e.get("player_profile")):return None,"withdrawn_rider"
        vals={k:number(e.get(k)) for k in NUM}
        if any(v is None or v<0 for v in vals.values()) or not 30<=vals["score"]<=150 or any(vals[k]>100 for k in ("win_rate","top2_rate","top3_rate")):return None,"missing_or_invalid_rider_stats"
        if not vals["win_rate"]<=vals["top2_rate"]<=vals["top3_rate"]:return None,"inconsistent_rider_rates"
        ix,pos=next((i,j) for i,g in enumerate(lines,1) for j,cc in enumerate(g,1) if cc==c)
        result.append({"car_no":c,**{k:norm(e[k]) for k in TEXT},**vals,"line_id":ix,"line_position":pos,"line_size":len(lines[ix-1]),"player_id":norm(e.get("player_id")) or None,"player_id_status":norm(e.get("player_id_status")) or None})
    return {"race":{k:norm(r[k]) for k in META},"line":lines,"entries":result},None
def snapshot_core(x):
    # A missing optional official identifier does not create a conflict.
    return {"race":x["race"],"line":x["line"],"entries":[{k:v for k,v in e.items() if k not in ("player_id","player_id_status")} for e in x["entries"]]}
def save_unique(store,bad,rid,item,source,core=lambda x:x):
    if rid in bad:return
    if rid in store:
        old,src=store[rid]
        if stable(core(old))!=stable(core(item)):bad.add(rid);store.pop(rid,None)
    else:store[rid]=(item,source)
def payouts_for(rows):
    result={};bad=False
    for r in rows:
        m=BETS.get(norm(r.get("bet_code"))) or BETS.get(norm(r.get("ticket_type")))
        if not m:continue
        status=norm(r.get("status")).lower()
        if status=="not_offered":continue
        sel=seq(r.get("combination"))
        if m in UNORDERED:sel=tuple(sorted(sel))
        amt=integer(r.get("payout_yen"))
        if not sel or amt is None or amt<=0 or status not in ("paid",""):
            bad=True;continue
        v=(m,sel)
        if v in result and result[v]!=amt:bad=True
        result[v]=amt
    return result,bad
def expected_payouts(order,n):
    a,b,c=order[:3];out={"3rentan":{(a,b,c)},"3renpuku":{tuple(sorted((a,b,c)))},"2shatan":{(a,b)},"2shafuku":{tuple(sorted((a,b)))},"wide":set(itertools.combinations(sorted((a,b,c)),2))}
    if n==9:
        f=lambda x:x if x<=3 else (x-4)//2+4
        out["2wakutan"]={(f(a),f(b))};out["2wakufuku"]={tuple(sorted((f(a),f(b))))}
    return {(m,k) for m,keys in out.items() for k in keys}
def load_sources(year):
    cards={};finishes={};pays=defaultdict(dict)
    bad_card=set();bad_finish=set();bad_pay=set();seen=set();reasons=defaultdict(set)
    pay_sources=defaultdict(set); source_stats=Counter();source_errors=[]
    for src,files,z in packages():
        source_stats["bundles_seen"]+=1
        local={};ents=defaultdict(dict);dups=set();rr=defaultdict(dict);rd=defaultdict(set);pr=defaultdict(list)
        for r in rows(files,z,"races"):
            if year_day(r,year):
                rid=key(r);seen.add(rid)
                if rid in local and local[rid]!=r:dups.add(rid)
                local[rid]=r
        for e in rows(files,z,"entries"):
            rid=key(e)
            if rid not in local:continue
            c=integer(e.get("car_no"))
            if c is None or c in ents[rid]:dups.add(rid);continue
            ents[rid][c]=e
        for rid,r in local.items():
            if rid in dups:reasons[rid].add("duplicate_card_rows");continue
            obj,why=card(r,ents[rid])
            if why:reasons[rid].add(why);continue
            save_unique(cards,bad_card,rid,obj,src,snapshot_core)
        for r in rows(files,z,"results"):
            if not year_day(r,year):continue
            rid=key(r);seen.add(rid);c=integer(r.get("car_no"));f=integer(r.get("finish_position"))
            if c is None or f is None or f<1:rd[rid].add("nonstandard_result");continue
            if c in rr[rid] and rr[rid][c]!=f:rd[rid].add("conflicting_result_rows")
            rr[rid][c]=f
        for rid,v in rr.items():
            if rd[rid] or len(v)<5 or set(v.values())!=set(range(1,len(v)+1)):
                reasons[rid].add("incomplete_or_nonstandard_full_finish");continue
            order=[c for c,f in sorted(v.items(),key=lambda x:x[1])]
            save_unique(finishes,bad_finish,rid,order,src)
        for r in rows(files,z,"payouts"):
            if year_day(r,year):pr[key(r)].append(r);seen.add(key(r))
        for rid,rs in pr.items():
            v,b=payouts_for(rs)
            if b:bad_pay.add(rid)
            for k,amt in v.items():
                if k in pays[rid] and pays[rid][k]!=amt:bad_pay.add(rid)
                pays[rid][k]=amt
            if v:pay_sources[rid].add(src)
    podium={}
    p=DATA/"result_universe_v2"/"combined"/f"results_{year}.jsonl.gz"
    if p.exists():
        with gzip.open(p,"rt",encoding="utf-8") as f:
            for l in f:
                j=json.loads(l);rid=key(j)
                if ID.fullmatch(rid):
                    seen.add(rid);v=tuple(map(int,j["finish_order"]))
                    if rid in podium and podium[rid]!=v:bad_finish.add(rid)
                    podium[rid]=v
    return cards,finishes,pays,bad_card,bad_finish,bad_pay,seen,reasons,pay_sources,podium,source_stats
def odds_files(year):
    root=DATA/"odds_ciphertext"/str(year)
    cert=ROOT/"odds_market/vault_public_cert.pem"
    for p in sorted(root.rglob("*.p7m")):
        day=p.parent.name
        if re.fullmatch(r"20\d\d-\d\d-\d\d",day) and day<=LAST:yield p,day,cert
    if year==2026:
        base=ROOT/"sealed-h2";folder=base/"data/odds_h2_2026_encrypted"
        for p in sorted((folder/"audit").glob("*.json")):
            a=json.loads(p.read_text());day=a["date"]
            if day>LAST:continue
            for o in a["ciphertexts"]:
                fp=base/o["path"]
                if "all_bets" not in fp.parts:continue
                if not fp.resolve().is_relative_to(folder.resolve()) or digest(fp.read_bytes())!=o["sha256"]:raise RuntimeError("H2 archive checksum mismatch")
                yield fp,day,base/"odds_market/vault_public_cert.pem"
def book(raw):
    cars={c for r in raw if r["bet_type"]=="3rentan" for c in seq(r["selection"])}
    n=len(cars)
    if n not in (5,6,7,9) or cars!=set(range(1,n+1)):return None
    exp=expected(n);got=defaultdict(dict)
    for r in raw:
        m=r["bet_type"];k=seq(r["selection"]);lo=number(r["odds_min"]);hi=number(r["odds_max"])
        if m not in exp or k not in exp[m] or k in got[m] or lo is None or hi is None or lo<1 or hi<lo or (m!="wide" and lo!=hi):return None
        got[m][k]=[lo,hi]
    if any(set(got[m])!=v for m,v in exp.items()):return None
    return n,{m:{"-".join(map(str,k)):v for k,v in sorted(d.items())} for m,d in sorted(got.items())}
def seal(path,target,cert):
    subprocess.run(["openssl","cms","-encrypt","-binary","-aes-256-gcm","-in",str(path),"-out",str(target),"-outform","DER",str(cert)],check=True,capture_output=True)
def run_year(year,tmp,kpath):
    cards,finishes,pays,bc,bf,bp,seen,why,ps,podium,srcstats=load_sources(year)
    stats=Counter();by_month=defaultdict(Counter);odds_seen=set();invalid=set();odds_bad=set()
    # Store only accepted candidate odds on disk and compare all duplicate
    # decrypted books, even when a race fails other completeness gates.
    db=sqlite3.connect(tmp/f"{year}.sqlite")
    db.execute("CREATE TABLE book(rid TEXT PRIMARY KEY, day TEXT, hash TEXT, payload TEXT, source TEXT)")
    for fp,day,cert in odds_files(year):
        stats["cipher_files"]+=1
        plain=tmp/"odds.csv.gz"
        try:
            dec=subprocess.run(["openssl","cms","-decrypt","-binary","-inform","DER","-in",str(fp),"-recip",str(cert),"-inkey",str(kpath),"-out",str(plain)],capture_output=True)
            if dec.returncode!=0:stats["decrypt_failed_files"]+=1;continue
            with gzip.open(plain,"rt",encoding="utf-8-sig",newline="") as f:
                rd=csv.DictReader(f)
                if tuple(rd.fieldnames or ())!=FIELDS:raise RuntimeError("unexpected odds schema")
                grouped=defaultdict(list)
                for r in rd:grouped[r["race_id"]].append(r)
            stats["decrypted_files"]+=1
            for rid,rs in grouped.items():
                if not ID.fullmatch(rid):stats["invalid_odds_id"]+=1;continue
                seen.add(rid);odds_seen.add(rid);v=book(rs)
                if v is None:invalid.add(rid);continue
                n,prices=v;payload=stable(prices);h=digest(payload.encode())
                old=db.execute("SELECT day,hash FROM book WHERE rid=?",(rid,)).fetchone()
                if old and old!=(day,h):odds_bad.add(rid);continue
                if not old:db.execute("INSERT INTO book VALUES(?,?,?,?,?)",(rid,day,h,payload if rid in cards and rid in finishes and rid in pays else None,str(fp.relative_to(ROOT))))
            db.commit()
        finally:plain.unlink(missing_ok=True)
    if not stats["decrypted_files"]:raise RuntimeError("no decrypted odds in year "+str(year))
    counts=Counter();ledger=tmp/f"{year}-excluded.jsonl.gz"
    writers={};month_counts=Counter();market_counts=Counter();cert=ROOT/"odds_market/vault_public_cert.pem"
    with gzip.open(ledger,"wt",encoding="utf-8") as ex:
        try:
            for rid in sorted(seen):
                reasons=set()
                if rid in bc:reasons.add("conflicting_complete_cards")
                if rid not in cards:reasons.add("no_complete_card");reasons.update(why[rid])
                if rid in bf:reasons.add("conflicting_finish")
                if rid not in finishes:reasons.add("no_complete_finish")
                if rid in bp:reasons.add("conflicting_or_invalid_payout")
                if rid not in pays or not pays[rid]:reasons.add("no_actual_payout")
                if rid in odds_bad:reasons.add("conflicting_odds")
                if rid in invalid:reasons.add("invalid_odds_source")
                row=db.execute("SELECT day,payload,source FROM book WHERE rid=?",(rid,)).fetchone()
                if not row:reasons.add("no_complete_all_offered_odds")
                if not reasons:
                    obj,csrc=cards[rid];order,fsrc=finishes[rid];n=len(obj["entries"])
                    day,payload,osrc=row
                    if day!=obj["race"]["race_date"]:reasons.add("odds_card_date_mismatch")
                    if set(order)!=set(range(1,n+1)) or len(order)!=n:reasons.add("finish_entry_mismatch")
                    if rid in podium and tuple(order[:3])!=podium[rid]:reasons.add("verified_podium_mismatch")
                    prices=json.loads(payload)
                    exp=expected(n)
                    if set(prices)!=set(exp) or any(set(prices[m])!={"-".join(map(str,k)) for k in v} for m,v in exp.items()):reasons.add("odds_entry_mismatch")
                    if set(pays[rid])!=expected_payouts(order,n):reasons.add("actual_payout_combination_or_market_mismatch")
                if reasons:
                    counts.update(reasons);ex.write(stable({"race_id":rid,"reasons":sorted(reasons)})+"\n");continue
                month=day[:7];month_counts[month]+=1
                if month not in writers:writers[month]=gzip.open(tmp/f"{month}.jsonl.gz","wt",encoding="utf-8")
                record={"race_id":rid,"features":obj,"final_odds":prices,"labels":{"finish_order":order,"payout_yen":{m:{"-".join(map(str,k)):amt for (mm,k),amt in pays[rid].items() if mm==m} for m in prices}},"source":{"card":csrc,"finish":fsrc,"payout":sorted(ps[rid]),"odds":osrc},"price_phase":"final"}
                writers[month].write(stable(record)+"\n");market_counts.update(prices.keys())
        finally:
            for f in writers.values():f.close()
    files=[]
    for month,n in sorted(month_counts.items()):
        p=tmp/f"{month}.jsonl.gz";target=OUT/(p.name+".p7m")
        seal(p,target,cert);files.append({"file":target.name,"races":n,"sha256":digest(target.read_bytes())});p.unlink()
    target=OUT/(ledger.name+".p7m");seal(ledger,target,cert);ledger.unlink()
    db.close()
    report={"year":year,"source_bundles":dict(srcstats),"union_unique_race_ids":len(seen),"complete_card":len(cards),"complete_finish":len(finishes),"payout_any":sum(bool(v) for v in pays.values()),"odds_unique_decrypted":len(odds_seen),"complete_all_offered_markets":sum(month_counts.values()),"excluded":len(seen)-sum(month_counts.values()),"exclusion_reasons_nonexclusive":dict(counts),"market_counts":dict(market_counts),"months":dict(month_counts),"odds_file_audit":dict(stats),"files":files,"excluded_ledger":{"file":target.name,"sha256":digest(target.read_bytes())}}
    assert report["complete_all_offered_markets"]+report["excluded"]==len(seen)
    (OUT/f"report-{year}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("INVENTORY_YEAR",json.dumps(report,ensure_ascii=False),flush=True)
def main():
    year=int(sys.argv[1])
    secret=os.environ.pop("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM","")
    if not secret:raise RuntimeError("archive key unavailable; no complete dataset claimed")
    with tempfile.TemporaryDirectory(prefix="complete-keirin-") as d:
        tmp=Path(d);k=tmp/"key.pem"
        fd=os.open(k,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f:f.write(secret.replace("\r\n","\n"))
        secret=""
        run_year(year,tmp,k)
if __name__=="__main__":main()
