"""Full race research record pilot. No model/site writes. Raw data stays encrypted."""
import csv,gzip,hashlib,itertools,json,math,os,re,subprocess,tempfile,time,unicodedata
from pathlib import Path
from datetime import date,datetime,timezone
from collections import defaultdict
from bs4 import BeautifulSoup
import requests
from odds_market import collect_all_odds as odds
from keirin_market_analysis import s_yosen_2025 as card, line_formation_2025 as line, results_payouts_2025 as result

DAY=date(2026,10,1)
IDS=("1220260930020003","4720261001010001")
MARKETS={"3rentan":"trifecta","3renpuku":"trio","2shatan":"exacta","2shafuku":"quinella","wide":"wide","2wakutan":"frame_exacta","2wakufuku":"frame_quinella"}
STATS=("age","term","class","style","gear","score","s_count","b_count","nige_count","makuri_count","sashi_count","mark_count","first_count","second_count","third_count","outside_count","win_rate","top2_rate","top3_rate")
def get(s,url):
    time.sleep(2)
    r=s.get(url,timeout=35)
    r.raise_for_status()
    return r.text
def norm(t):return unicodedata.normalize("NFKC",str(t or "")).strip()
def collect(s,rid,url,day,grade):
    html=get(s,url)
    soup=BeautifulSoup(html,"lxml")
    title=card.normalize_text(soup.title.get_text(" ",strip=True) if soup.title else "")
    mt=re.search(r"レース詳細\s*\|\s*.+?\s+\d+R\s+(.+?)\s*\|",title)
    typ=mt.group(1).strip() if mt else odds.race_type_from_page(soup)
    if odds.GIRLS_RX.search(typ):raise odds.ExcludedRace("girls")
    ref=card.RaceRef(discovered_on=str(day),race_no=int(rid[-2:]),url=url)
    old=card.TARGET_RACE_TYPE
    try:
        card.TARGET_RACE_TYPE=typ
        race,entries=card.extract_entries(html,ref,require_target_label=False)
    finally:card.TARGET_RACE_TYPE=old
    if race["race_id"]!=rid or race["race_date"]!=str(day):raise ValueError("card race ID/date mismatch")
    cars={int(e["car_no"]) for e in entries}
    if any(norm(e.get("class")).upper().startswith("L") for e in entries):raise odds.ExcludedRace("girls")
    if len(cars)!=len(entries) or not 5<=len(cars)<=9:raise ValueError("entry count")
    race.update(meeting_day=int(rid[10:12]),meeting_grade=grade,meeting_grade_status="published" if grade else "unknown")
    # Use only an explicit rider link ID. Name/term/prefecture is NOT a verified ID.
    _,trs=card.pick_base_racecard_table(soup)
    by_car={int(e["car_no"]):e for e in entries}
    for tr in trs:
        num=tr.select_one("td.num")
        match=re.search("[1-9]",num.get_text(" ",strip=True)) if num else None
        if not match:continue
        car_no=int(match.group())
        ids=set()
        for a in tr.select("td.rider a[href]"):
            match=re.search(r"/(?:rider|player)(?:detail|profile)?/(\d{4,8})(?:/|$|\?)",a["href"],re.I)
            if match:ids.add(match.group(1))
        by_car[car_no]["source_rider_id"]=next(iter(ids)) if len(ids)==1 else None
        by_car[car_no]["rider_id_status"]="source_link" if len(ids)==1 else "unverified"
    formation=line.parse_line_formation_html(html)
    if formation["status"]!="published" or set(formation["riders"])!=cars:raise ValueError("line unavailable or mismatched")
    for e in entries:e.update(formation["riders"][int(e["car_no"])])
    raw=odds.parse_all(html,rid)
    market=defaultdict(list)
    for row in raw:
        rec=dict(zip(odds.FIELDS,row))
        if rec["race_id"]!=rid:raise ValueError("odds identity")
        market[rec["bet_type"]].append({"selection":rec["selection"],"odds_min":rec["odds_min"],"odds_max":rec["odds_max"],"source_time_jst":rec["odds_time_jst"]})
    exp=odds.expected(len(cars))
    if set(market)!=set(exp):raise ValueError("market coverage")
    for k,values in market.items():
        actual={tuple(map(int,v["selection"].split("-"))) for v in values}
        if actual!=exp[k] or len(values)!=len(actual):raise ValueError("market combinations "+k)
        if k not in ("2wakutan","2wakufuku") and not all(set(t)<=cars for t in actual):raise ValueError("market car mismatch")
        for v in values:
            lo,hi=float(v["odds_min"]),float(v["odds_max"])
            if not (math.isfinite(lo) and math.isfinite(hi) and 1<=lo<=hi):raise ValueError("bad odds")
    result_url=result.result_url(url)
    finishes,payouts=result.parse_result_page(get(s,result_url))
    if {int(r["car_no"]) for r in finishes}!=cars or len(finishes)!=len(cars):raise ValueError("finish set mismatch")
    if {r["bet_code"] for r in payouts}!=set(MARKETS.values()):raise ValueError("payout coverage")
    for k,v in MARKETS.items():
        rows=[r for r in payouts if r["bet_code"]==v]
        if k in exp and not all(r["status"]=="paid" and int(r["payout_yen"])>0 for r in rows):
            raise ValueError("unverified offered payout "+k)
        if k not in exp and not all(r["status"]=="not_offered" for r in rows):raise ValueError("unoffered payout mismatch "+k)
    # Record all payout rows; a dead heat may produce multiple winning combinations.
    for k,v in MARKETS.items():
        if k not in exp:continue
        actual={tuple(map(int,x["selection"].split("-"))) for x in market[k]}
        for p in payouts:
            if p["bet_code"]!=v:continue
            nums=tuple(map(int,re.findall("[1-9]",norm(p["combination"]))))
            if k in ("3renpuku","2shafuku","wide","2wakufuku"):nums=tuple(sorted(nums))
            if nums not in actual:raise ValueError("paid selection missing in market "+k)
    missing={f:sum(e.get(f) in ("",None) for e in entries) for f in STATS}
    return {"schema":"haruq_full_race_v1","race_id":rid,"race":race,"entries":entries,"line":formation,
            "odds":{"phase":"final","pre_race_snapshot_verified":False,"markets":{k:{"status":"offered","quotes":market[k]} if k in exp else {"status":"not_offered","quotes":[]} for k in MARKETS}},
            "results":{"source_url":result_url,"finish_rows":finishes,"payout_rows":payouts},
            "history":{"status":"not_joined"},"quality":{"missing_entry_fields":missing,
            "verified_rider_ids":sum(e.get("source_rider_id") is not None for e in entries),
            "historical_card_asof_verified":False,"line_source_asof_verified":False}}
def main():
    out=Path("pilot-output");out.mkdir(exist_ok=True)
    s=requests.Session();s.headers["User-Agent"]="Keirin-Research-Odds-Collector/1.0"
    urls=odds.discover(s,DAY,2)
    records=[];errors=[]
    for rid in IDS:
        try:
            rec=collect(s,rid,urls[rid],DAY,"") # Grade unknown unless independently parsed; do not infer.
            records.append(rec)
            print("validated",rid,"entries",len(rec["entries"]),"market counts",{k:len(v["quotes"]) for k,v in rec["odds"]["markets"].items()},"result rows",len(rec["results"]["finish_rows"]),flush=True)
        except Exception as e:
            errors.append({"race_id":rid,"type":type(e).__name__,"error":str(e)[:250]})
            print("unresolved",rid,type(e).__name__,str(e)[:250],flush=True)
            if isinstance(e,requests.HTTPError) and e.response is not None and e.response.status_code in (403,429):break
    audit={"scope":str(DAY),"requested":list(IDS),"validated":[{"race_id":r["race_id"],"entries":len(r["entries"]),"line_status":r["line"]["status"],"market_counts":{k:len(v["quotes"]) for k,v in r["odds"]["markets"].items()},"result_rows":len(r["results"]["finish_rows"]),"payout_rows":len(r["results"]["payout_rows"]),"quality":r["quality"],"grade_status":r["race"]["meeting_grade_status"]} for r in records],"errors":errors}
    if records:
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"sample.jsonl.gz"
            with gzip.open(p,"wt",encoding="utf-8") as f:
                for r in records:f.write(json.dumps(r,ensure_ascii=False)+"\n")
            dest=out/"full-race-sample.jsonl.gz.p7m"
            subprocess.run(["openssl","cms","-encrypt","-binary","-aes-256-gcm","-in",str(p),"-outform","DER","-out",str(dest),"odds_market/vault_public_cert.pem"],check=True)
            audit["plaintext_sha256"]=hashlib.sha256(p.read_bytes()).hexdigest()
            audit["ciphertext_sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
    (out/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(audit,ensure_ascii=False),flush=True)
    if len(records)!=len(IDS):raise SystemExit("pilot incomplete; inspect audit")
if __name__=="__main__":main()
