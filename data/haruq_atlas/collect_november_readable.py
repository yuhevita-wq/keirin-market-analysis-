"""Collect independently readable public ATLAS race cards, line forecasts and results.
No access to encrypted archives, private keys or final-odds books is required.
"""
import argparse
import csv
import gzip
import json
import re
import time
import unicodedata
from datetime import date
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from odds_market import collect_all_odds as odds
from keirin_market_analysis import s_yosen_2025 as card
from keirin_market_analysis import line_formation_2025 as line
from keirin_market_analysis import results_payouts_2025 as result
from keirin_market_analysis import a3_challenge as grade_parser

def norm(x):
    return unicodedata.normalize("NFKC", str(x or "")).strip()

class Session(requests.Session):
    def get(self, *args, **kwargs):
        response = super().get(*args, **kwargs)
        self.last_response = response
        return response

def get(s, url):
    time.sleep(2)
    r = s.get(url, timeout=35)
    r.raise_for_status()
    return r.text

def collect(s, day, rid, url, grades):
    html = get(s, url)
    soup = BeautifulSoup(html, "lxml")
    title = card.normalize_text(soup.title.get_text(" ", strip=True) if soup.title else "")
    m = re.search(r"レース詳細\s*\|\s*.+?\s+\d+R\s+(.+?)\s*\|", title)
    typ = m.group(1).strip() if m else odds.race_type_from_page(soup)
    if odds.GIRLS_RX.search(typ):
        raise odds.ExcludedRace("girls")
    ref = card.RaceRef(discovered_on=str(day), race_no=int(rid[-2:]), url=url)
    old = card.TARGET_RACE_TYPE
    try:
        card.TARGET_RACE_TYPE = typ
        race, entries = card.extract_entries(html, ref, require_target_label=False)
    finally:
        card.TARGET_RACE_TYPE = old
    if race["race_id"] != rid or race["race_date"] != str(day):
        raise ValueError("race id/date mismatch")
    if any(norm(e.get("class")).upper().startswith("L") for e in entries):
        raise odds.ExcludedRace("girls")
    if not all(re.match(r"^[AS]", norm(e.get("class")).upper()) for e in entries):
        raise ValueError("unverified rider class")
    cars = {int(e["car_no"]) for e in entries}
    if len(cars) != len(entries) or not 5 <= len(cars) <= 9:
        raise ValueError("entry count mismatch")
    grade = grades.get(grade_parser.normalize_track_name(race["track"]), "")
    race.update(meeting_day=int(rid[10:12]), meeting_grade=grade,
                meeting_grade_status="published_daily_index" if grade else "unknown",
                verified_men=1, line_status="not_published")
    try:
        formation = line.parse_line_formation_html(html)
        race["line_status"] = formation["status"]
        if formation["status"] == "published":
            if set(formation["riders"]) == cars:
                race.update(predicted_line_formation=formation["formation"],
                            line_provider=formation["provider"], line_source=url)
                for e in entries:
                    e.update(formation["riders"][int(e["car_no"])])
            else:
                race["line_status"] = "roster_mismatch"
    except line.LineFormationError:
        race["line_status"] = "malformed"
    for e in entries:
        e.update(meeting_grade=grade, meeting_day=race["meeting_day"])
    result_url = result.result_url(url)
    finishes, payouts = result.parse_result_page(get(s, result_url))
    if {int(r["car_no"]) for r in finishes} != cars or len(finishes) != len(cars):
        raise ValueError("result/card roster mismatch")
    for r in finishes + payouts:
        r.update(race_id=rid, race_date=str(day), source_url=result_url)
    return race, entries, finishes, payouts

KEYS = {"races":["race_id","race_date"], "entries":["race_id","car_no"],
        "results":["race_id","car_no","finish_position"], "payouts":["race_id"]}
def read(folder, name):
    p = folder/(name+".csv.gz")
    if not p.exists():
        return []
    with gzip.open(p,"rt",encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def write(folder, name, rows):
    fields = list(dict.fromkeys(KEYS[name] + sorted({k for row in rows for k in row})))
    dest = folder/(name+".csv.gz")
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp,"wt",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)

def dayrun(day, folder):
    folder.mkdir(parents=True,exist_ok=True)
    ledger_path = folder/"summary.json"
    old = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    tables = {k:read(folder,k) for k in KEYS}
    saved = {str(r["race_id"]) for r in tables["races"]}
    excluded = set(old.get("girls_ids",[]))
    if old.get("complete") and saved == set(old.get("saved_ids",[])):
        print(day,"already complete",len(saved),flush=True)
        return True
    s = Session()
    s.headers.update({"User-Agent":card.USER_AGENT})
    failures = {}
    urls = {}
    blocked = False
    try:
        urls = odds.discover(s,day,2)
        grades = grade_parser.discover_meeting_grades_from_daily_html(s.last_response.text)
        for rid,url in sorted(urls.items()):
            if rid in saved or rid in excluded:
                continue
            try:
                race, entries, finishes, payouts = collect(s,day,rid,url,grades)
                for name,rows in zip(KEYS,([race],entries,finishes,payouts)):
                    tables[name].extend(rows)
                saved.add(rid)
            except odds.ExcludedRace:
                excluded.add(rid)
            except Exception as e:
                failures[rid] = f"{type(e).__name__}: {e}"
                if isinstance(e, requests.HTTPError) and e.response is not None and e.response.status_code in (403,429):
                    blocked = True
                    break
            print(day,rid,"saved",len(saved),"girls",len(excluded),"errors",len(failures),flush=True)
    except Exception as e:
        failures["discovery"] = f"{type(e).__name__}: {e}"
        blocked = isinstance(e,requests.HTTPError) and e.response is not None and e.response.status_code in (403,429)
    finally:
        s.close()
    for name,rows in tables.items():
        write(folder,name,rows)
    missing = sorted(set(urls)-saved-excluded)
    complete = bool(urls) and not failures and not missing and set(urls)==saved|excluded
    summary = dict(date=str(day),discovered=len(urls),saved_races=len(saved),
                   saved_ids=sorted(saved),girls_ids=sorted(excluded),
                   entries=len(tables["entries"]),results=len(tables["results"]),
                   payouts=len(tables["payouts"]),published_lines=sum(r.get("line_status")=="published" for r in tables["races"]),
                   missing_ids=missing,failures=failures,blocked=blocked,complete=complete)
    ledger_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:summary[k] for k in ("date","discovered","saved_races","published_lines","complete","blocked")}),flush=True)
    return not blocked

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--day",type=date.fromisoformat,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if (args.day.year,args.day.month)!=(2026,11):
        ap.error("November 2026 only")
    raise SystemExit(0 if dayrun(args.day,args.out) else 42)
