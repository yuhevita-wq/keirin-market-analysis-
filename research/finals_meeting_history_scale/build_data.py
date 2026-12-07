"""Combine archived finals with earlier results from the same meeting and rider."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import gzip
import io
import json
from pathlib import Path
import re
import sqlite3
from unicodedata import normalize
from zipfile import ZipFile

FIELDS = ["score","win_rate","top2_rate","top3_rate","age","term","b_count","s_count",
          "nige_count","makuri_count","sashi_count","mark_count","style","class"]
TABLES = {
    "races": ["race_id","race_date","track","meeting_grade","race_type","predicted_line_formation","source_url"],
    "entries": ["race_id","car_no","player_name","prefecture",*FIELDS],
    "results": ["race_id","car_no","player_name","finish_position","finish_text","last200","winning_method","sb"],
    "payouts": ["race_id","bet_code","status","combination","payout_yen"],
}


def norm(s):
    return normalize("NFKC",str(s or "")).strip()


def name(s):
    return "".join(norm(s).split())


def mod_car(s):
    s = norm(s)
    return s if re.fullmatch("[1-9]",s) else ""


def digits(value):
    value = norm(value).replace(",","")
    return int(value) if value.isdigit() else None


def database_rows(path, table):
    if path.suffix == ".sqlite":
        with sqlite3.connect(f"file:{path.resolve()}?mode=ro",uri=True) as db:
            cols = TABLES[table]
            known = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
            selected = ",".join(c if c in known else f"NULL AS {c}" for c in cols)
            db.row_factory = sqlite3.Row
            predicate = " WHERE bet_code='trifecta'" if table == "payouts" else ""
            yield from db.execute(f"SELECT {selected} FROM {table}{predicate}")
    else:
        with ZipFile(path) as z:
            match = [m for m in z.namelist() if Path(m).name == f"{table}.csv"]
            if len(match) != 1:
                raise ValueError(f"{path.name}: {table} has {len(match)} files")
            with z.open(match[0]) as raw:
                yield from csv.DictReader(io.TextIOWrapper(raw,encoding="utf-8-sig"))


def is_final(row):
    text = norm(row["race_type"])
    return "決勝" in text and "準" not in text and "女子" not in text and "ガールズ" not in text


def ingest(path, races, entries, results, payouts, stats):
    local = {}
    for raw in database_rows(path,"races"):
        rid = norm(raw["race_id"])
        day = norm(raw["race_date"])
        if not re.fullmatch(r"\d{16}",rid) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}",day):
            stats["invalid_race_id_or_date"] += 1
            continue
        rec = {k:norm(raw[k]) for k in TABLES["races"]}
        local[rid] = rec
        old = races.setdefault(rid,rec)
        if (old["race_date"],old["race_type"],old["meeting_grade"]) != (day,rec["race_type"],rec["meeting_grade"]):
            raise ValueError(f"conflicting schedule {rid}")
        if not old["predicted_line_formation"]:
            races[rid] = rec
    for raw in database_rows(path,"entries"):
        rid,car = norm(raw["race_id"]),mod_car(raw["car_no"])
        if rid not in local or not car:
            continue
        values = {k:norm(raw[k]) for k in TABLES["entries"]}
        old = entries[rid].setdefault(car,values)
        if name(values["player_name"])!=name(old["player_name"]):
            raise ValueError(f"conflicting entries {rid}/{car}")
    for raw in database_rows(path,"results"):
        rid,car = norm(raw["race_id"]),mod_car(raw["car_no"])
        if rid in local and car:
            values = {k:norm(raw[k]) for k in TABLES["results"]}
            old = results[rid].setdefault(car,values)
            if old != values:
                stats["duplicate_result_rows"]+=1
    for raw in database_rows(path,"payouts"):
        rid = norm(raw["race_id"])
        if rid not in local or not is_final(local[rid]) or norm(raw["bet_code"])!="trifecta" or norm(raw["status"])!="paid":
            continue
        ticket = norm(raw["combination"]).replace("－","-")
        yen = digits(raw["payout_yen"])
        if not re.fullmatch(r"[1-9]-[1-9]-[1-9]",ticket) or not yen:
            stats["invalid_paid_row"]+=1
            continue
        if payouts[rid].setdefault(ticket,yen)!=yen:
            raise ValueError(f"conflicting payout {rid}/{ticket}")
    print("SOURCE",path.name,len(local),sum(is_final(r) for r in local.values()),flush=True)


def roles_for(race, riders):
    raw = race["predicted_line_formation"]
    if not re.fullmatch(r"[1-9](?:[-/][1-9])*",raw):
        return None
    groups = [s.split("-") for s in raw.split("/")]
    all_cars = [c for line in groups for c in line]
    if len(set(all_cars))!=len(all_cars) or set(all_cars)!=riders.keys():
        return None
    return {car:(i,j,len(line)) for i,line in enumerate(groups) for j,car in enumerate(line,1)}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--sources",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    files=sorted([*args.sources.glob("*.sqlite"),*args.sources.glob("*.zip")])
    assert files, "source files missing"
    races, entries, results, payouts = {},defaultdict(dict),defaultdict(dict),defaultdict(dict)
    stats=Counter()
    for path in files:
        ingest(path,races,entries,results,payouts,stats)
    finals = [r for r in races.values() if is_final(r)]
    meet_keys={r["race_id"][:10] for r in finals}
    histories=defaultdict(list)
    for rid, finishers in results.items():
        if rid[:10] not in meet_keys or is_final(races[rid]):
            continue
        for car, result in finishers.items():
            entry = entries[rid].get(car)
            if not entry or name(entry["player_name"])!=name(result["player_name"]):
                stats["prior_result_identity_mismatch"] += 1
                continue
            ident=(rid[:10],name(entry["player_name"]),entry["term"])
            if not ident[1] or not ident[2]:
                continue
            lap=norm(result["last200"])
            histories[ident].append({"race_id":rid,"date":races[rid]["race_date"],"stage":races[rid]["race_type"],
                                     "race_number":int(rid[-2:]),"official_finish":result["finish_text"],
                                     "finish":digits(result["finish_position"]),
                                     "last_lap":float(lap) if re.fullmatch(r"\d{1,2}\.\d+",lap) else None,
                                     "method":result["winning_method"],"sb":result["sb"]})
    args.out.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    with gzip.open(args.out/"finals.jsonl.gz","wt",encoding="utf-8") as f:
        for race in sorted(finals,key=lambda r:(r["race_date"],r["race_id"])):
            rid=race["race_id"]
            field=entries[rid]
            if not 5<=len(field)<=9:
                stats["final_roster_missing"]+=1
                continue
            roles=roles_for(race,field)
            if not roles:
                stats["final_line_incomplete"]+=1
                continue
            pay=payouts[rid]
            if not pay or any(len(set(k.split("-")))!=3 or not set(k.split("-"))<=field.keys() for k in pay):
                stats["final_payout_incomplete"]+=1
                continue
            row={"date":race["race_date"],"id":rid,"track":race["track"],"type":race["race_type"],
                 "grade":race["meeting_grade"],"source":race["source_url"],"roles":roles,"payouts":pay,
                 "riders":{c:{k:e[k] for k in FIELDS} for c,e in field.items()}}
            first_day=date.fromisoformat(rid[2:10]).isoformat()
            history = {}
            for c,e in field.items():
                identity=rid[:10],name(e["player_name"]),e["term"]
                history[c] = sorted((x for x in histories[identity] if first_day<=x["date"]<row["date"]),
                                    key=lambda x:(x["date"],x["race_number"]))
            coverage=sum(bool(x) for x in history.values())
            if coverage==len(field):
                stats["finals_full_history"]+=1
            elif not coverage:
                stats["finals_no_history"]+=1
            else:
                stats["finals_partial_history"]+=1
            stats["previous_rider_starts"]+=sum(map(len,history.values()))
            row["history"]=history
            counts[(row["date"][:4],row["grade"])]+=1
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    result={"unique_source_races":len(races),"raw_finals":len(finals),"usable_finals":sum(counts.values()),
            "counts":{" ".join(k):v for k,v in sorted(counts.items())},"quality":dict(stats)}
    (args.out/"data_audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
