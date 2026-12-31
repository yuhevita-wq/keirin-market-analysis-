"""Daily readable ATLAS, independent of CORE. Japan-calendar completed days only."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import unicodedata

JST = timezone(timedelta(hours=9))
START = date(2026, 12, 1)
ROOT = Path("data/haruq_atlas/readable")
KEYS = {"races": ["race_id", "race_date"],
        "entries": ["race_id", "car_no"],
        "results": ["race_id", "car_no", "finish_position"],
        "payouts": ["race_id"]}
FILES = [k + ".csv.gz" for k in KEYS]


def folder(root, day):
    return root / day.strftime("%Y-%m") / day.isoformat()


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_summary(p):
    try:
        return json.loads((p / "summary.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def complete(root, day):
    p = folder(root, day)
    s = load_summary(p)
    return (s.get("date") == day.isoformat() and s.get("complete") is True
            and set(s.get("sha256", {})) == set(FILES)
            and all((p / f).is_file() and digest(p / f) == s["sha256"][f] for f in FILES))


def days_between(a, b):
    for i in range((b - a).days + 1):
        yield a + timedelta(days=i)


def plan(root, start, end, limit):
    # Always get the newest completed day first, then the oldest backlog.
    pending = [d for d in days_between(start, end) if not complete(root, d)]
    if pending and pending[-1] == end:
        pending = [pending[-1]] + pending[:-1]
    return pending[:limit]


def read_tables(p):
    tables = {}
    for k in KEYS:
        f = p / (k + ".csv.gz")
        if f.exists():
            with gzip.open(f, "rt", encoding="utf-8", newline="") as stream:
                tables[k] = list(csv.DictReader(stream))
        else:
            tables[k] = []
    return tables


def name(s):
    return "".join(unicodedata.normalize("NFKC", str(s or "")).split())


def string_rows(rows):
    return [{k: "" if v is None else str(v) for k, v in x.items()} for x in rows]


def verify(tables, day):
    """Exact date, race ID, roster and rider identities; no duplicate rider keys."""
    races = tables["races"]
    ids = [r["race_id"] for r in races]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate race_id")
    expected = set(ids)
    roster = {}
    for t in ["entries", "results"]:
        by = defaultdict(dict)
        for row in tables[t]:
            rid = row["race_id"]
            car = int(row["car_no"])
            if rid not in expected or row.get("race_date") != str(day):
                raise ValueError(f"{t}: orphan or wrong date {rid}")
            if car in by[rid]:
                raise ValueError(f"{t}: duplicate {rid}/{car}")
            by[rid][car] = row
        if set(by) != expected:
            raise ValueError(f"{t}: missing race rows")
        roster[t] = by
    supported = 0
    for r in races:
        rid = r["race_id"]
        if not re.fullmatch(r"\d{16}", rid) or r["race_date"] != str(day):
            raise ValueError("wrong race id/date")
        first_day = date.fromisoformat(rid[2:6]+"-"+rid[6:8]+"-"+rid[8:10])
        if first_day + timedelta(days=int(rid[10:12])-1) != day:
            raise ValueError("encoded race date mismatch")
        a, b = roster["entries"][rid], roster["results"][rid]
        if set(a) != set(b) or len(a) != int(r["entry_count"]) or not 5 <= len(a) <= 9:
            raise ValueError(f"roster mismatch {rid}")
        for c in a:
            na, nb = name(a[c].get("player_name")), name(b[c].get("player_name"))
            if not na or not nb or na != nb:
                raise ValueError(f"rider identity mismatch {rid}/{c}")
        ranks = Counter(str(row.get("finish_position", "")) for row in b.values())
        supported += all(ranks[str(k)] == 1 for k in (1, 2, 3))
    for p in tables["payouts"]:
        if p["race_id"] not in expected or p.get("race_date") != str(day):
            raise ValueError("orphan payout or wrong date")
    return supported


def write_table(p, k, rows):
    fields = list(dict.fromkeys(KEYS[k] + sorted({a for r in rows for a in r})))
    # deterministic gzip: no changes for identical rows on retry
    raw = io.StringIO(newline="")
    w = csv.DictWriter(raw, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    data = gzip.compress(raw.getvalue().encode("utf-8"), mtime=0)
    f = p / (k + ".csv.gz")
    if not f.exists() or f.read_bytes() != data:
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(f)


def collect_day(root, day):
    # Only collection needs third-party parser dependencies. Planning, verification
    # and coverage are usable offline.
    import requests
    import collect_november_readable as old
    p = folder(root, day)
    if complete(root, day):
        return 0
    p.mkdir(parents=True, exist_ok=True)
    previous = load_summary(p)
    tables = read_tables(p)
    verify(tables, day)
    saved = {r["race_id"] for r in tables["races"]}
    excluded = set(previous.get("girls_ids", []))
    known = set(previous.get("discovered_ids", [])) | saved | excluded | set(previous.get("missing_ids", []))
    urls = {}
    failures = {}
    blocked = False
    discovered_ok = False

    def block(exc):
        return (isinstance(exc, requests.HTTPError) and exc.response is not None
                and exc.response.status_code in (403, 429))

    s = old.Session()
    s.headers.update({"User-Agent": old.card.USER_AGENT})
    try:
        urls = old.odds.discover(s, day, 2)
        grades = old.grade_parser.discover_meeting_grades_from_daily_html(s.last_response.text)
        discovered_ok = True
        known |= set(urls)
        for rid, url in sorted(urls.items()):
            if rid in saved or rid in excluded:
                continue
            try:
                race, entries, finishes, payouts = old.collect(s, day, rid, url, grades)
                payload = dict(zip(KEYS, map(string_rows, ([race], entries, finishes, payouts))))
                verify(payload, day)
                for k in KEYS:
                    tables[k].extend(payload[k])
                saved.add(rid)
            except old.odds.ExcludedRace:
                excluded.add(rid)
            except Exception as exc:
                failures[rid] = f"{type(exc).__name__}: {exc}"
                if block(exc):
                    blocked = True
                    break
            print(day, rid, "saved", len(saved), "excluded", len(excluded), "errors", len(failures), flush=True)
    except Exception as exc:
        failures["discovery"] = f"{type(exc).__name__}: {exc}"
        blocked = block(exc)
    finally:
        s.close()
    training_races = verify(tables, day)
    missing = sorted(known - saved - excluded)
    disappeared = sorted(known - set(urls)) if discovered_ok else []
    # Never declare a smaller calendar complete after a prior larger discovery.
    ok = discovered_ok and bool(urls) and not failures and not missing and not disappeared
    ok &= set(urls) == saved | excluded and not (saved & excluded)
    for k in KEYS:
        write_table(p, k, tables[k])
    s = dict(date=str(day), discovered=len(known), discovered_ids=sorted(known),
             saved_races=len(saved), saved_ids=sorted(saved), girls_ids=sorted(excluded),
             entries=len(tables["entries"]), results=len(tables["results"]),
             payouts=len(tables["payouts"]), published_lines=sum(r.get("line_status") == "published" for r in tables["races"]),
             training_podium_races=training_races, missing_ids=missing, disappeared_ids=disappeared,
             failures=failures, blocked=blocked, complete=bool(ok),
             sha256={f: digest(p / f) for f in FILES},
             snapshot_note="Post-race public card capture; pre-start capture not certified. Final odds not included.")
    atomic_json(p / "summary.json", s)
    print(json.dumps({k: s[k] for k in ("date", "discovered", "saved_races", "training_podium_races", "complete", "blocked")}), flush=True)
    return 42 if blocked else (0 if ok else 3)


def coverage(root, end):
    rows = []
    seen = set()
    for d in days_between(START, end):
        p = folder(root, d)
        s = load_summary(p)
        ids = set(s.get("saved_ids", []))
        if seen & ids:
            raise ValueError("cross-day duplicate race_id: " + str(sorted(seen & ids)[:5]))
        seen |= ids
        rows.append(dict(date=str(d), complete=complete(root, d), saved_races=len(ids),
                         discovered=s.get("discovered", 0), entries=s.get("entries", 0),
                         results=s.get("results", 0), payouts=s.get("payouts", 0),
                         published_lines=s.get("published_lines", 0),
                         training_podium_races=s.get("training_podium_races", 0),
                         girls_excluded=len(s.get("girls_ids", [])), missing_ids=s.get("missing_ids", []),
                         blocked=s.get("blocked", False), status="collected" if s else "not_started"))
    done = [x["date"] for x in rows if x["complete"]]
    gaps = [x["date"] for x in rows if not x["complete"]]
    contiguous = None
    for row in rows:
        if not row["complete"]:
            break
        contiguous = row["date"]
    counts = {k:sum(x[k] for x in rows) for k in ("saved_races","entries","results","payouts","published_lines","training_podium_races","girls_excluded")}
    atomic_json(root / "daily-index.json", dict(start=str(START), target_through=str(end),
                complete_days=len(done), expected_days=len(rows), latest_complete=max(done, default=None),
                contiguous_through=contiguous, incomplete_dates=gaps, totals=counts, days=rows))
    months = defaultdict(list)
    for row in rows:
        months[row["date"][:7]].append(row)
    for month, md in months.items():
        atomic_json(root / month / "coverage.json", dict(month=month, days=md, days_expected=len(md),
                    complete_days=sum(x["complete"] for x in md),
                    incomplete_dates=[x["date"] for x in md if not x["complete"]],
                    **{k:sum(x[k] for x in md) for k in counts}))
    print("ATLAS coverage:", len(done), "/", len(rows), "complete; races", counts["saved_races"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["plan", "collect", "coverage"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--start", type=date.fromisoformat, default=START)
    ap.add_argument("--end", type=date.fromisoformat)
    ap.add_argument("--day", type=date.fromisoformat)
    ap.add_argument("--limit", type=int, default=7)
    args = ap.parse_args()
    yesterday = datetime.now(JST).date() - timedelta(days=1)
    end = args.end or yesterday
    if not START <= args.start <= end <= yesterday or not 1 <= args.limit <= 31:
        ap.error("only completed Japan-calendar dates from 2026-12-01; limit 1..31")
    if args.command == "plan":
        for d in plan(args.root,args.start,end,args.limit):
            print(d)
    elif args.command == "coverage":
        coverage(args.root,end)
    else:
        if args.day is None or not START <= args.day <= yesterday:
            ap.error("collect requires a completed --day from 2026-12-01")
        raise SystemExit(collect_day(args.root,args.day))


if __name__ == "__main__":
    main()
