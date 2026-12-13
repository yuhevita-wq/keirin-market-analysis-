#!/usr/bin/env python3
"""Raw data preparation only; no previous prediction or selection model."""
import csv, gzip, io, json, math, re, unicodedata, zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss
from scipy.stats import norm as normal

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data"
OUT=ROOT/"results/first_place_market_v2"
OUT.mkdir(parents=True,exist_ok=True)
RAW=("score","win_rate","quinella_rate","trio_rate","b_count","s_count","h_count",
     "nige_count","makuri_count","sashi_count","mark_count","first_count","second_count","third_count","out_count")
COVERAGES=(1,.5,.3,.2,.1,.05,.03,.01)
CUTS=("2025-04-01","2026-01-01","2026-04-01","2026-07-01","2026-11-01")
def norm(v): return unicodedata.normalize("NFKC",str(v or "")).strip()
def num(v):
    try:
        x=float(norm(v).replace("%",""))
        return x if math.isfinite(x) else np.nan
    except (ValueError,TypeError): return np.nan
def identity(r):
    return "|".join((norm(r.get("player_name")).replace(" ",""),norm(r.get("prefecture")).replace(" ",""),norm(r.get("term"))))
def rows(p):
    with (gzip.open(p,"rt",encoding="utf-8-sig") if p.suffix==".gz" else p.open(encoding="utf-8-sig")) as f:
        yield from csv.DictReader(f)
def stage(r):
    s=norm(r["race_type"])
    if "特選" in s and "初日" in s: return "initial_special"
    if "決勝" in s and "準" not in s:return "final"
    if "準決" in s:return "semi"
    if "予選" in s:return "qualifier"
    if "選抜" in s:return "selection"
    if "一般" in s:return "general"
    if "特選" in s:return "special"
    return "other"
def cls(r):
    s=norm(r["class"])
    if "A3" in s or "A級3" in s:return "A3"
    if "A" in s:return "A12"
    if "S" in s:return "S"
    return "other"
def grade(r):
    s=norm(r["meeting_grade"]).upper()
    return s if s in ("F1","F2","G1","G2","G3","GP") else "other"
def mean(xs):
    xs=[float(x) for x in xs if np.isfinite(x)]
    return float(np.mean(xs)) if xs else np.nan
def maximum(xs):
    xs=[float(x) for x in xs if np.isfinite(x)]
    return max(xs) if xs else np.nan
def load():
    rr={}
    folder=DATA/"rider_condition_2025_202610_full"
    for y in (2025,2026):
        for r in rows(folder/f"rider_races_{y}.csv.gz"):
            key=(r["race_id"],r["car_no"])
            if key in rr:raise ValueError("duplicate consolidated entry "+str(key))
            rr[key]=r
    audit=Counter()
    paths=[]
    for pattern in ("2025/s_class_f1_all_parts/*/entries.csv","2025/s_class_yosen/entries.csv",
        "2026_h1/*/entries.csv","2026_future_block1/*/entries.csv","a_class_12/202[56]*/entries.csv",
        "a3_challenge/202[56]*/entries.csv","rider_condition_2026_backfill/*/entries.csv",
        "rider_condition_gap_2026/*/entries.csv"):
        paths+=sorted(DATA.glob(pattern))
    raw={}
    bad=set()
    def ingest(it):
        for e in it:
            key=(norm(e.get("race_id")),norm(e.get("car_no")))
            if key not in rr:continue
            r=rr[key]
            if identity(e)!=r["provisional_player_key"] or norm(e.get("race_date"))!=r["race_date"]:
                audit["raw_identity_or_date_mismatch"]+=1
                continue
            vals={k:num(e.get(k)) for k in RAW}
            vals["line_id"]=norm(e.get("line_id"))
            # never use result columns, payout or odds
            if key in raw:
                old=raw[key]
                conflict=any(np.isfinite(old[k]) and np.isfinite(vals[k]) and abs(old[k]-vals[k])>1e-6 for k in RAW)
                conflict|=bool(old["line_id"] and vals["line_id"] and old["line_id"]!=vals["line_id"])
                if conflict:
                    bad.add(key);continue
                for k in RAW:
                    if not np.isfinite(old[k]):old[k]=vals[k]
                if not old["line_id"]:old["line_id"]=vals["line_id"]
            else:raw[key]=vals
    for p in paths:ingest(rows(p))
    archives=[]
    for pat in ("grade_races/g1g2/*2025*.zip","grade_races/g1g2/*2026*.zip","grade_races/g3/2025/*.zip","grade_races/g3/2026_h1/*.zip","grade_races/g3/2026*/*.zip"):
        archives+=list(DATA.glob(pat))
    for p in sorted(set(archives)):
        with zipfile.ZipFile(p) as z:
            for name in z.namelist():
                if name.rsplit("/",1)[-1]=="entries.csv":
                    with z.open(name) as b,io.TextIOWrapper(b,encoding="utf-8-sig") as f:ingest(csv.DictReader(f))
    groups=defaultdict(list)
    for key,r in rr.items():
        extra=raw.get(key,{}) if key not in bad else {}
        r.update({k:extra.get(k,np.nan) for k in RAW})
        r["line_id"]=extra.get("line_id","")
        r["key"]=r["provisional_player_key"]
        r["win"]=int(norm(r["finish_position"])=="1")
        r["finish"]=num(r["finish_position"])
        r["stage"]=stage(r);r["grade"]=grade(r);r["cls"]=cls(r)
        groups[key[0]].append(r)
    audit["raw_entries_matched"]=len(raw);audit["raw_entries_conflicting"]=len(bad)
    audit["source_csv_files"]=len(paths);audit["source_zip_files"]=len(set(archives))
    audit["input_races"]=len(groups)
    days=defaultdict(list)
    for rid,rs in groups.items():
        if len(rs)<4 or len(rs)>9: audit["invalid_field_size"]+=1;continue
        if any(r["result_status"]!="full_result" for r in rs):audit["nonstarter_or_unverified_race"]+=1;continue
        if len({r["race_date"] for r in rs})!=1 or len({r["key"] for r in rs})!=len(rs) or any(not r["key"] for r in rs):
            audit["invalid_identity_or_date"]+=1;continue
        if sum(r["win"] for r in rs)!=1:audit["no_unique_winner"]+=1;continue
        rs.sort(key=lambda r:int(r["car_no"]))
        days[rs[0]["race_date"]].append(rs)
        audit["eligible_races"]+=1
        if all(np.isfinite(r["score"]) for r in rs):audit["complete_score_races"]+=1
        if all(r["line_id"] and norm(r["line_position"]) for r in rs):audit["complete_line_races"]+=1
    return days,audit

def features(days):
    # Historical counts, context-specific rates, direct encounters, recent starts.
    stats=defaultdict(lambda:[0,0])
    recent=defaultdict(lambda:deque(maxlen=30))
    pair=defaultdict(lambda:[0,0])
    records=[]
    for day, races in sorted(days.items()):
        for rs in races:
            n=len(rs); prior=1/n
            base=[]
            for r in rs:
                k=r["key"];f={}
                f["ctx_n"]=n;f["ctx_day"]=num(r["meeting_day_no"])
                for v in ("qualifier","semi","final","selection","general","initial_special","special","other"):
                    f["ctx_stage_"+v]=int(r["stage"]==v)
                for v in ("F1","F2","G1","G2","G3","GP","other"):f["ctx_grade_"+v]=int(r["grade"]==v)
                for v in ("S","A12","A3","other"):f["ctx_class_"+v]=int(r["cls"]==v)
                for v in ("逃","両","追"):f["ctx_style_"+v]=int(norm(r["style"])==v)
                f["individual_term"]=num(r["term"])
                for col in RAW:f["individual_"+col]=r[col]
                contexts={"overall":(k,),"class":(k,r["cls"]),"stage":(k,r["stage"]),
                     "track":(k,r["track"]),"grade":(k,r["grade"]),"role":(k,norm(r["line_role"])),
                     "stage_class":(k,r["stage"],r["cls"]),"field":(k,n),
                     "track_stage":(k,r["track"],r["stage"]),"meeting_day":(k,norm(r["meeting_day_no"])),
                     "position_size":(k,norm(r["line_position"]),norm(r["line_size"]))}
                for label,key in contexts.items():
                    cnt,w=stats[(label,*key)]
                    f["history_"+label+"_rate"]=(w+8*prior)/(cnt+8)
                    f["history_"+label+"_n"]=math.log1p(cnt)
                for window in (5,10,20,30):
                    prev=list(recent[k])[-window:]
                    f[f"recent_{window}_win"]=(sum(prev)+4*prior)/(len(prev)+4)
                    f[f"recent_{window}_n"]=len(prev)
                opp=[q for q in rs if q is not r]; pp=[]; counts=[]
                for q in opp:
                    cnt,w=pair[(k,q["key"])]
                    pp.append((w+3)/(cnt+6));counts.append(cnt)
                f["match_pair_mean"]=mean(pp);f["match_pair_min"]=min(pp)
                f["match_pair_seen"]=sum(c>0 for c in counts);f["match_pair_n"]=math.log1p(sum(counts))
                f["line_pos"]=num(r["line_position"]);f["line_size"]=num(r["line_size"])
                f["line_known"]=int(bool(r["line_id"]))
                base.append(f)
            # No synthetic line assignment. A missing ID is missing, not a solo.
            for i,r in enumerate(rs):
                f=base[i];others=[j for j in range(n) if j!=i]
                ally=[j for j in others if r["line_id"] and rs[j]["line_id"]==r["line_id"]]
                rival=[j for j in others if r["line_id"] and rs[j]["line_id"] and rs[j]["line_id"]!=r["line_id"]]
                leader=[j for j in ally if num(rs[j]["line_position"])==1]
                for field in ("individual_score","individual_win_rate","individual_b_count","individual_nige_count",
                              "individual_makuri_count","individual_sashi_count","history_overall_rate",
                              "history_class_rate","history_stage_rate","recent_10_win"):
                    v=f[field];opp=[base[j][field] for j in others]
                    f["relative_"+field+"_mean_gap"]=v-mean(opp)
                    f["relative_"+field+"_best_gap"]=v-maximum(opp)
                    f["relative_"+field+"_rank"]=sum(x>v for x in opp if np.isfinite(x))+1 if np.isfinite(v) else np.nan
                    f["line_"+field+"_ally_mean"]=mean([base[j][field] for j in ally])
                    f["line_"+field+"_leader"]=mean([base[j][field] for j in leader])
                    f["line_"+field+"_rival_max"]=maximum([base[j][field] for j in rival])
                f["line_opposing_groups"]=len({rs[j]["line_id"] for j in rival}) if r["line_id"] else np.nan
                f["line_rival_attackers"]=sum(rs[j]["b_count"]>0 and num(rs[j]["line_position"])==1 for j in rival) if rival else np.nan
                if day>=CUTS[0]:
                    records.append({"race_id":r["race_id"],"date":day,"car":int(r["car_no"]),
                         "name":r["player_name"],"grade":r["grade"],"stage":r["stage"],"cls":r["cls"],
                         "y":r["win"],**f})
        # Strict day barrier: no result of this day enters any feature of this day.
        for rs in races:
            for r in rs:
                k=r["key"];w=r["win"]
                contexts={"overall":(k,),"class":(k,r["cls"]),"stage":(k,r["stage"]),
                     "track":(k,r["track"]),"grade":(k,r["grade"]),"role":(k,norm(r["line_role"])),
                     "stage_class":(k,r["stage"],r["cls"]),"field":(k,len(rs)),
                     "track_stage":(k,r["track"],r["stage"]),"meeting_day":(k,norm(r["meeting_day_no"])),
                     "position_size":(k,norm(r["line_position"]),norm(r["line_size"]))}
                for label,key in contexts.items():
                    st=stats[(label,*key)];st[0]+=1;st[1]+=w
                recent[k].append(w)
                for q in rs:
                    if q is r or not np.isfinite(r["finish"]) or not np.isfinite(q["finish"]) or r["finish"]==q["finish"]:continue
                    st=pair[(k,q["key"])];st[0]+=1;st[1]+=int(r["finish"]<q["finish"])
        if day.endswith("-01"):print("features",day,"rows",len(records),flush=True)
    return pd.DataFrame.from_records(records).sort_values(["date","race_id","car"]).reset_index(drop=True)
