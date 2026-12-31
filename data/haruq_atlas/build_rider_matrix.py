"""HARUQ ATLAS v1.0: leakage-aware rider-level training export.

Usage: python data/haruq_atlas/build_rider_matrix.py --source data/2025/s_class_f1_all_parts/2025_q1 --out /tmp/atlas
Repeat --source for explicitly chosen, non-overlapping canonical folders.
"""
import argparse
from pathlib import Path
import pandas as pd

RACE = ["race_date","track","meeting_grade","race_no","race_type","entry_count","verified_men"]
CATS = ["prefecture","class","style","line_role"]
NUMS = ["age","term","gear","score","s_count","b_count","nige_count","makuri_count",
        "sashi_count","mark_count","first_count","second_count","third_count",
        "outside_count","win_rate","top2_rate","top3_rate","line_id","line_position","line_size"]
KEY = ["race_id","car_no"]

def read(folder, name):
    for path in (folder / (name+".csv"), folder / (name+".csv.gz")):
        if path.is_file():
            return pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    raise FileNotFoundError(f"{folder}: missing {name}.csv[.gz]")

def select(data, key, cols):
    if not set(key).issubset(data.columns):
        raise ValueError(f"Missing keys: {key}")
    return data.reindex(columns=key+cols)

def unique(data, key):
    # Exact duplicate records are harmless; conflicts require explicit source resolution.
    data = data.drop_duplicates()
    if data[key].isna().any().any() or data.duplicated(key).any():
        raise ValueError(f"Invalid or conflicting duplicate {key}")
    return data

def build(sources):
    races, entries, results = [], [], []
    for folder in sources:
        races.append(select(read(folder,"races"),["race_id"],RACE))
        entries.append(select(read(folder,"entries"),KEY,CATS+NUMS))
        results.append(select(read(folder,"results"),KEY,["finish_position"]))
    races=unique(pd.concat(races,ignore_index=True),["race_id"])
    entries=unique(pd.concat(entries,ignore_index=True),KEY)
    results=unique(pd.concat(results,ignore_index=True),KEY)
    for df in (entries,results):
        df["car_no"]=pd.to_numeric(df["car_no"],errors="raise").astype(int)
        if df.duplicated(KEY).any(): raise ValueError("Duplicate normalized car_no")
    results["finish_position"]=pd.to_numeric(results["finish_position"],errors="coerce")
    race_counts=entries.groupby("race_id").size()
    result_keys=entries[KEY].merge(results[KEY],on=KEY,how="outer",indicator=True)
    exact_rosters=set(result_keys.groupby("race_id")["_merge"].apply(lambda x:(x=="both").all()).loc[lambda x:x].index)
    podium_counts=results[results.finish_position.isin([1,2,3])].groupby(["race_id","finish_position"]).size().unstack(fill_value=0).reindex(columns=[1,2,3],fill_value=0)
    standard=set(podium_counts.index[(podium_counts==1).all(axis=1)])
    races["entry_count"]=pd.to_numeric(races["entry_count"],errors="coerce")
    races["race_date"]=pd.to_datetime(races["race_date"],errors="coerce")
    races["race_no"]=pd.to_numeric(races["race_no"],errors="coerce")
    # Girls explicitly excluded; unknown race types excluded rather than guessed.
    men=races["race_type"].fillna("").str.contains(r"A級|Ａ級|S級|Ｓ級|チャレンジ|グランプリ|ＧＰ|GP",regex=True)
    men |= races["verified_men"].fillna("").isin(["1","True","true"])
    men &= ~races["race_type"].fillna("").str.contains(r"ガールズ|Ｌ級|L級")
    races=races[men & races.race_date.notna() & (races.entry_count==races.race_id.map(race_counts))]
    valid=set(races.race_id)&exact_rosters&standard
    entries=entries[entries.race_id.isin(valid)].copy()
    for col in NUMS:
        entries[col]=pd.to_numeric(entries[col],errors="coerce")
    features=entries.merge(races,on="race_id",validate="many_to_one")
    grouped=features.groupby("race_id")
    for c in ["score","b_count","win_rate","top3_rate"]:
        features[c+"_relative_mean"]=features[c]-grouped[c].transform("mean")
        features[c+"_rank"]=grouped[c].rank(method="min",ascending=False)
    features=features.sort_values(["race_date","race_id","car_no"]).reset_index(drop=True)
    labels=features[KEY].merge(results,on=KEY,validate="one_to_one")
    for n in (1,2,3):
        labels[f"finish_{n}"]=(labels.finish_position==n).astype("int8")
    labels["finish_top3"]=labels.finish_position.isin([1,2,3]).astype("int8")
    # Historical published card fields have unverified snapshot cutoff; never add final odds.
    assert len(features)==len(labels)
    assert features[KEY].equals(labels[KEY])
    return features,labels

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,action="append",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    features,labels=build(args.source)
    if features.empty: raise ValueError("No eligible races; check source schemas")
    args.out.mkdir(parents=True,exist_ok=True)
    features.to_csv(args.out/"features.csv.gz",index=False)
    labels.to_csv(args.out/"labels.csv.gz",index=False)
    print(f"HARUQ ATLAS: {features.race_id.nunique()} races, {len(features)} riders")

if __name__=="__main__":
    main()
