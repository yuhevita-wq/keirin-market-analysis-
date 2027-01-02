#!/usr/bin/env python3
"""Import the authenticated full-race archive into a PRIVATE local ATLAS workspace.

No key or plaintext is uploaded. Run on a machine with authorized gh login and
the original CMS recipient private key/certificate. See README.
"""
import argparse, csv, gzip, hashlib, json, os, re, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REG = json.loads((HERE / "full_archive_index.json").read_text(encoding="utf-8"))
REPO = REG["source_repository"]

def gh_bytes(endpoint):
    return subprocess.check_output(["gh", "api", endpoint, "-H", "Accept: application/octet-stream"])

def download(asset_id, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Invalid expected digest")
    data = gh_bytes(f"repos/{REPO}/releases/assets/{int(asset_id)}")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Asset hash mismatch: {asset_id}")
    return data

def get_catalog():
    a = REG["catalog_asset"]
    c = json.loads(download(a["id"], a["sha256"]))
    if c.get("schema") != "haruq_full_race_catalog_v1" or c.get("scope") != REG["scope"][0][:7]+".."+REG["scope"][1][:7]:
        raise ValueError("Unexpected catalog schema or scope")
    months = c["months"]
    if [m["month"] for m in months] != [m["month"] for m in REG["verified_by_source_run"]["months"]] or sum(x["complete_races"] for x in months) != c["totals"]["complete_races"]:
        raise ValueError("Catalog total mismatch")
    seen=set()
    for month in months:
        ids=[str(rid) for d in month["days"] for rid in d["race_ids"]]
        if len(set(ids))!=len(ids) or len(ids)!=month["complete_races"] or seen.intersection(ids):
            raise ValueError("Catalog duplicate or invalid race count")
        seen.update(ids)
    return c

def supplements(month):
    # A supplementary ledger lives in the same authenticated draft release.
    endpoint=f"repos/{REPO}/releases/{int(month['release_id'])}/assets?per_page=100"
    raw=subprocess.check_output(["gh","api","--paginate","--slurp",endpoint])
    assets=[a for page in json.loads(raw) for a in page]
    base={d["date"]:d for d in month["days"]}
    known=set()
    out=[]
    for a in sorted(assets,key=lambda x:x["id"]):
        if not re.fullmatch(r"atlas-repair-\d{4}-\d{2}-\d{2}-\d+-\d+\.json",a["name"]):
            continue
        if not a.get("digest","").startswith("sha256:"):
            raise ValueError("Missing supplementary manifest digest")
        item=json.loads(download(a["id"],a["digest"][7:]))
        if item.get("schema")!="haruq_atlas_repair_day_v1" or item.get("base_manifest_asset_id")!=month["manifest_asset_id"]:
            raise ValueError("Supplement identity mismatch")
        day=base[item["date"]]
        ids=set(item["race_ids"])
        allowed={x["race_id"] for x in day["failures"] if x.get("race_id")}
        if not ids<=allowed or len(ids)!=item["complete_races"] or len(ids)!=len(item["race_ids"]) or known&ids:
            raise ValueError("Invalid supplement IDs")
        known.update(ids)
        if ids: out.append(item)
    return out

def decrypted_records(item, key, cert, work):
    enc=work/"input.p7m"; plain=work/"plain.jsonl.gz"
    enc.write_bytes(download(item["asset_id"],item["ciphertext_sha256"]))
    subprocess.run(["openssl","cms","-decrypt","-binary","-inform","DER","-in",str(enc),
                    "-inkey",str(key),"-recip",str(cert),"-out",str(plain)],check=True)
    if hashlib.sha256(plain.read_bytes()).hexdigest()!=item["plaintext_sha256"]:
        raise ValueError("Plaintext hash mismatch")
    with gzip.open(plain,"rt",encoding="utf-8") as f:
        records=[json.loads(x) for x in f]
    enc.unlink(); plain.unlink()
    ids=[str(x["race_id"]) for x in records]
    if len(ids)!=len(set(ids)) or set(ids)!=set(item["race_ids"]):
        raise ValueError("Decrypted race IDs do not match verified ledger")
    return records

def flatten(rec):
    rid=str(rec["race_id"]); race=dict(rec["race"])
    if rec.get("schema")!="haruq_full_race_v1" or str(race.get("race_id"))!=rid:
        raise ValueError("Record schema/race identity")
    entries=[dict(x) for x in rec["entries"]]
    results=[dict(x) for x in rec["results"]["finish_rows"]]
    payouts=[dict(x) for x in rec["results"]["payout_rows"]]
    cars={int(x["car_no"]) for x in entries}
    if len(cars)!=len(entries) or {int(x["car_no"]) for x in results}!=cars or len(results)!=len(cars):
        raise ValueError("Roster mismatch")
    race["entry_count"]=len(cars)
    for group in (entries,results,payouts):
        for x in group:
            if x.get("race_id") not in (None,"",rid):raise ValueError("Row race mismatch")
            x.update(race_id=rid,race_date=race["race_date"])
    return race,entries,results,payouts

def write_csv(path, rows):
    fields=sorted(set().union(*(x.keys() for x in rows)))
    with gzip.open(path,"wt",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fields);w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--month",action="append",default=None)
    p.add_argument("--key",type=Path)
    p.add_argument("--cert",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--verify-only",action="store_true",help="Verify encrypted bytes and manifests, no key required")
    a=p.parse_args()
    if not a.verify_only and not all((a.key,a.cert,a.out)):
        p.error("private --key, --cert, --out required")
    os.umask(0o077)
    if a.out:
        dest=a.out.resolve()
        if any((parent/".git").exists() for parent in [dest,*dest.parents]):
            p.error("Plaintext output must be outside every Git worktree")
        dest.mkdir(parents=True,exist_ok=True,mode=0o700)
        if dest.stat().st_mode & 0o077:p.error("Output directory is not private (chmod 700)")
    cat=get_catalog()
    wanted=set(a.month or [REG["scope"][1][:7]])
    available={x["month"] for x in cat["months"]}
    if not wanted<=available:p.error("Unknown archive month")
    for month in cat["months"]:
        name=month["month"]
        if name not in wanted:continue
        items=[d for d in month["days"] if d["complete_races"]]+supplements(month)
        count=sum(d["complete_races"] for d in items)
        if a.verify_only:
            for d in items: download(d["asset_id"],d["ciphertext_sha256"])
            print(f"{name}: verified {count} encrypted records; no decryption")
            continue
        target=dest/name
        if target.exists():raise FileExistsError(str(target))
        with tempfile.TemporaryDirectory(dir=dest) as t:
            work=Path(t);stage=work/"export";stage.mkdir()
            races=[];entries=[];results=[];payouts=[]
            seen=set()
            with gzip.open(stage/"full_records.jsonl.gz","wt",encoding="utf-8") as f:
                for item in items:
                    for rec in decrypted_records(item,a.key.resolve(),a.cert.resolve(),work):
                        rid=str(rec["race_id"])
                        if rid in seen:raise ValueError("Duplicate across archive parts")
                        seen.add(rid)
                        race,e,r,p=flatten(rec)
                        if race["race_date"]!=item["date"]:raise ValueError("Date mismatch")
                        races.append(race);entries.extend(e);results.extend(r);payouts.extend(p)
                        f.write(json.dumps(rec,ensure_ascii=False,separators=(",",":"))+"\n")
            if len(seen)!=count:raise ValueError("Export count mismatch")
            for key,rows in [("races",races),("entries",entries),("results",results),("payouts",payouts)]:
                write_csv(stage/(key+".csv.gz"),rows)
            (stage/"summary.json").write_text(json.dumps({"month":name,"races":count,
                "entries":len(entries),"results":len(results),"payouts":len(payouts),
                "source_run":REG["source_run"],"deduped":True,"history_joined":False},indent=2))
            stage.rename(target)
        print(f"{name}: {count} records imported to private workspace")
if __name__=="__main__":main()
