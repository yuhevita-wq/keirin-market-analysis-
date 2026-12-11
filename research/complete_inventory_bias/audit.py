"""Read-only representativeness audit of frozen 2023 inventory."""
import csv,gzip,json,os,re,subprocess,tempfile,hashlib,sys
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"complete_race_inventory"))
from build import packages,rows,norm,key,year_day
base=Path("research/complete_race_inventory/dataset")
report=json.loads((base/"report-2023.json").read_text())
def grade(v):
    s=norm(v).upper().replace(" ","")
    return {"GI":"G1","GII":"G2","GIII":"G3"}.get(s,s) if s in ("GI","GII","GIII","G1","G2","G3","F1","F2","GP") else ""
def race_type(v):return norm(v).replace(" ","")
def cls(v):
    if "チャレンジ" in v or v.startswith("A級3班"):return "A3"
    if v.startswith("A級"):return "A1/A2"
    if v.startswith("S級"):return "S"
    if "ガールズ" in v or v.startswith("L級"):return "Girls"
    return "unknown"
def only(s):return next(iter(s)) if len(s)==1 else ("conflict" if s else "unknown")
def main():
    accepted=set();excluded={};g=defaultdict(set);rt=defaultdict(set);meet=defaultdict(set);track=defaultdict(set);calendar={};month={}
    secret=os.environ.pop("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM","")
    if not secret:raise RuntimeError("missing key")
    with tempfile.TemporaryDirectory() as d:
        p=Path(d);k=p/"key.pem";fd=os.open(k,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f:f.write(secret.replace("\r\n","\n"))
        secret=""
        for info in report["files"]+[report["excluded_ledger"]]:
            src=base/info["file"];assert hashlib.sha256(src.read_bytes()).hexdigest()==info["sha256"]
            clear=p/"clear.gz"
            subprocess.run(["openssl","cms","-decrypt","-binary","-inform","DER","-in",str(src),"-recip","odds_market/vault_public_cert.pem","-inkey",str(k),"-out",str(clear)],check=True,capture_output=True)
            count=0
            with gzip.open(clear,"rt",encoding="utf-8") as f:
                for l in f:
                    x=json.loads(l);rid=x["race_id"];count+=1
                    if "reasons" in x:
                        assert rid not in excluded;excluded[rid]=x["reasons"];continue
                    assert rid not in accepted;accepted.add(rid)
                    r=x["features"]["race"]
                    if grade(r.get("meeting_grade")):g[rid].add(grade(r["meeting_grade"]));meet[rid[:10]].add(grade(r["meeting_grade"]))
                    if race_type(r.get("race_type")):rt[rid].add(race_type(r["race_type"]))
                    track[rid].add(norm(r["track"]));month[rid]=r["race_date"][:7]
            if "races" in info:assert count==info["races"]
            clear.unlink()
    assert not accepted&set(excluded)
    universe=accepted|set(excluded)
    assert len(accepted)==report["complete_all_offered_markets"] and len(universe)==report["union_unique_race_ids"]
    for path in sorted(Path("data/nationwide_calendar").glob("2023-*/race_index.csv.gz")):
        with gzip.open(path,"rt",encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                rid=key(r);v=race_type(r.get("race_type"))
                if rid in calendar and calendar[rid]!=v:raise RuntimeError("calendar label conflict")
                calendar[rid]=v;month[rid]=r["race_date"][:7]
    for src,files,z in packages():
        for r in rows(files,z,"races"):
            if not year_day(r,2023):continue
            rid=key(r)
            v=grade(r.get("meeting_grade"))
            if v:g[rid].add(v);meet[rid[:10]].add(v)
            v=race_type(r.get("race_type"))
            if v:rt[rid].add(v)
            v=norm(r.get("track"))
            if v:track[rid].add(v)
            month.setdefault(rid,r["race_date"][:7])
    groups=defaultdict(lambda:defaultdict(Counter));by_class_reasons=defaultdict(Counter);grade_origin=Counter()
    for rid in sorted(universe):
        gg=only(g[rid]);origin="direct"
        if gg=="unknown":
            gg=only(meet[rid[:10]]);origin="same_meeting" if gg not in ("unknown","conflict") else gg
        grade_origin[origin]+=1
        typ=calendar.get(rid) or only(rt[rid]);cl=cls(typ);bank=rid[:2];race_no=str(int(rid[-4:]));mm=month.get(rid,"unknown")
        for field,value in (("class",cl),("race_type",typ),("grade",gg),("grade_class",gg+"/"+cl),("race_number",race_no),("bank_code",bank),("month",mm),("month_class",mm+"/"+cl)):
            groups[field][value]["total"]+=1
            groups[field][value]["accepted"]+=int(rid in accepted)
        if rid in excluded:by_class_reasons[cl].update(excluded[rid])
    results={f:{k:{**v,"excluded":v["total"]-v["accepted"],"coverage":round(v["accepted"]/v["total"],6)} for k,v in sorted(d.items())} for f,d in groups.items()}
    cal_out=Counter(cls(v) for rid,v in calendar.items() if rid not in universe)
    output={"scope":"frozen 2023 inventory, 25,543 IDs; no data/model changes","accepted":len(accepted),"universe":len(universe),"calendar_ids":len(calendar),"calendar_only_by_class":dict(cal_out),"inventory_not_calendar":len(universe-set(calendar)),"grade_source":dict(grade_origin),"groups":results,"exclusions_by_class":{k:dict(v) for k,v in by_class_reasons.items()},"limitations":["calendar labels identify class/race type, not grade; grade uses stored explicit metadata or unanimous same meeting grade, unknown/conflict preserved","not a test of within-group random missingness"]}
    Path("bias-2023.json").write_text(json.dumps(output,ensure_ascii=False,indent=2))
    print("BIAS_AUDIT",json.dumps({k:v for k,v in output.items() if k!="groups"},ensure_ascii=False),flush=True)
    for f,d in results.items():print("GROUP_"+f,json.dumps(d,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
