"""KLIEP trio extension, 2026-07-01..10-31. Same model and score gate, no ticket cap.
Encrypted data stays in the ephemeral runner. Artifacts contain aggregates only.
"""
import os,sys,json,csv,gzip,hashlib,itertools,math,subprocess,tempfile
import collections as C
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
import market_discrepancy as md
import train as raw
from edge_discovery import payouts,key
from outcome_structure import race_info,book_arrays
ROOT=Path.cwd()
ARCH=ROOT/"sealed-h2"
CARDS=ROOT/"holdout-cards"
OUT=ROOT/"kliep-holdout-output";OUT.mkdir(exist_ok=True)
FIRST="2026-07-01";LAST="2026-10-31";RULE=(1,1.3333333333)
# Full combination universe, not a ticket-count target: C(9,3)=84.
ALL_RULE=(math.comb(9,3),RULE[1])
AUD=C.Counter()
MONTH=C.defaultdict(C.Counter)
def note(name,date,n=1):
    AUD[name]+=n;MONTH[str(date)[:7]][name]+=n
@contextmanager
def cd(p):
    old=Path.cwd();os.chdir(p)
    try:yield
    finally:os.chdir(old)
def verify_old(score):
    def pred(n,g,m,ix,o,p,x):return score(x)
    a=md.evaluate("trio",pred,[2,3],[RULE])[RULE];b=md.evaluate("trio",pred,[4,5],[RULE])[RULE]
    ma,mb=md.metrics(a),md.metrics(b)
    # Reconstruct the original model deterministically and check both
    # already published results before seeing the new outcomes.
    assert (ma["races"],ma["hits"],ma["stake_yen"],ma["return_yen"])==(804,103,80400,110110),ma
    assert (mb["races"],mb["hits"],mb["stake_yen"],mb["return_yen"])==(1580,164,158000,131570),mb
    print("ORIGINAL_REPLAY_VERIFIED",json.dumps({"validation":ma,"previous_test":mb},ensure_ascii=False),flush=True)
    return {"validation":ma,"previous_test":mb}
def read_secure():
    pem=os.environ.pop("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM","")
    if not pem:
        print("ENCRYPTED_ARCHIVE_UNAVAILABLE: existing key secret not configured",flush=True)
        AUD["key_unavailable"]=1;return {}
    sys.path.insert(0,str(ARCH))
    from odds_market.collect_all_odds import complete_saved_races,FIELDS
    folder=ARCH/"data/odds_h2_2026_encrypted"
    cert=ARCH/"odds_market/vault_public_cert.pem"
    union={};bad=set()
    with tempfile.TemporaryDirectory(prefix="kliep-private-") as d:
        d=Path(d);k=d/"key.pem";fd=os.open(k,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"wb") as f:f.write(pem.encode().replace(b"\r\n",b"\n"))
        pem=""
        for manifest in sorted((folder/"audit").glob("*.json")):
            a=json.loads(manifest.read_text());day=a["date"]
            if not FIRST<=day<=LAST:continue
            note("manifest_days",day)
            for obj in a.get("ciphertexts",[]):
                fp=ARCH/obj["path"]
                if not fp.resolve().is_relative_to(folder.resolve()):raise RuntimeError("archive path outside scope")
                if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest()!=obj["sha256"]:raise RuntimeError("cipher digest mismatch")
                tmp=d/"clear.csv.gz"
                try:
                    result=subprocess.run(["openssl","cms","-decrypt","-inform","DER","-in",str(fp),"-recip",str(cert),"-inkey",str(k),"-out",str(tmp)],capture_output=True,timeout=120)
                    if result.returncode!=0:
                        note("decryption_failed_files",day);continue
                    if "all_bets" in fp.parts:
                        got=complete_saved_races(tmp)
                        if len(got)!=obj["races"] or sum(map(len,got.values()))!=obj["rows"]:raise RuntimeError("archive manifest count mismatch")
                    else:
                        got=C.defaultdict(list)
                        with gzip.open(tmp,"rt",encoding="utf-8",newline="") as f:
                            rr=csv.DictReader(f)
                            if tuple(rr.fieldnames or ())!=FIELDS:raise RuntimeError("archive columns mismatch")
                            for r in rr:got[r["race_id"]].append(tuple(r[c] for c in FIELDS))
                        if len(got)!=obj["races"] or sum(map(len,got.values()))!=obj["rows"]:raise RuntimeError("archive manifest count mismatch")
                    note("decrypted_files",day)
                    for rid,rows in got.items():
                        note("decrypted_races_including_duplicates",day)
                        prices={m:{} for m in ("trio","trifecta")};ok=True
                        for r in rows:
                            m={"3renpuku":"trio","3rentan":"trifecta"}.get(r[2])
                            if m is None:continue
                            sel=key(r[3],m)
                            try:lo,hi=float(r[4]),float(r[5])
                            except (ValueError,TypeError):ok=False;break
                            if sel is None or not math.isfinite(lo) or lo<1 or lo!=hi or sel in prices[m]:ok=False;break
                            prices[m][sel]=lo
                        if not ok:note("invalid_market",day);continue
                        if rid in bad:continue
                        v=(day,prices)
                        if rid in union and union[rid]!=v:bad.add(rid);union.pop(rid);note("conflicting_market",day)
                        else:union[rid]=v
                finally:tmp.unlink(missing_ok=True)
    print("SEALED_ARCHIVE_COVERAGE",json.dumps(dict(AUD),ensure_ascii=False),flush=True)
    return union
def plain_markets():
    # Use the exact saved unencrypted two-market batches as an independent
    # supplement; no fabricated prices or web scraping.
    out={}
    base=CARDS/"data/odds_universe_v1/data/2026_future_block1"
    for p in sorted(base.rglob("summary.json")):
        if not all((p.parent/(m+"_final_odds.csv.gz")).exists() for m in ("trio","trifecta")):continue
        d=C.defaultdict(lambda:{"trio":{},"trifecta":{}});dates={};bad=set()
        for m in ("trio","trifecta"):
            with gzip.open(p.parent/(m+"_final_odds.csv.gz"),"rt",encoding="utf-8-sig",newline="") as f:
                for r in csv.DictReader(f):
                    day=r.get("race_date","");rid=r["race_id"]
                    if not FIRST<=day<=LAST:continue
                    sel=key(r.get("combination"),m)
                    try:o=float(r["odds"])
                    except (ValueError,TypeError):bad.add(rid);continue
                    if sel is None or o<1 or not math.isfinite(o) or sel in d[rid][m] or r.get("odds_phase","final")!="final":bad.add(rid);continue
                    if rid in dates and dates[rid]!=day:bad.add(rid);continue
                    dates[rid]=day;d[rid][m][sel]=o
        for rid,v in d.items():
            if rid in bad or rid not in dates:continue
            item=(dates[rid],v)
            if rid in out and out[rid]!=item:raise RuntimeError("conflicting saved plaintext markets")
            out[rid]=item
    return out
def join(markets):
    with cd(CARDS):
        raw.ROOTS=["2026_future_block1","a_class_12","a3_challenge","rider_condition_2026_backfill","rider_condition_gap_2026"]
        d=raw.load().sort_values(["race_date","race_id","car_no"])
        pay=payouts()
    d=d[(d.race_date>=pd.Timestamp(FIRST))&(d.race_date<=pd.Timestamp(LAST))]
    available=set(d.race_id)
    for rid,(day,_) in markets.items():
        note("distinct_market_races",day)
        if rid not in available:note("no_usable_card_result",day)
    records=C.defaultdict(list)
    for rid,g in d.groupby("race_id",sort=False):
        ds=str(g.race_date.iloc[0].date())
        note("usable_card_result",ds)
        if rid not in markets:continue
        day,prices=markets[rid]
        if ds!=day:note("date_mismatch",ds);continue
        r=race_info(g)
        if r is None or not 5<=r["n"]<=9:note("bad_structure",ds);continue
        n=r["n"]
        book={"3連複":{"=".join(map(str,k)):v for k,v in prices["trio"].items()},"3連単":{"-".join(map(str,k)):v for k,v in prices["trifecta"].items()}}
        ba={m:book_arrays(r,m,book) for m in ("trio","trifecta")}
        if any(v is None for v in ba.values()):note("incomplete_market",ds);continue
        if any((rid,m) not in pay or pay[(rid,m)][0]!=v[4] for m,v in ba.items()):note("missing_or_conflicting_actual_payout",ds);continue
        rec={"rid":rid,"date":ds,"cls":str(g.class_group.iloc[0]),"track":str(g.track.iloc[0]),"score":r["score"],"sr":r["sr"],"line":r["lid"],"role":r["role"],"pos":r["pos"],"finish":r["actual"],"size":r["size"]}
        starts=g[["first_count","second_count","third_count","outside_count"]].sum(axis=1,min_count=4).to_numpy(float)
        rec["b"]=np.divide(g.b_count.to_numpy(float),starts,out=np.full(n,np.nan),where=np.isfinite(starts)&(starts>0))
        for m,(ix,price,p,w,win) in ba.items():
            order=np.lexsort((ix[:,2],ix[:,1],ix[:,0]))
            if not np.array_equal(ix[order],md.ix_for(n,m)):raise RuntimeError("market combination order mismatch")
            rec[m+"_price"]=price[order];rec[m+"_winner"]=int(np.where(order==w)[0][0]);rec[m+"_pay"]=pay[(rid,m)][1]/100
        note("fully_joined",ds);records[n].append(rec)
    return {n:{k:np.asarray([r[k] for r in rr]) for k in rr[0]} for n,rr in records.items()}
def main():
    # Identical original training artifact and code. No changes to the model
    # after reconstruction; new-period data is never used to fit weights.
    t0=md.aggregate("trio",[0]);t1=md.aggregate("trio",[1]);score,diag=md.kliep(t0,t1)
    replay=verify_old(score)
    def predict(n,g,m,ix,o,p,x):return score(x)
    # Same evaluator, score threshold and profitability gate; remove only truncation.
    # Report the earlier periods with the identical uncapped rule for comparison.
    historical_uncapped={}
    for label,parts in (("2025_h1",[2,3]),("2025_h2",[4]),("2026_h1",[5])):
        historical_uncapped[label]=md.metrics(md.evaluate("trio",predict,parts,[ALL_RULE])[ALL_RULE])
    print("UNCAPPED_HISTORICAL_COMPARISON",json.dumps(historical_uncapped,ensure_ascii=False),flush=True)
    markets=read_secure()
    for rid,item in plain_markets().items():
        if rid in markets and markets[rid]!=item:
            note("encrypted_plain_conflict",item[0]);markets.pop(rid)
        else:markets[rid]=item
    hold=join(markets);count=sum(len(v["date"]) for v in hold.values())
    if count:
        md.FIELDS=hold
        evaluated=md.evaluate("trio",predict,[5],[ALL_RULE,RULE])
        rows=evaluated[ALL_RULE]
        baseline_rows=evaluated[RULE]
    else:rows=[];baseline_rows=[]
    total=md.metrics(rows);monthly={}
    for month in ("2026-07","2026-08","2026-09","2026-10"):
        monthly[month]={"coverage":dict(MONTH[month]),"metrics":md.metrics([r for r in rows if r[0].startswith(month)]),"one_ticket_comparison":md.metrics([r for r in baseline_rows if r[0].startswith(month)])}
    ci=md.ci(rows)
    # This extension is descriptive because earlier test failed and user
    # explicitly granted another test. Do not relabel as independent proof
    # of all-time profitability or change acceptance gates after results.
    report={"period":[FIRST,LAST],"model":"original KLIEP trio","fixed_rule":{"max_tickets_per_race":None,"threshold":RULE[1],"selection":"all combinations passing original score and profitability gates"},"replayed":replay,"historical_uncapped":historical_uncapped,"one_ticket_comparison":md.metrics(baseline_rows),"tickets_per_race_distribution":dict(C.Counter(r[1] for r in rows)),"fit_diagnostics":diag,"coverage":dict(AUD),"joined_races":count,"results":total,"monthly":monthly,"daily_ci95":ci,"limitations":["historical final odds, not actionable pre-close prices","additional test after previous holdout failure, not pristine prospective evidence","archive coverage and actual-payout join may be incomplete","no model updates; only the one-ticket cap removed; previous periods also replayed uncapped","only aggregates exported, no plaintext odds or secret"]}
    (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("KLIEP_NEW_HOLDOUT_RESULT",json.dumps(report,ensure_ascii=False),flush=True)
    if not count:raise RuntimeError("no verified new-period data")
if __name__=="__main__":main()
