"""Reconstruct historical co-starts and declared line relations; no model fitting."""
import sys,sqlite3,itertools,re,json,unicodedata
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"finals_only_20261203"))
import train as src
OUT=Path("pair_history_output");OUT.mkdir(exist_ok=True)
db=sqlite3.connect(OUT/"pair_history.sqlite")
db.executescript("""
PRAGMA journal_mode=DELETE;
CREATE TABLE IF NOT EXISTS races(race_id TEXT PRIMARY KEY,date TEXT,track TEXT,grade TEXT,race_type TEXT,final_group TEXT,source TEXT,line_raw TEXT,line_valid INTEGER);
CREATE TABLE IF NOT EXISTS riders(race_id TEXT,car INTEGER,identity TEXT,name TEXT,term TEXT,prefecture TEXT,profile TEXT,class TEXT,score REAL,position INTEGER,line_id INTEGER,line_pos INTEGER,line_size INTEGER,sb TEXT,last200 REAL,method TEXT,finish_text TEXT,PRIMARY KEY(race_id,car));
CREATE TABLE IF NOT EXISTS pairs(race_id TEXT,date TEXT,grade TEXT,final_group TEXT,a TEXT,b TEXT,class_a TEXT,class_b TEXT,car_a INTEGER,car_b INTEGER,relation TEXT,pos_a INTEGER,pos_b INTEGER,finish_a INTEGER,finish_b INTEGER,PRIMARY KEY(race_id,a,b));
CREATE TABLE IF NOT EXISTS line_members(race_id TEXT,line_id INTEGER,line_pos INTEGER,identity TEXT,car INTEGER,finish INTEGER,PRIMARY KEY(race_id,line_id,line_pos));
""")
audit=Counter(); bysource={}
def norm(x):return src.norm(x)
def compact(x):return re.sub(r"\s+","",norm(x))
def identity(e):
    # Conservative composite key, not represented as verified registration ID.
    n,p,t=(compact(e.get(x)) for x in ("player_name","prefecture","term"))
    t=re.sub(r"期$","",t)
    return "|".join((n,t,p)) if n and p and re.fullmatch(r"\d+",t) else None
def car(e):
    x=norm(e.get("car_no"));return int(x) if re.fullmatch("[1-9]",x) else None
def finish(e):
    x=norm(e.get("finish_position"));return int(x) if re.fullmatch("[1-9]",x) else None
def lines(s,cars):
    if not re.fullmatch(r"[1-9](?:-[1-9])*(?:/[1-9](?:-[1-9])*)*",s):return {}
    g=[[int(c) for c in p.split("-")] for p in s.split("/")]
    flat=list(itertools.chain.from_iterable(g))
    if len(flat)!=len(set(flat)) or set(flat)!=set(cars):return {}
    return {c:(i,j+1,len(l)) for i,l in enumerate(g) for j,c in enumerate(l)}
def number(x):
    n=src.num(x)
    return float(n) if n==n and abs(n)!=float("inf") else None
def collect(races,entries,results,payouts,source,where):
    local=Counter(); rr={}
    for r in races:
        rid=str(r["race_id"])
        if rid in rr:raise RuntimeError("duplicate source race "+rid)
        rr[rid]=[r,[],[]]
    for e in entries:
        if str(e.get("race_id")) in rr:rr[str(e["race_id"])][1].append(e)
    for e in results:
        if str(e.get("race_id")) in rr:rr[str(e["race_id"])][2].append(e)
    for rid,(r,es,rs) in rr.items():
        local["source_races"]+=1
        d=norm(r.get("race_date"));rt=norm(r.get("race_type"))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}",d):local["bad_date"]+=1;continue
        if re.search("ガールズ|女子|L級",rt) or any(norm(e.get("class")) in ("L1","L2") for e in es):local["girls"]+=1;continue
        em={car(e):e for e in es if car(e)}
        if len(em)!=len(es) or len(em)<3:local["bad_entries"]+=1;continue
        rm={car(e):e for e in rs if car(e)}
        if len(rm)!=len(rs):local["bad_result_rows"]+=1;continue
        if db.execute("SELECT 1 FROM races WHERE race_id=?",(rid,)).fetchone():
            local["duplicate_race"]+=1;continue
        line_raw=norm(r.get("predicted_line_formation"));lm=lines(line_raw,em)
        g=src.group(r,source);grade=norm(r.get("meeting_grade")) or source
        db.execute("INSERT INTO races VALUES(?,?,?,?,?,?,?,?,?)",(rid,d,norm(r.get("track")),grade,rt,g,where,line_raw,int(bool(lm))))
        ids={c:identity(e) for c,e in em.items()}
        multiplicity=Counter(x for x in ids.values() if x)
        ids={c:(x if x and multiplicity[x]==1 else None) for c,x in ids.items()}
        local["rider_rows"]+=len(em);local["unresolved_identity"]+=sum(x is None for x in ids.values())
        for c,e in em.items():
            q=rm.get(c,{});l=lm.get(c,(None,None,None))
            db.execute("INSERT INTO riders VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",(rid,c,ids[c],norm(e.get("player_name")),norm(e.get("term")),norm(e.get("prefecture")),norm(e.get("player_profile")),norm(e.get("class")),number(e.get("score")),finish(q),*l,norm(q.get("sb")),number(q.get("last200")),norm(q.get("winning_method")),norm(q.get("finish_text"))))
            if lm:
                db.execute("INSERT INTO line_members VALUES(?,?,?,?,?,?)",(rid,l[0],l[1],ids[c],c,finish(q)))
        for x,y in itertools.combinations(em,2):
            if ids[x] is None or ids[y] is None:local["unresolved_pair"]+=1;continue
            a,b=sorted((x,y),key=lambda c:ids[c])
            relation="unknown" if not lm else "same_declared_line" if lm[a][0]==lm[b][0] else "different_declared_line"
            fa,fb=finish(rm.get(a,{})),finish(rm.get(b,{}))
            db.execute("INSERT INTO pairs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",(rid,d,grade,g,ids[a],ids[b],norm(em[a].get("class")),norm(em[b].get("class")),a,b,relation,lm[a][1] if lm else None,lm[b][1] if lm else None,fa,fb))
            local["pairs"]+=1;local[relation]+=1
            if fa is None or fb is None:local["pair_result_missing"]+=1
        local["saved_races"]+=1;local["valid_line_races"]+=bool(lm);local["finals"]+=bool(g)
    db.commit();audit.update(local);bysource[where]=dict(local)
    print("SOURCE AUDIT",where,dict(local),flush=True)
    return local["finals"]
def main():
    src.add=collect;src.ingest()
    db.executescript("CREATE INDEX IF NOT EXISTS pair_date ON pairs(a,b,date);CREATE INDEX IF NOT EXISTS pair_context ON pairs(a,b,class_a,class_b,relation,date);CREATE INDEX IF NOT EXISTS rider_date ON riders(identity,race_id);")
    assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
    counts={t:db.execute("SELECT COUNT(*) FROM "+t).fetchone()[0] for t in ("races","riders","pairs","line_members")}
    counts["distinct_pair_identities"]=db.execute("SELECT COUNT(*) FROM (SELECT a,b FROM pairs GROUP BY a,b)").fetchone()[0]
    counts["repeat_pair_identities"]=db.execute("SELECT COUNT(*) FROM (SELECT a,b FROM pairs GROUP BY a,b HAVING COUNT(*)>1)").fetchone()[0]
    # strictly earlier dates; not same-day or future outcomes; no cross-class blending
    q="""SELECT COUNT(*),SUM(CASE WHEN EXISTS(SELECT 1 FROM pairs h WHERE h.a=p.a AND h.b=p.b AND h.class_a=p.class_a AND h.class_b=p.class_b AND h.date<p.date AND h.finish_a IS NOT NULL AND h.finish_b IS NOT NULL) THEN 1 ELSE 0 END),SUM(CASE WHEN p.relation='same_declared_line' AND EXISTS(SELECT 1 FROM pairs h WHERE h.a=p.a AND h.b=p.b AND h.class_a=p.class_a AND h.class_b=p.class_b AND h.date<p.date AND h.relation='same_declared_line' AND h.finish_a IS NOT NULL AND h.finish_b IS NOT NULL) THEN 1 ELSE 0 END) FROM pairs p WHERE p.final_group IS NOT NULL"""
    total,prior,prior_same=db.execute(q).fetchone()
    report={"counts":counts,"audit":dict(audit),"sources":src.AUDIT["sources"],"by_source":bysource,"final_pair_coverage":{"all":total,"earlier_same_classes":prior,"earlier_same_declared_line":prior_same},"limitations":["Declared pre-race line, not verified actual in-race formation.","Identity uses name+term+prefecture; transfer/name changes may split history; official ID reconciliation pending.","Strictly earlier dates for historical queries; no same-day outcomes.","Only F1/F2/G3 SQLite and G1/G2 ZIP inputs of prior ingestion; rider-detail archive not separately integrated.","Source coverage partial; no external scraping; no model fitting."]}
    (OUT/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    db.close();print("COMPLETE",counts,report["final_pair_coverage"],flush=True)
if __name__=="__main__":main()
