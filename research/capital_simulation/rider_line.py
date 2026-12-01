"""Phase 3: matched-race ablation, actual rider abilities and published lines.
Historical simulation only; final odds are not executable pre-close evidence.
No outcome fields from racecards enter the features.
"""
from phase1 import *
from challenge import evaluate, books, candidates, compact, POWERS, FRACTIONS, CAPS
import csv,itertools,unicodedata

OUT=Path("capital-rider-line-results")
FIELDS=("score","age","term","s_count","b_count","nige_count","makuri_count","sashi_count","mark_count","win_rate","top2_rate","top3_rate")
MODELS=("market","rider_line","combined")
def num(x):
    try:
        x=float(unicodedata.normalize("NFKC",str(x)).strip().rstrip("%"))
        return x if math.isfinite(x) else np.nan
    except (ValueError,TypeError):return np.nan
def parse_line(s,cars):
    s=unicodedata.normalize("NFKC",s).strip()
    if not re.fullmatch(r"[1-9](?:-[1-9])*(?:/[1-9](?:-[1-9])*)*",s):return None
    groups=[list(map(int,g.split("-"))) for g in s.split("/")]
    flat=[c for g in groups for c in g]
    if len(flat)!=len(cars) or set(flat)!=set(cars):return None
    return groups
def paths():
    d=ROOT/"data"
    for p in sorted((d/"2025/s_class_f1_all_parts").glob("*/")):yield p
    yield d/"2025/s_class_yosen"
    yield d/"2026_h1/s_class_f1_all"
    yield d/"2026_h1/s_class_yosen"
    for cat in ("a_class_12","a3_challenge","rider_condition_2026_backfill","rider_condition_gap_2026"):
        for p in sorted((d/cat).glob("*")):
            if p.is_dir():yield p
def load_cards():
    cards={};conflicts=set();stats=Counter()
    for p in paths():
        rp=p/"races.csv";ep=p/"entries.csv"
        if not rp.exists() or not ep.exists():continue
        meta={}
        with rp.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                day=r.get("race_date","")
                if "2025-01-01"<=day<="2026-06-30":
                    meta[r["race_id"]]=r.get("predicted_line_formation","")
        if not meta:continue
        by=defaultdict(dict)
        with ep.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rid=r.get("race_id","")
                if rid not in meta:continue
                try:c=int(r["car_no"])
                except (KeyError,ValueError):continue
                vals=np.array([num(r.get(k,"")) for k in FIELDS],dtype=np.float32)
                if c in by[rid]:stats["duplicate_entry"]+=1
                by[rid][c]=vals
        for rid,entries in by.items():
            cars=sorted(entries)
            line=parse_line(meta[rid],cars)
            if not line:stats["missing_invalid_full_line"]+=1;continue
            if len(cars)<5 or not all(np.isfinite(entries[c][0]) and entries[c][0]>0 for c in cars):
                stats["missing_score"]+=1;continue
            v=np.stack([entries[c] for c in cars])
            if rid in cards:
                a,b,g=cards[rid]
                if a!=cars or g!=line or not np.allclose(b,v,equal_nan=True):
                    conflicts.add(rid)
                continue
            cards[rid]=(cars,v,line)
    for rid in conflicts:cards.pop(rid,None)
    stats["conflicting_cards_excluded"]=len(conflicts)
    stats["valid_cards"]=len(cards)
    return cards,dict(stats)
def rider_features(card):
    cars,v,lines=card;n=len(cars)
    # Race-relative standardized quantitative features, plus missing indicators.
    miss=~np.isfinite(v)
    med=np.array([np.median(v[~miss[:,i],i]) if (~miss[:,i]).any() else 0 for i in range(v.shape[1])])
    v=np.where(miss,med,v)
    z=np.clip((v-v.mean(axis=0))/np.maximum(v.std(axis=0),0.5),-4,4)
    idx={c:i for i,c in enumerate(cars)}
    groups=np.empty(n,int);positions=np.empty(n,int);sizes=np.empty(n,int)
    linefeat=np.zeros((n,4))
    for g,line in enumerate(lines):
        ids=[idx[c] for c in line]
        for pos,i in enumerate(ids):
            groups[i]=g;positions[i]=pos;sizes[i]=len(ids)
            linefeat[i]=[z[ids,0].mean(),z[ids[0],0],z[ids,0].max(),z[ids,11].mean()]
    R=np.column_stack([z,miss.astype(float),positions/3,sizes/4,linefeat])
    return idx,groups,positions,R
def ticket_features(keys,card,ordered):
    idx,g,pos,R=rider_features(card)
    a=np.array([[idx[int(c)] for c in k.replace("=","-").split("-")] for k in keys])
    X=R[a]
    pairs=[(0,1),(0,2),(1,2)]
    same=np.column_stack([(g[a[:,i]]==g[a[:,j]]).astype(float) for i,j in pairs])
    if ordered:
        follow=np.column_stack([((g[a[:,i]]==g[a[:,j]])&(pos[a[:,j]]==pos[a[:,i]]+1)).astype(float) for i,j in pairs])
        return np.column_stack([X.reshape(len(a),-1),same,follow])
    return np.column_stack([X.mean(axis=1),X.min(axis=1),X.max(axis=1),same.sum(axis=1)])
def joined(year,cards,stats):
    # Same source as phases 1/2. Validate and exact-join race ID and car grid.
    results,_=verified_results(year)
    p=ROOT/f"data/odds_only/odds_{year}.jsonl.gz"
    with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==AUDIT["years"][str(year)]["sha256"]
    with gzip.open(p,"rt") as f:
        for line in f:
            r=json.loads(line);rid=str(r["race_id"]);day=race_day(rid);stats["odds_rows"]+=1
            if not day or rid not in cards or rid not in results:continue
            c=cards[rid];cars=c[0];n=len(cars);finish=results[rid]
            fs=[]
            try:
                t=r["odds"][M[0]];u=r["odds"][M[1]]
                kt=sorted(t);ku=sorted(u)
                assert set(kt)=={"-".join(map(str,a)) for a in itertools.permutations(cars,3)}
                assert set(ku)=={"=".join(map(str,a)) for a in itertools.combinations(cars,3)}
                pt=np.array([t[k] for k in kt],float);pu=np.array([u[k] for k in ku],float)
                if min(pt.min(),pu.min())<1 or not np.isfinite(pt).all() or not np.isfinite(pu).all():raise ValueError()
                q=1/pt;q/=q.sum();v=1/pu;v/=v.sum()
                ui={k:i for i,k in enumerate(ku)}
                ix=np.array([ui["=".join(sorted(k.split("-")))] for k in kt])
                cross=np.bincount(ix,weights=q,minlength=len(v));ct=v[ix]*q/np.maximum(cross[ix],1e-15)
                for j,(keys,price,p,alt,y) in enumerate(((kt,pt,q,ct,"-".join(map(str,finish))),(ku,pu,v,cross,"=".join(map(str,sorted(finish)))))):
                    lp=np.log(p);d=np.clip(np.log(np.maximum(alt,1e-15))-lp,-5,5)
                    O=np.column_stack([np.log(price)/6,(np.log(price)/6)**2,d,d*d/5,d*np.log(price)/6])
                    A=ticket_features(keys,c,j==0)
                    fs.append((price,lp,O,A,keys.index(y)))
            except (KeyError,ValueError,AssertionError,TypeError):
                stats["invalid_join"]+=1;continue
            stats["joined"]+=1
            yield day,rid,fs
def design(model,lp,O,A):
    if model=="market":return lp,O
    if model=="rider_line":return np.zeros_like(lp),A
    return lp,np.column_stack([O,A])
def fit(cards):
    w={m:[None,None] for m in MODELS};counts=Counter()
    for ep in range(4):
        g={m:[None,None] for m in MODELS};n=0;step=0;s=Counter()
        for day,rid,fs in joined(2025,cards,s):
            if day>="2025-09-01":continue
            for j,(_,lp,O,A,y) in enumerate(fs):
                for m in MODELS:
                    b,X=design(m,lp,O,A)
                    if w[m][j] is None:w[m][j]=np.zeros(X.shape[1])
                    if g[m][j] is None:g[m][j]=np.zeros(X.shape[1])
                    p=probs(b,X,w[m][j]);g[m][j]+=X[y]-p@X
            n+=1
            if n%64==0:
                step+=1
                for m in MODELS:
                    for j in range(2):
                        w[m][j]+=(0.04/math.sqrt(1+step/200))*(g[m][j]/64-0.003*w[m][j])
                        g[m][j].fill(0)
        if n%64:
            for m in MODELS:
                for j in range(2):w[m][j]+=0.01*(g[m][j]/(n%64)-0.003*w[m][j])
        if n<500:raise RuntimeError("too few joined training races")
        counts[str(ep)]=n;print("TRAIN_MATCHED",ep,n,flush=True)
    return w,dict(counts)
def prediction(cards,w,year):
    stats=Counter();out={m:[] for m in MODELS};metrics={m:np.zeros((2,3)) for m in MODELS}
    for day,rid,fs in joined(year,cards,stats):
        if year==2025 and day<"2025-09-01":continue
        if year==2026 and day>"2026-06-30":continue
        stats["evaluated"]+=1
        for m in MODELS:
            sc=np.empty((len(POWERS),2,max(POINTS)));pay=np.zeros_like(sc,dtype=int)
            for j,(price,lp,O,A,y) in enumerate(fs):
                b,X=design(m,lp,O,A);p=probs(b,X,w[m][j])
                metrics[m][j]+=[-math.log(max(p[y],1e-15)),float(np.argmax(p)==y),float(y in np.argsort(-p)[:3])]
                for i,alpha in enumerate(POWERS):
                    utility=p*price**alpha;order=np.argsort(-utility,kind="stable")[:max(POINTS)]
                    sc[i,j]=np.cumsum(utility[order])/np.arange(1,len(order)+1)
                    pay[i,j]=np.cumsum(np.where(order==y,np.rint(price[order]*100),0))
            out[m].append((day,rid,sc,pay))
    n=stats["evaluated"]
    if n<500:raise RuntimeError("too few joined evaluation races")
    met={m:{M[j]:dict(zip(("logloss","top1_accuracy","top3_accuracy"),(metrics[m][j]/n).tolist())) for j in range(2)} for m in MODELS}
    print("MATCHED_METRICS",year,n,json.dumps(met,ensure_ascii=False),flush=True)
    return out,dict(stats),met
def main():
    OUT.mkdir(exist_ok=True)
    cards,cs=load_cards();print("CARD_AUDIT",json.dumps(cs),flush=True)
    w,tc=fit(cards)
    val,vc,vm=prediction(cards,w,2025)
    test,ts,tm=prediction(cards,w,2026)
    # No optimizing betting conditions on the reused 2026 test. Report
    # matched probability metrics first. Capital experiment will use a separate
    # validation period only if sufficiently long and data are certified.
    summary=dict(status="COMPLETE",card_audit=cs,training=tc,validation=vc,test=ts,
        validation_metrics=vm,test_metrics=tm,markets=list(M),real_money=False,
        capital_simulation_not_run=True,prior_test_reused=True,
        final_odds_only=True,raw_source_scope="available direct CSV folders only; excludes grade ZIPs",
        raw_pre_race_fields=list(FIELDS),line_source="published predicted_line_formation exact complete partition",
        leakage_guard="same-race outcomes only labels, pre-race fields whitelist; historical capture timestamps not pre-close certified",
        periods=["2025 Jan-Aug fit","2025 Sep-Dec validation","2026 H1 test"])
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
