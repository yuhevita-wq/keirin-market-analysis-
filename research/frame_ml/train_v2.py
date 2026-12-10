"""V2: strict full ability and published line audit, cohort and line ablation."""
import json, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import train_v1 as v1

OUT=Path("research/frame_ml/output_v2")
OUT.mkdir(parents=True,exist_ok=True)
AUDIT=defaultdict(Counter)
ORIGINAL=v1.features
# Pre-race ability variables; blanks never interpreted as zero.
REQUIRED=["score","b_count","s_count","nige_count","makuri_count","sashi_count","mark_count","win_rate","top2_rate","top3_rate","first_count","second_count","third_count","outside_count"]
def clean(r,e):
    y=str(r["race_date"])[:4]
    a=AUDIT[y];a["nine_entry_paid_frame_candidates"]+=1
    line=v1.get_line(r)
    has_line=bool(line) and str(r.get("line_status","")).strip().lower()=="published"
    missing=[f for f in REQUIRED if any(not np.isfinite(v1.num(e[c].get(f))) for c in range(1,10))]
    has_style=all(v1.norm(e[c].get("style","")) in ("逃","両","追") for c in range(1,10))
    for f in missing:a["missing_any_rider_"+f]+=1
    if not has_line:a["missing_or_unpublished_line"]+=1
    if not has_style:a["missing_or_unknown_style"]+=1
    if missing or not has_line or not has_style:return None
    a["complete_ability_and_line"]+=1
    # Replace source position/size with the fully parsed published formation.
    e={c:dict(row,line_position=line[c][1],line_size=line[c][2]) for c,row in e.items()}
    core=ORIGINAL(r,e)
    assert core is not None
    # Full-line context, including competing lines. Continuous variables are
    # not thresholded into betting rules; the model learns interactions.
    groups=defaultdict(list)
    for c,(i,p,n) in line.items():groups[i].append(c)
    groups={i:sorted(cs,key=lambda c:line[c][1]) for i,cs in groups.items()}
    line_vars=["score","b_count","win_rate","top2_rate","top3_rate","nige_count","sashi_count"]
    abilities={c:np.array([v1.num(e[c][f]) for f in line_vars]) for c in range(1,10)}
    lineinfo={}
    for i,cs in groups.items():
        arr=np.array([abilities[c] for c in cs])
        lineinfo[i]=np.r_[len(cs),arr.mean(0),arr.max(0),abilities[cs[0]],abilities[cs[1]] if len(cs)>1 else np.full(len(line_vars),np.nan)]
    def rider(c):
        i,p,n=line[c]; rivals=[v for j,v in lineinfo.items() if j!=i]
        own=lineinfo[i]
        if rivals:
            riv=np.array(rivals)
            maximum=np.max(np.where(np.isfinite(riv),riv,-np.inf),axis=0)
            maximum[~np.isfinite(maximum)]=np.nan
        else:maximum=np.full_like(own,np.nan)
        return np.r_[p,own,maximum,own-maximum]
    rc={c:rider(c) for c in range(1,10)}
    frames={f:[c for c in rc if v1.FRAME[c]==f] for f in range(1,7)}
    fc={f:v1.frame_summary([rc[c] for c in cs]) for f,cs in frames.items()}
    def pair(a,b):
        return np.r_[len(groups),line[a][0]==line[b][0],rc[a],rc[b]]
    def fp(a,b):
        combos=[(i,j) for i in frames[a] for j in frames[b] if i!=j]
        overlap=np.array([line[i][0]==line[j][0] for i,j in combos],dtype=float)
        # Cross-frame line competition, roles and interaction counts.
        return np.r_[len(groups),overlap.mean(),overlap.sum(),fc[a],fc[b]]
    ext=[np.array([pair(a,b) for a,b in v1.PAIRS],np.float32),np.array([fp(a,b) for a,b in v1.ORDERED],np.float32),np.array([fp(a,b) for a,b in v1.UNORDERED],np.float32)]
    # Ablation excludes the line_position, line_size, and same-line indicators
    # by building a fresh original feature representation without formation.
    no_line={c:dict(row,line_position="",line_size="") for c,row in e.items()}
    r0=dict(r,predicted_line_formation="")
    no=ORIGINAL(r0,no_line)
    # Original features() increments missing_line for this intentional control.
    v1.QC["missing_or_invalid_line"]-=1
    return {"ability_only":no,"basic_line":core,"full_line":tuple(np.concatenate([x,z],axis=1) for x,z in zip(core,ext))}
v1.features=clean

def fit_predict(train,groups,k,kind,feature):
    n=(72,33,18)[k]
    x=np.concatenate([r["f"][feature][k] for r in train])
    y=(np.arange(n)[None,:]==v1.labels(train,k)[:,None]).ravel().astype(np.int8)
    model=v1.make_model(kind)
    out={}
    with threadpool_limits(limits=4):
        model.fit(x,y)
        del x,y
        for split in ("valid","test"):
            # bounded working set on hosted runner
            chunks=[]
            for i in range(0,len(groups[split]),256):
                xx=np.concatenate([r["f"][feature][k] for r in groups[split][i:i+256]])
                chunks.append(v1.normalize(model.predict_proba(xx)[:,1].reshape(-1,n)))
            p=np.concatenate(chunks)
            out[split]=p
    print("FIT",feature,kind,"target",k,"races",len(train),flush=True)
    return out
def run():
    groups=defaultdict(list)
    for r in v1.records():groups[r["split"]].append(r)
    coverage={"quality_by_year":{y:dict(c) for y,c in sorted(AUDIT.items())},"sources":v1.SOURCES,"strict_counts":{s:len(g) for s,g in groups.items()},"note":"audit denominator is nine-entry paid frame candidates before ability gate, not all races. V1 test period was previously examined; V2 test is a common comparison, not a pristine confirmation."}
    (OUT/"coverage.json").write_text(json.dumps(coverage,ensure_ascii=False,indent=2))
    print("QUALITY",json.dumps(coverage["quality_by_year"],ensure_ascii=False),flush=True)
    print("STRICT_COUNTS",coverage["strict_counts"],flush=True)
    if any(len(groups[s])<300 for s in ("train","valid","test")):raise RuntimeError("insufficient complete cards")
    cohorts={"2021-2024":groups["train"],"2023-2024":[r for r in groups["train"] if r["day"]>="2023-01-01"],"2024":[r for r in groups["train"] if r["day"]>="2024-01-01"]}
    results={1:{},2:{}}
    # Full cohort comparison plus explicit ablation on same 2023-2024 cards.
    for cname,train in cohorts.items():
        if len(train)<300:raise RuntimeError("insufficient cohort "+cname)
        for feature in (("ability_only","basic_line","full_line") if cname=="2023-2024" else ("full_line",)):
            for kind in ("logit","histgb"):
                car=fit_predict(train,groups,0,kind,feature)
                direct={k:fit_predict(train,groups,k,kind,feature) for k in (1,2)}
                for k,n in ((1,33),(2,18)):
                    variants=defaultdict(dict)
                    for split in ("valid","test"):
                        p=v1.agg(car[split],v1.O_IDX,33)
                        if k==2:p=v1.agg(p,v1.U_IDX,18)
                        d=direct[k][split]
                        variants["car"][split]=p
                        variants["direct"][split]=d
                        for w in (.25,.5,.75):variants["blend"+str(w)][split]=(1-w)*p+w*d
                    for name,z in variants.items():
                        key=" / ".join((cname,feature,kind,name))
                        results[k][key]={s:v1.measure(groups[s],z[s],k) for s in ("valid","test")}
    summary={}
    for k in (1,2):
        rr=results[k]
        selected=min(rr,key=lambda n:rr[n]["valid"]["log_loss"])
        winners={}
        for c in cohorts:
            for f in ("ability_only","basic_line","full_line"):
                subset=[n for n in rr if n.startswith(c+" / "+f+" / ")]
                if subset:
                    w=min(subset,key=lambda n:rr[n]["valid"]["log_loss"])
                    winners[c+" / "+f]={"model":w,**rr[w]}
        summary["2枠単" if k==1 else "2枠複"]={"selected_by_validation_logloss":selected,"selected_scores":rr[selected],"cohort_and_line_comparison":winners,"all_models":rr}
    out={"status":"COMPLETE","coverage":coverage,"models":summary,"final_odds_used":False,"real_wagers":False,"selection_metric":"validation log loss; test previously seen in V1, no independent confirmation claim"}
    (OUT/"summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print("V2_COMPLETE",json.dumps({k:{"selected":v["selected_by_validation_logloss"],"selected_scores":v["selected_scores"],"comparisons":v["cohort_and_line_comparison"]} for k,v in summary.items()},ensure_ascii=False),flush=True)
if __name__=="__main__":run()
