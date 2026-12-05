"""Aggregate preselected research candidates; holdout never decides the winner."""
import json
from pathlib import Path
import numpy as np
from collections import defaultdict
ROOT=Path("all_foundations")
OUT=Path("foundation_report")
OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2))
dev=list(ROOT.rglob("development.json"))
hold=list(ROOT.rglob("holdout.json"))
assert len(dev)==len(hold)==8
records=[read(x) for x in dev]
assert len({(x["block"],x["architecture"]) for x in records})==8
assert len({x["input_sha256"] for x in records})==1
selected=min(records,key=lambda r:r["chosen"]["validation_nll"])
key=(selected["block"],selected["architecture"])
frozen={"selected":key,"configuration":selected["chosen"],
        "selection_rule":"lowest race-weighted development NLL, no holdout selection",
        "candidate_count":sum(len(r["all"]) for r in records)}
write(OUT/"frozen_selection.json",frozen)
trace=read(Path("frozen_exact/frozen_exact_races.json"))
base={}
for v in ("v18_196","v20"):
    base[v]={str(r["rid"]):r for r in trace if r["version"]==v}
    assert len(base[v])==324
def bootstrap(rows,gains):
    d=defaultdict(list)
    for r,g in zip(rows,gains,strict=True):d[r["date"]].append(g)
    s=np.array([sum(x) for x in d.values()]);n=np.array([len(x) for x in d.values()])
    i=np.random.default_rng(2301).integers(0,len(s),size=(4000,len(s)))
    return np.quantile(s[i].sum(1)/n[i].sum(1),[.025,.975]).tolist()
out=[]
for path in hold:
    x=read(path);rows=x["rows"]
    assert len(rows)==324
    result={"block":x["block"],"architecture":x["architecture"],
            "chosen":x["chosen"],"metrics":x["metrics"],"comparison":{}}
    for version,by in base.items():
        assert set(by)=={r["rid"] for r in rows}
        br=[by[r["rid"]] for r in rows]
        old=np.array([-sum(np.log(max(z["probability"],1e-14)) for z in t["finish"].values()) for t in br])
        new=np.array([r["nll"] for r in rows]);delta=old-new
        assert np.isfinite(delta).all()
        result["comparison"][version]={"old_nll":float(old.mean()),"new_nll":float(new.mean()),
          "nll_gain":float(delta.mean()),"ci95":bootstrap(rows,delta),
          "old_mean_winner_rank":float(np.mean([r["winning_probability_rank"] for r in br])),
          "new_mean_winner_rank":float(np.mean([r["rank"] for r in rows])),
          "old_same_count_probability_coverage":int(sum(t["probability_top_same_count"] for t in br)),
          "new_same_count_probability_coverage":int(sum(r["rank"]<=t["count"] for r,t in zip(rows,br,strict=True))),
          "newly_covered":int(sum(r["rank"]<=t["count"] and not t["probability_top_same_count"] for r,t in zip(rows,br,strict=True))),
          "lost_coverage":int(sum(r["rank"]>t["count"] and t["probability_top_same_count"] for r,t in zip(rows,br,strict=True)))}
    out.append(result)
    if (x["block"],x["architecture"])==key:
        write(OUT/"selected_race_predictions.json",x["predictions"])
        write(OUT/"selected_race_diagnostics.json",x["rows"])
p=list(ROOT.rglob("payout_holdout.json"));assert len(p)==1
chosen=next(r for r in out if (r["block"],r["architecture"])==key)
report={"frozen":frozen,"selected_holdout":chosen,"all_candidates_holdout":out,
        "payout":read(p[0]),"historical_holdout_reused":True,
        "limits":["No production modification or new ticket-selection rules.",
        "Previously used holdout is not an independent confirmation.",
        "Same-count probability coverage is a diagnostic and not a ticket strategy.",
        "Payout model predicts historical conditional payout, not live market odds.",
        "Feature families and hyperparameter search are methodological design choices, not discovered race rules."]}
write(OUT/"summary.json",report)
print("FOUNDATION_LEARNING_RESULT",json.dumps({"frozen":frozen,"selected_holdout":chosen,"payout":report["payout"]},ensure_ascii=False),flush=True)
