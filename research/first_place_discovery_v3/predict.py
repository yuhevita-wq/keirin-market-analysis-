"""V3: independent winner discovery. This stage must never open odds/payout files."""
import sys,json,math
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"first_place_market_v2"))
from raw_features import ROOT,load,features
OUT=ROOT/"results/first_place_discovery_v3"
OUT.mkdir(parents=True,exist_ok=True)
TRAIN_END="2026-01-01";GATE_END="2026-04-01";VAL_END="2026-07-01"
COVER=(1,.5,.3,.2,.1,.05,.03,.01)
def normrace(d,x):
    s=pd.Series(x,index=d.index)
    z=np.exp(s-s.groupby(d.race_id).transform("max"))
    return z/z.groupby(d.race_id).transform("sum")
def softmax_model(tr,fu,cols):
    sizes=tr.groupby("race_id",sort=False).size().to_numpy()
    starts=np.r_[0,np.cumsum(sizes)[:-1]];y=tr.y.to_numpy(dtype=float)
    def objective(raw,ds):
        ex=np.exp(raw-np.repeat(np.maximum.reduceat(raw,starts),sizes))
        p=ex/np.repeat(np.add.reduceat(ex,starts),sizes)
        return p-y,np.maximum(2*p*(1-p),1e-5)
    m=lgb.train({"objective":objective,"verbosity":-1,"learning_rate":.045,"num_leaves":23,
        "min_data_in_leaf":100,"lambda_l2":12,"num_threads":2,"seed":302},
        lgb.Dataset(tr[cols],label=y),num_boost_round=200)
    return m.predict(fu[cols],raw_score=True)
def binmodel(tr,fu,cols):
    m=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=23,learning_rate=.06,
       min_samples_leaf=80,l2_regularization=4,early_stopping=False,random_state=303)
    m.fit(tr[cols],tr.y)
    p=m.predict_proba(fu[cols])[:,1].clip(1e-7,1-1e-7)
    return np.log(p/(1-p))
def rankmodel(tr,fu,cols):
    m=lgb.LGBMRanker(objective="lambdarank",n_estimators=180,learning_rate=.04,num_leaves=23,
       min_child_samples=100,reg_lambda=12,n_jobs=2,verbosity=-1,random_state=304)
    m.fit(tr[cols],tr.y,group=tr.groupby("race_id",sort=False).size().to_numpy())
    return m.predict(fu[cols])
def base_score(f,c):
    x=f[c].copy()
    return x.fillna(x.groupby(f.race_id).transform("median")).fillna(0)
def run():
    days,audit=load()
    df=features(days)
    tr=df[df.date<TRAIN_END].copy()
    fu=df[df.date>=TRAIN_END].copy().reset_index(drop=True)
    cols=[c for c in df if c.startswith(("ctx_","individual_","history_","recent_","relative_","match_","line_"))]
    assert not any("odds" in c or "payout" in c for c in cols)
    assert tr.race_id.nunique()>10000
    groups={
       "ability":("ctx_","individual_","history_overall_"),
       "dominance":("ctx_","individual_","history_overall_","relative_"),
       "condition":("ctx_","history_","recent_","individual_"),
       "opponent":("ctx_","individual_","history_overall_","relative_","match_"),
       "line":("ctx_","individual_","history_overall_","relative_","line_"),
       "recent":("ctx_","recent_","history_overall_","relative_history_","relative_recent_"),
       "all":("ctx_","individual_","history_","recent_","relative_","match_","line_")}
    prob={};raw={}
    for label,col,scale in [("score_baseline","individual_score",.2),("winrate_baseline","individual_win_rate",.04),("history_baseline","history_overall_rate",4)]:
        raw[label]=base_score(fu,col)*scale
        prob[label]=normrace(fu,raw[label])
    for group,prefix in groups.items():
        use=[c for c in cols if c.startswith(prefix)]
        for algo,fn in (("softmax",softmax_model),("binary",binmodel),("rank",rankmodel)):
            name=group+"_"+algo
            raw[name]=pd.Series(fn(tr,fu,use),index=fu.index)
            prob[name]=normrace(fu,raw[name])
            print("trained",name,"features",len(use),flush=True)
    # A separate model for each race category, with explicit no-prediction for underrepresented categories.
    for category in ("cls","stage"):
        key="specialist_"+category
        vals=pd.Series(np.nan,index=fu.index)
        # Class is candidate-level in mixed-grade races; assign race category from the modal class.
        train_cat=tr.groupby("race_id")[category].transform(lambda x:x.mode().iloc[0])
        future_cat=fu.groupby("race_id")[category].transform(lambda x:x.mode().iloc[0])
        for cat in sorted(train_cat.unique()):
            a=tr[train_cat==cat];b=fu[future_cat==cat]
            if a.race_id.nunique()<500 or b.empty:continue
            vals.loc[b.index]=softmax_model(a,b,cols)
        raw[key]=vals
        prob[key]=normrace(fu,vals)
    for group in groups:
        key=group+"_ensemble"
        prob[key]=sum(prob[group+"_"+a] for a in ("softmax","binary","rank"))/3
        raw[key]=np.log(prob[key].clip(1e-12))
    prob["global_ensemble"]=sum(prob[g+"_ensemble"] for g in groups)/len(groups)
    raw["global_ensemble"]=np.log(prob["global_ensemble"].clip(1e-12))
    # Pre-declared selection rules. No payout anywhere in this stage.
    rows=[];specs=[]
    race_meta=fu.groupby("race_id").agg(date=("date","first"),stage=("stage","first"),cls=("cls",lambda x:x.mode().iloc[0]),grade=("grade","first"))
    nval=int(((race_meta.date>=GATE_END)&(race_meta.date<VAL_END)).sum())
    for name,p in prob.items():
        d=fu[["race_id","date","car","name","y"]+cols].copy()
        d["p"]=p;d=d[d.p.notna()]
        ranked=d.sort_values(["race_id","p","car"],ascending=[True,False,True])
        top=ranked.drop_duplicates("race_id").copy()
        second=ranked.groupby("race_id").p.nth(1)
        top["gap"]=top.p.to_numpy()-second.to_numpy()
        ent=-(d.p*np.log(d.p.clip(1e-12))).groupby(d.race_id).sum()
        top["entropy"]=top.race_id.map(ent)
        top["raw_score"]=raw[name].loc[top.index]
        gates=["p","gap","raw_score"]
        if not name.endswith("_baseline"):
            gate_cols=cols+["p","gap","entropy","raw_score"]
            g=top[top.date<GATE_END]
            if len(g)>500:
                gm=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,learning_rate=.055,
                   min_samples_leaf=60,l2_regularization=7,early_stopping=False,random_state=305)
                gm.fit(g[gate_cols],g.y)
                top["gate"]=gm.predict_proba(top[gate_cols])[:,1];gates.append("gate")
        top=top[["race_id","date","car","name","y"]+gates].copy()
        top=top.merge(race_meta.drop(columns="date"),left_on="race_id",right_index=True,validate="one_to_one")
        for gate in gates:
            val=top[(top.date>=GATE_END)&(top.date<VAL_END)]
            for c in COVER:
                k=math.ceil(nval*c)
                if c==1:threshold=-float("inf")
                elif len(val)<k:continue
                else:threshold=float(val[gate].nlargest(k).min())
                key=f"{name}/{gate}/{c:g}"
                sel=top[(top.date>=GATE_END)&(top[gate]>=threshold)].copy()
                if sel.empty:continue
                sel["method"]=key
                sel["confidence"]=sel[gate]
                rows.append(sel[["method","race_id","date","car","name","y","stage","cls","grade","confidence"]])
                specs.append({"method":key,"threshold":threshold if np.isfinite(threshold) else None,"target_coverage":c})
        print("frozen selections",name,flush=True)
    # Separate frozen prediction file. Payout audit only runs after this process exits.
    allrows=pd.concat(rows,ignore_index=True)
    assert not allrows.duplicated(["method","race_id"]).any()
    allrows.to_csv(OUT/"frozen_predictions.csv.gz",index=False,compression="gzip")
    race_meta.to_csv(OUT/"race_universe.csv.gz",compression="gzip")
    (OUT/"prediction_protocol.json").write_text(json.dumps({"audit":dict(audit),"models":list(prob),
       "methods":specs,"train_end":TRAIN_END,"gate_end":GATE_END,"validation_end":VAL_END,
       "odds_used":False,"payout_used":False,"train_races":tr.race_id.nunique(),"validation_races":nval},
       ensure_ascii=False,indent=2))
    print("FROZEN",len(specs),"methods",len(allrows),"decisions",flush=True)
if __name__=="__main__":run()
