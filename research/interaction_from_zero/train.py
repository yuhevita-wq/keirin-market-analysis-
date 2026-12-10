"""Fresh observational study; no historical models, tickets or ROI logic."""
import os, json, zipfile, re, unicodedata, collections, random, copy, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

OUT=Path("interaction-study-output"); OUT.mkdir(exist_ok=True)
torch.set_num_threads(min(4,os.cpu_count() or 1))
SEED=713; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
NUM="age term gear score s_count b_count nige_count makuri_count sashi_count mark_count first_count second_count third_count outside_count win_rate top2_rate top3_rate".split()
CAT=["class","style","track","meeting_grade","race_type"]
COL=set(NUM+CAT+["race_id","race_date","car_no","player_name","prefecture","source_rider_id","line_id","line_position","line_size","predicted_line_formation","line_status","finish_position","finish_text","last200","margin","entry_count"])
ROOTS=["2023","2024","2025","2026_h1","2026_future_block1","a_class_12","a3_challenge","girls_universe","rider_condition_2026_backfill","rider_condition_gap_2026","unarchived_races_v1","grade_races"]
audit={"sources":[],"errors":[],"excluded":collections.Counter(),"limitations":["encrypted releases not decrypted","historical card/line as-of not independently verified","rider identity name/prefecture/term provisional","no physical trajectory or power data","complete numeric finishes only; non-finishes audited not silently ranked","market excluded from primary mechanism model; no ticket generation"]}
def norm(v):
    return unicodedata.normalize("NFKC",str(v or "")).strip()
def read(f, compressed=False):
    d=pd.read_csv(f,dtype=str,keep_default_na=False,encoding="utf-8-sig",usecols=lambda c:c in COL,compression="gzip" if compressed else None)
    if not {"race_id","car_no"} <= set(d) and "race_id" not in d: raise ValueError("missing race key")
    d["race_id"]=d.race_id.str.strip()
    if "car_no" in d: d["car_no"]=pd.to_numeric(d.car_no,errors="coerce")
    return d
def readpath(p): return read(p,str(p).endswith(".gz"))
def groups():
    for root in ROOTS:
        for p in sorted((Path("data")/root).rglob("entries.csv*")):
            if p.name not in ("entries.csv","entries.csv.gz"): continue
            def lookup(n):
                return next((p.parent/x for x in (n+".csv",n+".csv.gz") if (p.parent/x).exists()),None)
            r=lookup("results"); c=lookup("races")
            yield str(p.parent),lambda p=p:readpath(p), (lambda r=r:readpath(r)) if r else None,(lambda c=c:readpath(c)) if c else None
    for z in sorted(Path("data/grade_races").rglob("*.zip")):
        try:
            with zipfile.ZipFile(z) as f:
                paths=f.namelist()
                for e in paths:
                    if Path(e).name not in ("entries.csv","entries.csv.gz"): continue
                    def member(n):
                        return next((str(Path(e).parent/x) for x in (n+".csv",n+".csv.gz") if str(Path(e).parent/x) in paths),None)
                    def get(n,z=z):
                        with zipfile.ZipFile(z) as f: return read(f.open(n),n.endswith(".gz"))
                    r=member("results"); c=member("races")
                    yield str(z)+":"+str(Path(e).parent),lambda e=e:get(e), (lambda r=r:get(r)) if r else None,(lambda c=c:get(c)) if c else None
        except Exception as exc: audit["errors"].append([str(z),str(exc)])
def load():
    chunks=[]; sources=[]
    for source,fe,fr,fc in groups():
        a={"source":source}; audit["sources"].append(a)
        try:
            e=fe(); a["entry_rows"]=len(e); a["entry_races"]=e.race_id.nunique()
            if fr is None: a["status"]="missing_results"; continue
            r=fr(); a["result_rows"]=len(r)
            if "finish_position" not in r: a["status"]="missing_finish_position"; continue
            if fc:
                c=fc(); c=c.drop_duplicates("race_id")
                for k in ("race_date","track","meeting_grade","race_type","predicted_line_formation","line_status","entry_count"):
                    if k in c:
                        if k not in e: e[k]=e.race_id.map(c.set_index("race_id")[k])
                        else: e[k]=e[k].replace("",np.nan).fillna(e.race_id.map(c.set_index("race_id")[k]))
            for k in ("race_date","track","meeting_grade","race_type"):
                if k not in e and k in r: e[k]=e.race_id.map(r.drop_duplicates("race_id").set_index("race_id")[k])
            keys=["race_id","car_no"]
            ec=e.groupby("race_id").size(); rc=r.groupby("race_id").size()
            bad=set(e.loc[e.duplicated(keys,False)|e.car_no.isna(),"race_id"])|set(r.loc[r.duplicated(keys,False)|r.car_no.isna(),"race_id"])
            e=e[~e.race_id.isin(bad)]; r=r[~r.race_id.isin(bad)]
            m=e.merge(r[[k for k in keys+["finish_position","finish_text","last200","margin"] if k in r]],on=keys,how="inner",validate="one_to_one")
            m["finish_position"]=pd.to_numeric(m.finish_position,errors="coerce")
            mc=m.groupby("race_id").size()
            valid=mc.index[(mc==ec.reindex(mc.index))&(mc==rc.reindex(mc.index))&(mc>=2)&(mc<=20)]
            rank=m.groupby("race_id").finish_position.agg(["min","max","count"])
            good=rank.index[(rank["min"]==1)&(rank["max"]<=mc)&(rank["count"]==mc)]
            valid=valid.intersection(good)
            m=m[m.race_id.isin(valid)].copy()
            for k in ("entry_count","line_id","line_position","line_size"):
                if k not in m: m[k]=""
            if "predicted_line_formation" in m:
                for rid,g in m.groupby("race_id",sort=False):
                    if g.line_id.notna().all() and g.line_id.astype(str).str.len().gt(0).all(): continue
                    if "line_status" in g and norm(g.line_status.iloc[0]) not in ("published",""): continue
                    formation=norm(g.predicted_line_formation.iloc[0])
                    if not re.fullmatch(r"[0-9]+(?:-[0-9]+)*(?:/[0-9]+(?:-[0-9]+)*)*",formation): continue
                    lines=[list(map(int,x.split("-"))) for x in formation.split("/")]
                    flat=[x for line in lines for x in line]
                    if len(flat)!=len(g) or set(flat)!=set(g.car_no):continue
                    mapping={n:(i+1,j+1,len(line)) for i,line in enumerate(lines) for j,n in enumerate(line)}
                    m.loc[g.index,["line_id","line_position","line_size"]]=[mapping[int(n)] for n in g.car_no]
            for k in NUM+CAT+["player_name","prefecture","source_rider_id","race_date","last200"]:
                if k not in m: m[k]=""
            m["race_date"]=pd.to_datetime(m.race_date,errors="coerce")
            meeting_start=pd.to_datetime(m.race_id.str[2:10],format="%Y%m%d",errors="coerce")
            meeting_day=pd.to_numeric(m.race_id.str[10:12],errors="coerce")
            fallback=meeting_start+pd.to_timedelta(meeting_day.where(meeting_day>=1)-1,unit="D")
            m["race_date"]=m.race_date.fillna(fallback)
            bad_dates=m.race_date.isna()|(m.race_date!=fallback)
            a["date_mismatch_races"]=int(m.loc[bad_dates,"race_id"].nunique())
            m=m[~m.race_id.isin(m.loc[bad_dates,"race_id"])]
            for k in NUM+["line_id","line_position","line_size","last200"]:m[k]=pd.to_numeric(m[k],errors="coerce")
            m["source"]=source
            # No odds, predictions, result comments or outcome fields in inputs.
            m=m[["race_id","race_date","car_no","source","player_name","prefecture","source_rider_id","finish_position","last200","line_id","line_position","line_size"]+NUM+CAT]
            a["usable_races"]=m.race_id.nunique();a["status"]="read"
            a["unusable_races"]=a["entry_races"]-a["usable_races"]
            chunks.append(m)
        except Exception as exc: a["status"]="error";audit["errors"].append([source,repr(exc)])
    if not chunks:raise RuntimeError("no usable sources")
    d=pd.concat(chunks,ignore_index=True)
    d["row_quality"]=d[NUM+CAT+["player_name","line_id"]].replace("",np.nan).notna().sum(axis=1)
    # Preserve race-level completeness, reject conflicting finishes across copies.
    signatures=d.sort_values(["race_id","source","car_no"]).groupby(["race_id","source"],sort=False).apply(lambda g:tuple(zip(g.car_no,g.finish_position)),include_groups=False).rename("signature").reset_index()
    conflict=signatures.groupby("race_id").signature.nunique()
    conflict=set(conflict[conflict>1].index); audit["excluded"]["conflicting_result_races"]=len(conflict)
    d=d[~d.race_id.isin(conflict)]
    q=d.groupby(["race_id","source"]).row_quality.mean().reset_index()
    best=q.sort_values(["race_id","row_quality","source"],ascending=[True,False,True]).drop_duplicates("race_id")[["race_id","source"]]
    audit["duplicate_source_races"]=len(q)-len(best)
    d=d.merge(best,on=["race_id","source"],how="inner",validate="many_to_one")
    d=d.sort_values(["race_date","race_id","car_no"]).reset_index(drop=True)
    d["field"]=d.groupby("race_id").car_no.transform("size")
    d["class_group"]=d["class"].fillna("").map(norm).str[:1].replace("","unknown")
    # Same race may have mixed class labels: no artificial filter.
    d["identity"]=[norm(n).replace(" ","")+"|"+norm(p).replace(" ","")+"|"+str(t) if norm(n) not in ("","nan") and norm(p) not in ("","nan") and pd.notna(t) else "" for n,p,t in zip(d.player_name,d.prefecture,d.term)]
    d["verified_id"]=d.source_rider_id.fillna("").astype(str).str.strip()
    # A verified source ID is recorded for audit, provisional key is consistent across source eras.
    audit["race_count"]=d.race_id.nunique();audit["rider_rows"]=len(d)
    audit["coverage_by_year_class_field"]=[{"year":int(y),"class_group":str(c),"field":int(n),"races":int(v)} for (y,c,n),v in d.groupby([d.race_date.dt.year,"class_group","field"]).race_id.nunique().items()]
    audit["missing_by_column"]={k:int(d[k].replace("",np.nan).isna().sum()) for k in NUM+CAT+["line_id","line_position","last200","identity","verified_id"]}
    audit["races_with_complete_line"]=int(d.groupby("race_id").line_id.count().eq(d.groupby("race_id").size()).sum())
    # Weak cards (e.g. girls sample with only class) are audited, not treated as evidence of interaction.
    info=d[NUM].notna().sum(axis=1)
    usable=d.assign(ok=info>=3).groupby("race_id").ok.all()
    audit["excluded"]["inadequate_individual_covariates"]=int((~usable).sum())
    return d[d.race_id.isin(usable[usable].index)].copy()
def histories(d):
    stats={}; rows=[]
    for _,g in d.groupby("race_date",sort=True):
        for key in g.identity:
            count,avg=stats.get(key,(0,0.5)) if key else (0,0.5)
            rows.append((count,avg))
        for key,r,n in zip(g.identity,g.finish_position,g.field):
            if not key:continue
            count,avg=stats.get(key,(0,0.5))
            y=1-(r-1)/max(1,n-1)
            stats[key]=(count+1,0.92*avg+0.08*y)
    d[["history_n","history_ewma"]]=np.asarray(rows)
    d["history_n"]=np.log1p(d.history_n)
    return d
def build(d):
    dates=d.race_date
    train=dates<pd.Timestamp("2025-01-01")
    valid=(dates>=pd.Timestamp("2025-01-01"))&(dates<pd.Timestamp("2025-07-01"))
    test=dates>=pd.Timestamp("2025-07-01")
    if min(train.sum(),valid.sum(),test.sum())<100:raise RuntimeError("insufficient temporal split")
    numeric=NUM+["field","history_n","history_ewma"]
    def encode(keys):
        v=d[keys].astype(float).to_numpy()
        a=v[train]; med=np.nanmedian(a,axis=0);med=np.nan_to_num(med); sd=np.nanstd(a,axis=0);sd=np.where(np.isfinite(sd)&(sd>1e-6),sd,1.)
        return np.concatenate([np.clip(np.nan_to_num((v-med)/sd),-10,10),np.isnan(v)],axis=1).astype(np.float32)
    own=encode(numeric)
    for k in CAT:
        vals=d[k].fillna("").map(norm)
        vocab=sorted(set(vals[train])) # unseen category all-zero
        if vocab: own=np.concatenate([own,np.stack([(vals==v).to_numpy() for v in vocab],axis=1).astype(np.float32)],axis=1)
    role=encode(["line_position","line_size"])
    maxn=int(d.field.max()); N=d.race_id.nunique(); dim=own.shape[1]
    x=np.zeros((N,maxn,dim),np.float32); ro=np.zeros((N,maxn,role.shape[1]),np.float32)
    line=np.full((N,maxn),-1,np.int64); pos=np.full((N,maxn),-1,np.float32)
    ranks=np.zeros((N,maxn),np.float32); times=np.full((N,maxn),np.nan,np.float32); mask=np.zeros((N,maxn),bool)
    ids=np.full((N,maxn),"",object); meta=[]
    for a,(rid,g) in enumerate(d.groupby("race_id",sort=False)):
        ii=g.index.to_numpy(); n=len(ii)
        x[a,:n]=own[ii];ro[a,:n]=role[ii];line[a,:n]=g.line_id.fillna(-1).astype(int);pos[a,:n]=g.line_position.fillna(-1)
        ranks[a,:n]=g.finish_position;times[a,:n]=g.last200;mask[a,:n]=True;ids[a,:n]=g.identity
        meta.append((rid,str(g.race_date.iloc[0].date()),"/".join(sorted(set(g.class_group))),n,str(g.track.iloc[0]),str(g.meeting_grade.iloc[0]),str(g.race_type.iloc[0]),bool((g.line_id.notna()).all())))
    return tuple(map(torch.from_numpy,(x,ro,line,pos,ranks,times,mask))),pd.DataFrame(meta,columns=["race_id","date","class","field","track","grade","race_type","line_complete"]),ids
class Net(nn.Module):
    def __init__(self,dim,rd,mode):
        super().__init__();self.mode=mode
        self.enc=nn.Sequential(nn.Linear(dim,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.base=nn.Linear(24,1)
        self.ctx=nn.Sequential(nn.Linear(24*2+rd,48),nn.SiLU(),nn.Linear(48,1))
        # Receiver i and sender j; shared network, no forced signs or line effect.
        self.rel=nn.Sequential(nn.Linear(24*2+rd*2+4,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,x,ro,line,pos,mask,return_message=False):
        h=self.enc(x); s=self.base(h).squeeze(-1);B,N,_=h.shape
        pair=mask[:,:,None]&mask[:,None,:]&~torch.eye(N,dtype=torch.bool,device=x.device)[None]
        denom=pair.sum(-1).clamp_min(1)
        if self.mode!="individual":
            avg=(h[:,None,:,:]*pair[:,:,:,None]).sum(2)/denom[:,:,None]
            s=s+self.ctx(torch.cat([h,avg,ro],-1)).squeeze(-1)
        msg=torch.zeros((B,N,N),device=x.device)
        if self.mode=="interaction":
            hi=h[:,:,None,:].expand(-1,-1,N,-1); hj=h[:,None,:,:].expand(-1,N,-1,-1)
            ri=ro[:,:,None,:].expand(-1,-1,N,-1);rj=ro[:,None,:,:].expand(-1,N,-1,-1)
            known=(line[:,:,None]>=0)&(line[:,None,:]>=0)
            same=known&(line[:,:,None]==line[:,None,:])
            delta=torch.where(same,pos[:,None,:]-pos[:,:,None],0.)
            feats=torch.stack([known.float(),same.float(),(delta==1).float(),(delta==-1).float()],-1)
            raw=self.rel(torch.cat([hi,hj,ri,rj,feats],-1)).squeeze(-1)
            msg=raw*pair/denom[:,:,None]
            s=s+msg.sum(-1)
        return (s,msg) if return_message else s
def loss_rank(score,ranks,mask):
    valid=mask[:,:,None]&mask[:,None,:]&(ranks[:,:,None]<ranks[:,None,:])
    diff=score[:,:,None]-score[:,None,:]
    l=F.softplus(-diff)*valid
    return (l.sum((1,2))/valid.sum((1,2)).clamp_min(1)).mean()
def fit(data,train,val,mode,target="rank"):
    x,ro,line,pos,ranks,times,mask=data;torch.manual_seed(SEED)
    net=Net(x.shape[-1],ro.shape[-1],mode)
    opt=torch.optim.AdamW(net.parameters(),lr=0.002,weight_decay=0.005)
    def objective(s,r,t,m):
        if target=="rank":return loss_rank(s,r,m)
        good=m&torch.isfinite(t)&(t>=8)&(t<=25)
        return ((s-(torch.nan_to_num(t,nan=12.)-12.))**2*good).sum()/good.sum().clamp_min(1)
    best=None;bestloss=float("inf");curve=[];stale=0
    for epoch in range(24):
        net.train(); losses=[]
        for ix in np.array_split(np.random.default_rng(SEED+epoch).permutation(train),max(1,math.ceil(len(train)/256))):
            ix=torch.as_tensor(ix);s=net(x[ix],ro[ix],line[ix],pos[ix],mask[ix])
            l=objective(s,ranks[ix],times[ix],mask[ix]);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();losses.append(float(l))
        net.eval(); ls=[]
        with torch.no_grad():
            for ix in np.array_split(val,max(1,math.ceil(len(val)/512))):
                ix=torch.as_tensor(ix);ls.append((float(objective(net(x[ix],ro[ix],line[ix],pos[ix],mask[ix]),ranks[ix],times[ix],mask[ix])),len(ix)))
        vl=sum(v*n for v,n in ls)/sum(n for v,n in ls)
        curve.append({"epoch":epoch+1,"train":float(np.mean(losses)),"validation":vl})
        print(mode,target,curve[-1],flush=True)
        if vl<bestloss-1e-5:bestloss=vl;best=copy.deepcopy(net.state_dict());stale=0
        else:stale+=1
        if stale>=5:break
    net.load_state_dict(best);net.eval()
    torch.save(net.state_dict(),OUT/(target+"-"+mode+".pt"))
    return net,curve
def predict(net,data,idx):
    x,ro,line,pos,ranks,times,mask=data
    scores=[];messages=[]
    with torch.no_grad():
        for ix in np.array_split(idx,max(1,math.ceil(len(idx)/512))):
            ix=torch.as_tensor(ix);s,m=net(x[ix],ro[ix],line[ix],pos[ix],mask[ix],True)
            scores.append(s.numpy());messages.append(m.numpy())
    return np.concatenate(scores),np.concatenate(messages)
def rank_metrics(s,r,m):
    good=m[:,:,None]&m[:,None,:]&(r[:,:,None]<r[:,None,:])
    df=s[:,:,None]-s[:,None,:]
    loss=(np.logaddexp(0,-df)*good).sum((1,2))/np.maximum(1,good.sum((1,2)))
    acc=(((df>0)+0.5*(df==0))*good).sum((1,2))/np.maximum(1,good.sum((1,2)))
    sw=np.where(m,s,-1e9);p=np.exp(sw-sw.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    w=(r==1)&m
    winloss=-np.log(np.maximum(1e-15,(p*w).sum(1)))
    winner=w[np.arange(len(s)),sw.argmax(1)]
    return {"pair_logloss":loss,"pair_accuracy":acc,"winner_logloss":winloss,"winner_accuracy":winner.astype(float)}
def compare(a,b,meta):
    # Paired date-cluster bootstrap; no assumption of independent races on same day.
    dif=np.asarray(a)-np.asarray(b);agg=pd.DataFrame({"date":meta.date,"d":dif}).groupby("date").d.agg(["sum","count"]).to_numpy()
    rng=np.random.default_rng(SEED);boot=[]
    for _ in range(1000):
        z=agg[rng.integers(0,len(agg),len(agg))];boot.append(z[:,0].sum()/z[:,1].sum())
    return {"mean":float(dif.mean()),"ci95":np.quantile(boot,[.025,.975]).tolist(),"dates":len(agg)}
def main():
    d=histories(load()).reset_index(drop=True)
    data,meta,ids=build(d)
    train=np.flatnonzero(meta.date<"2025-01-01");val=np.flatnonzero((meta.date>="2025-01-01")&(meta.date<"2025-07-01"));test=np.flatnonzero(meta.date>="2025-07-01")
    audit["split"]={"train":len(train),"validation":len(val),"test":len(test)}
    audit["training_races"]=len(meta)
    (OUT/"inventory.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2,default=str))
    print("inventory",audit["split"],"races",len(meta),"errors",len(audit["errors"]),flush=True)
    meta.to_csv(OUT/"race_manifest.csv.gz",index=False)
    report={"definition":"relative predictive interactions, not physical or causal effects","split":audit["split"],"models":{},"comparisons":{}}
    ranks=data[4][test].numpy();times=data[5][test].numpy();mask=data[6][test].numpy();tm=meta.iloc[test].reset_index(drop=True)
    results={}; messages=None
    for mode in ("individual","context","interaction"):
        model,curve=fit(data,train,val,mode)
        s,msg=predict(model,data,test)
        results[mode]=rank_metrics(s,ranks,mask)
        report["models"][mode]={"curve":curve,"test":{k:float(v.mean()) for k,v in results[mode].items()}}
        if mode=="interaction":messages=msg;np.savez_compressed(OUT/"heldout_interactions.npz",race_id=tm.race_id.to_numpy(dtype=str),car_mask=mask,latent_scores=s,receiver_sender_messages=msg)
    subsets={"all":np.ones(len(tm),bool),"2025_H2":tm.date.str.startswith("2025").to_numpy(),"2026":tm.date.str.startswith("2026").to_numpy(),"line_known":tm.line_complete.to_numpy(),"line_unknown":~tm.line_complete.to_numpy()}
    for col in ("class","field","grade","race_type","track"):
        for key in tm[col].unique():
            subsets[col+":"+str(key)]=tm[col].eq(key).to_numpy()
    for key,ix in subsets.items():
        if not ix.any():continue
        a=results["context"]["pair_logloss"][ix];b=results["interaction"]["pair_logloss"][ix]
        row={"races":int(ix.sum()),"individual":float(results["individual"]["pair_logloss"][ix].mean()),"context":float(a.mean()),"interaction":float(b.mean())}
        if ix.sum()>=100:row["interaction_improvement"]=compare(a,b,tm.loc[ix].reset_index(drop=True))
        report["comparisons"][key]=row
    # Pair messages are model-dependent and shift-invariant only after centering by race:
    # centered sender-removal contributions to relative scores, not individual causal effects.
    # Summarize sender and receiver associations separately by period; test repeatability.
    counts=collections.defaultdict(lambda:[0,0.,0.,0,0.,0.])
    for a in range(len(test)):
        n=int(mask[a].sum()); period="2025H2" if tm.date.iloc[a]<"2026-01-01" else "2026"
        mat=messages[a,:n,:n]; mat=mat-mat.mean(axis=0,keepdims=True)
        for i in range(n):
            key=ids[test[a],i]
            if not key:continue
            outgoing=np.delete(mat[:,i],i);incoming=np.delete(mat[i,:],i)
            v=counts[(period,key)]
            v[0]+=len(outgoing);v[1]+=np.maximum(outgoing,0).sum();v[2]+=np.minimum(outgoing,0).sum()
            v[3]+=len(incoming);v[4]+=np.abs(incoming).sum();v[5]+=incoming.sum()
    effect=pd.DataFrame([{"period":p,"provisional_identity":k,"out_n":v[0],"out_positive":v[1]/v[0],"out_negative":v[2]/v[0],"in_n":v[3],"in_abs":v[4]/v[3],"in_signed":v[5]/v[3]} for (p,k),v in counts.items() if v[0]],columns=["period","provisional_identity","out_n","out_positive","out_negative","in_n","in_abs","in_signed"])
    effect.to_csv(OUT/"exploratory_effects.csv.gz",index=False)
    aa=effect[(effect.period=="2025H2")&(effect.out_n>=30)].set_index("provisional_identity");bb=effect[(effect.period=="2026")&(effect.out_n>=30)].set_index("provisional_identity")
    common=aa.index.intersection(bb.index)
    report["effect_repeatability"]={"shared_riders":len(common),"minimum_pair_observations_per_period":30,"spearman":{k:(float(aa.loc[common,k].corr(bb.loc[common,k],method="spearman")) if len(common)>2 else None) for k in ("out_positive","out_negative","in_abs","in_signed")},"warning":"model decomposition is not unique; associations may reflect role and opponent composition"}
    # Independent endpoint: individual last-200m time (not true whole-race performance).
    good=(data[5].isfinite()&(data[5]>=8)&(data[5]<=25)&data[6]).sum(1).numpy()>0
    if min(good[train].sum(),good[val].sum(),good[test].sum())>=500:
        tt=test[good[test]]; gt=data[5][tt].numpy();gm=data[6][tt].numpy()&np.isfinite(gt)&(gt>=8)&(gt<=25)
        err={}
        for mode in ("context","interaction"):
            net,curve=fit(data,train[good[train]],val[good[val]],mode,"last200")
            s,_=predict(net,data,tt);err[mode]=np.where(gm,(s+12-gt)**2,0).sum(1)/gm.sum(1)
            report["models"]["last200_"+mode]={"curve":curve,"test_race_mean_mse":float(err[mode].mean()),"races":len(tt)}
        report["last200_comparison"]=compare(err["context"],err["interaction"],meta.iloc[tt].reset_index(drop=True))
    else:report["last200_comparison"]="insufficient verified numeric observations"
    (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=True))
    print(json.dumps({"models":{k:{a:b for a,b in v.items() if a!="curve"} for k,v in report["models"].items()},"all":report["comparisons"]["all"],"effect_repeatability":report["effect_repeatability"],"last200":report["last200_comparison"]},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
