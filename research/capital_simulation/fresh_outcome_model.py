"""Phase 15: new outcome-only neural models from raw racecards.
No prior forecasts, ticket rules, gates, odds or money enter training or model selection.
Use all audited eligible races rather than requiring odds to exist.
Historical accounting only, no live wagering or deployment.
"""
from reach_policy import load,ROOT
from pathlib import Path
from collections import defaultdict
import gzip,json,hashlib,itertools,copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
OUT=Path("capital-fresh-model-results")
N=9
TRIP=np.array(list(itertools.permutations(range(N),3)),np.int64)
I,J,K=TRIP.T
def pack(rows,mu,sd):
    n=len(rows);x=np.zeros((n,N,25),np.float32);valid=np.zeros((n,N),bool)
    line=np.full((n,N),-1,np.int64);pos=np.zeros((n,N),np.float32);size=pos.copy()
    y=np.zeros(n,np.int64)
    for t,(day,dt,rid,card,pay) in enumerate(rows):
        cars,v,lines=card;k=len(cars);valid[t,:k]=True
        m=~np.isfinite(v)
        x[t,:k,:12]=np.clip((np.where(m,mu,v)-mu)/sd,-8,8)
        x[t,:k,12:24]=m
        x[t,:k,24]=np.array(cars)/9
        ix={c:i for i,c in enumerate(cars)}
        for g,l in enumerate(lines):
            for p,c in enumerate(l):line[t,ix[c]]=g;pos[t,ix[c]]=p/8;size[t,ix[c]]=len(l)/9
        finish=tuple(ix[c] for c in next(iter(pay["3連単"])))
        y[t]=np.flatnonzero(np.all(TRIP==finish,axis=1))[0]
    return tuple(torch.from_numpy(a) for a in (x,valid,line,pos,size,y))
class Net(nn.Module):
    def __init__(self,mode,h=48):
        super().__init__();self.mode=mode;self.h=h
        self.enc=nn.Sequential(nn.Linear(27 if mode=="line_attention" else 25,h),nn.GELU(),nn.Linear(h,h))
        self.ctx=nn.Sequential(nn.Linear(h*2,h),nn.GELU(),nn.Linear(h,h))
        if mode=="line_attention":
            self.q=nn.Linear(h,h);self.k=nn.Linear(h,h);self.v=nn.Linear(h,h)
            self.bias=nn.Sequential(nn.Linear(3,16),nn.GELU(),nn.Linear(16,1))
            self.mix=nn.Sequential(nn.Linear(2*h,h),nn.GELU(),nn.Linear(h,h))
            self.norm=nn.LayerNorm(h)
        self.unary=nn.Linear(h,3)
        if mode!="individual":
            self.pair=nn.Sequential(nn.Linear(2*h+(3 if mode=="line_attention" else 0),h),nn.GELU(),nn.Linear(h,3))
        self.register_buffer("idx",torch.from_numpy(TRIP))
    def forward(self,x,valid,line,pos,size):
        same=(line[:,:,None]==line[:,None,:]) & valid[:,:,None] & valid[:,None,:]
        rel=torch.stack([same.float(),(pos[:,:,None]-pos[:,None,:])*same.float(),size[:,:,None].expand(-1,-1,N)*same.float()],-1)
        if self.mode=="line_attention":x=torch.cat([x,pos.unsqueeze(-1),size.unsqueeze(-1)],-1)
        h=self.enc(x)
        if self.mode!="individual":
            context=(h*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
            h=h+self.ctx(torch.cat([h,context[:,None,:].expand_as(h)],-1))
        if self.mode=="line_attention":
            att=(self.q(h)@self.k(h).transpose(1,2))/self.h**.5+self.bias(rel).squeeze(-1)
            att=att.masked_fill(~valid[:,None,:],-1e9).softmax(-1)
            h=self.norm(h+self.mix(torch.cat([h,att@self.v(h)],-1)))
        u=self.unary(h);i,j,k=self.idx.T
        # One normalized distribution over all feasible ordered podiums.
        z=u[:,i,0]+u[:,j,1]+u[:,k,2]
        if self.mode!="individual":
            a=h[:,:,None,:].expand(-1,-1,N,-1);b=h[:,None,:,:].expand(-1,N,-1,-1)
            inp=torch.cat([a,b,rel],-1) if self.mode=="line_attention" else torch.cat([a,b],-1)
            pair=self.pair(inp)
            z=z+pair[:,i,j,0]+pair[:,i,k,1]+pair[:,j,k,2]
        return z.masked_fill(~(valid[:,i]&valid[:,j]&valid[:,k]),-1e9)
def predictions(model,data):
    model.eval();out=[]
    with torch.no_grad():
        for t in range(0,len(data[-1]),256):
            z=model(*[a[t:t+256] for a in data[:-1]])
            out.append(z.softmax(-1).cpu().numpy())
    return np.concatenate(out)
def train(mode,train,dev,seed):
    torch.manual_seed(seed)
    model=Net(mode);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.003)
    best=None;bestloss=float("inf");stale=0
    for ep in range(35):
        model.train();losses=[]
        for ix in torch.randperm(len(train[-1])).split(128):
            z=model(*[a[ix] for a in train[:-1]])
            loss=F.cross_entropy(z,train[-1][ix]);opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
        p=predictions(model,dev);v=float(-np.log(np.maximum(p[np.arange(len(p)),dev[-1].numpy()],1e-30)).mean())
        print("FRESH_EPOCH",mode,seed,ep+1,float(np.mean(losses)),v,flush=True)
        if v<bestloss-1e-5:bestloss=v;best=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if stale>=6:break
    model.load_state_dict(best)
    return model,bestloss
def linecodes(data):
    l=data[2].numpy();a,b,c=l[:,I],l[:,J],l[:,K]
    return (a==b).astype(int)+2*(a==c).astype(int)+4*(b==c).astype(int)
def report(p,data,mask=None):
    y=data[-1].numpy();c=linecodes(data)
    if mask is not None:p,y,c=p[mask],y[mask],c[mask]
    if len(y)==0:return {"races":0}
    idx=np.arange(len(y));actual=c[idx,y]
    q=np.column_stack([np.sum(p*(c==j),axis=1) for j in (7,1,2,4,0)])
    ly=np.array([{7:0,1:1,2:2,4:3,0:4}[k] for k in actual])
    top=np.argsort(-p,axis=1,kind="stable")[:,:4]
    h=np.any(top==y[:,None],axis=1)
    first=np.stack([p[:,I==j].sum(1) for j in range(N)],axis=1)
    f=I[y]
    return dict(races=len(y),trifecta_logloss=float(-np.log(np.maximum(p[idx,y],1e-30)).mean()),
        line_logloss=float(-np.log(np.maximum(q[idx,ly],1e-30)).mean()),
        line_accuracy=float(np.mean(q.argmax(1)==ly)),winner_accuracy=float(np.mean(first.argmax(1)==f)),
        top4_coverage=float(h.mean()),top4_predicted=float(np.take_along_axis(p,top,1).sum(1).mean()),
        line_classes={str(j):{"actual":int((ly==j).sum()),"predicted_probability":float(q[:,j].mean()),
          "brier":float(np.mean((q[:,j]-(ly==j))**2))} for j in range(5)})
def market_books(rows):
    by={r[2]:i for i,r in enumerate(rows)};out=np.zeros((len(rows),len(TRIP)),np.float32);mask=np.zeros(len(rows),bool)
    audit=json.loads((ROOT/"data/audits/odds_only_export.json").read_text())
    for year in (2025,2026):
        file=ROOT/f"data/odds_only/odds_{year}.jsonl.gz"
        with file.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==audit["years"][str(year)]["sha256"]
        with gzip.open(file,"rt") as f:
            for line in f:
                b=json.loads(line);rid=str(b["race_id"])
                if rid not in by:continue
                r=by[rid];n=len(rows[r][3][0]);valid=np.all(TRIP<n,axis=1)
                keys=["-".join(str(c+1) for c in t) for t in TRIP[valid]]
                try:
                    book=b["odds"]["3連単"]
                    if set(keys)!=set(book):continue
                    price=np.array([float(book[k]) for k in keys])
                    if not np.isfinite(price).all() or price.min()<1:continue
                except (KeyError,TypeError,ValueError):continue
                q=1/price;out[r,valid]=q/q.sum();mask[r]=True
    return out,mask
def accounting(rows,p,mask=None):
    # Diagnostic: fixed four most probable outcomes, irrespective of odds.
    # Money is only accessed here, after fitting and model selection.
    selected=np.ones(len(rows),bool) if mask is None else mask
    paid=[];days=defaultdict(int)
    for row,pr,ok in zip(rows,p,selected):
        if not ok:continue
        ids=np.argsort(-pr,kind="stable")[:4]
        cash=sum(row[4]["3連単"].get(tuple(int(c)+1 for c in TRIP[i]),0) for i in ids)
        paid.append(cash);days[row[0]]+=cash-400
    a=np.array(paid,np.int64)
    if not len(a):return {"races":0}
    path=np.r_[0,np.cumsum(a-400)];dd=np.maximum.accumulate(path)-path
    run=longest=0
    for v in a:run=run+1 if v==0 else 0;longest=max(longest,run)
    return dict(races=len(a),stake=int(len(a)*400),payout=int(a.sum()),roi=float(a.mean()/400),
        net=int(path[-1]),hit_rate=float((a>0).mean()),max_drawdown_yen=int(dd.max()),
        max_cumulative_deficit_yen=int(-path.min()),worst_day_yen=int(min(days.values())),longest_zero_payout_streak=longest)
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True);rows,audit,cov=load()
    blocks=[[r for r in rows if lo<=r[0]<hi] for lo,hi in (
       ("2025-01-01","2025-10-01"),("2025-10-01","2026-01-01"),
       ("2026-01-01","2026-07-01"),("2026-07-01","2026-11-01"))]
    print("FRESH_SPLITS",list(map(len,blocks)),flush=True)
    raw=np.concatenate([r[3][1] for r in blocks[0]])
    mu=np.nanmedian(raw,axis=0);mu=np.nan_to_num(mu)
    sd=np.maximum(np.nanstd(raw,axis=0),.01);sd=np.nan_to_num(sd,nan=1.)
    data=[pack(b,mu,sd) for b in blocks]
    models={};losses={}
    for mode in ("individual","field_interaction","line_attention"):
        model,loss=train(mode,data[0],data[1],15)
        models[mode]=model;losses[mode]=loss
    chosen=min(losses,key=losses.get)
    print("FRESH_CHOICE",json.dumps({"selected":chosen,"validation":losses}),flush=True)
    results={};all_predictions={}
    # Predictions are fully frozen before seeing market or financial results.
    for j,label in ((1,"2025_Q4"),(2,"2026_H1"),(3,"2026_H2_available")):
        if not blocks[j]:continue
        all_predictions[label]={k:predictions(m,data[j]) for k,m in models.items()}
        results[label]={"all":{k:report(p,data[j]) for k,p in all_predictions[label].items()}}
        print("FRESH_PREDICTION",label,json.dumps(results[label]),flush=True)
    # Final odds never entered the model or model-selection pipeline.
    for j,label in ((1,"2025_Q4"),(2,"2026_H1"),(3,"2026_H2_available")):
        if label not in results:continue
        books,mask=market_books(blocks[j]);pp=all_predictions[label]
        results[label]["matched_market"]={k:report(p,data[j],mask) for k,p in pp.items()}
        results[label]["matched_market"]["raw_market"]=report(books,data[j],mask)
        results[label]["accounting"]={k:accounting(blocks[j],p) for k,p in pp.items()}
        results[label]["matched_accounting"]={k:accounting(blocks[j],p,mask) for k,p in pp.items()}
        results[label]["matched_accounting"]["raw_market"]=accounting(blocks[j],books,mask)
        print("FRESH_EVALUATION",label,json.dumps(results[label]),flush=True)
    torch.save({"mode":chosen,"state_dict":models[chosen].state_dict(),"mu":mu.tolist(),"sd":sd.tolist()},OUT/"outcome_model.pt")
    (OUT/"summary.json").write_text(json.dumps(dict(status="COMPLETE",research_only=True,real_wagers=False,
        training_uses_odds=False,training_uses_payout_amount=False,prior_model_used=False,chosen=chosen,
        validation_logloss=losses,results=results,audit=audit,
        limitations=["finish tuple recovered from settled result keys; amount never used as target",
        "raw loader excludes incomplete or inconsistent settled results",
        "raw rider features and published lines only; no in-race positions, no causal claims",
        "single seed per model; no proof of superiority without new independent holdout",
        "2026 H1 repeatedly inspected; H2 available subset not necessarily pristine",
        "top4 probability accounting diagnostic not an optimized selection or buying policy",
        "market quotes retrospective and snapshot timing unverified",
        "no production changes"]),ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
