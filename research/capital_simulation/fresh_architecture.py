"""Phase 16: independent architecture search, outcome-only supervision.
Compare freshly initialized phase15 architecture against new graph and
hierarchical autoregressive architectures, across two fixed seeds each.
No odds, prior model outputs, payout amounts or return-based model selection.
Historical accounting only, no deployment or real wagers.
"""
from fresh_outcome_model import pack,Net,predictions,report,market_books,accounting,load,TRIP,N
from pathlib import Path
import copy,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
OUT=Path("capital-fresh-architecture-results")
SEEDS=(15,29)
MODES=("line_attention","graph_joint","hierarchy_autoregressive")
def mlp(n,h,out):
    return nn.Sequential(nn.Linear(n,h),nn.GELU(),nn.Linear(h,out))
class GraphNet(nn.Module):
    def __init__(self,mode,h=48):
        super().__init__();self.mode=mode;self.h=h
        self.enc=mlp(27,h,h)
        self.local=nn.ModuleList([mlp(3*h,h,h) for _ in range(2)])
        self.global_mix=nn.ModuleList([mlp(3*h,h,h) for _ in range(2)])
        self.norm=nn.ModuleList([nn.LayerNorm(h) for _ in range(2)])
        self.line_role=mlp(h+2,h,h)
        self.unary=nn.Linear(h,3)
        self.pair=mlp(2*h+3,h,3)
        self.third_context=mlp(2*h+3,h,h)
        self.third_key=nn.Linear(h,h)
        self.register_buffer("idx",torch.from_numpy(TRIP))
    def forward(self,x,valid,line,pos,size):
        same=(line[:,:,None]==line[:,None,:])&valid[:,:,None]&valid[:,None,:]
        diag=torch.eye(N,device=x.device,dtype=torch.bool)[None]
        local=same&~diag
        other=~same&valid[:,:,None]&valid[:,None,:]
        rel=torch.stack([same.float(),(pos[:,:,None]-pos[:,None,:])*same.float(),
                         size[:,:,None].expand(-1,-1,N)*same.float()],-1)
        h=self.enc(torch.cat([x,pos[...,None],size[...,None]],-1))
        # Share transformations across riders, irrespective of line labels.
        # Hierarchical mode weights other-line means equally, not by size.
        for l,g,norm in zip(self.local,self.global_mix,self.norm):
            line_mean=(same.float()@h)/same.sum(-1,keepdim=True).clamp_min(1)
            local_mean=(local.float()@h)/local.sum(-1,keepdim=True).clamp_min(1)
            z=l(torch.cat([h,line_mean,local_mean],-1))
            if self.mode=="hierarchy_autoregressive":
                node_line=self.line_role(torch.cat([line_mean,pos[...,None]*0,size[...,None]],-1))
                w=other.float()/((size[:,None,:]*9).clamp_min(1))
                other_mean=(w@node_line)/w.sum(-1,keepdim=True).clamp_min(1e-6)
            else:
                other_mean=(other.float()@h)/other.sum(-1,keepdim=True).clamp_min(1)
            field=(h*valid[...,None]).sum(1)/valid.sum(1,keepdim=True)
            h=norm(h+z+g(torch.cat([h,other_mean,field[:,None,:].expand_as(h)],-1)))
        u=self.unary(h);i,j,k=self.idx.T
        a=h[:,:,None,:].expand(-1,-1,N,-1);b=h[:,None,:,:].expand(-1,N,-1,-1)
        pairinp=torch.cat([a,b,rel],-1);pair=self.pair(pairinp)
        feasible=valid[:,i]&valid[:,j]&valid[:,k]
        if self.mode=="graph_joint":
            z=u[:,i,0]+u[:,j,1]+u[:,k,2]+pair[:,i,j,0]+pair[:,i,k,1]+pair[:,j,k,2]
            return z.masked_fill(~feasible,-1e9)
        # Autoregressive factorization: P(first)P(second|first)
        # P(third|first,second), with invalid and repeated riders masked.
        # All 504 ordered outcomes enumerated for exact normalized output.
        first=u[:,:,0].masked_fill(~valid,-1e9).log_softmax(-1)
        second=(u[:,None,:,1]+pair[:,:,:,0]).masked_fill(~valid[:,None,:]|diag,-1e9).log_softmax(-1)
        context=self.third_context(pairinp)
        interaction=torch.einsum("bijh,bkh->bijk",context,self.third_key(h))/self.h**.5
        third=u[:,None,None,:,2]+pair[:,:,None,:,1]+pair[:,None,:,:,2]+interaction
        valid3=valid[:,None,None,:]&~diag[:,:,:,None].transpose(2,3)&~diag[:,None,:,:]
        third=third.masked_fill(~valid3,-1e9).log_softmax(-1)
        z=first[:,i]+second[:,i,j]+third[:,i,j,k]
        return z.masked_fill(~feasible,-1e9)
def nll(p,d):
    return float(-np.log(np.maximum(p[np.arange(len(p)),d[-1].numpy()],1e-30)).mean())
def train_new(mode,tr,dev,seed):
    torch.manual_seed(seed)
    m=Net("line_attention") if mode=="line_attention" else GraphNet(mode)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.003)
    best=None;bestval=float("inf");stale=0;best_epoch=0
    for ep in range(40):
        m.train();ll=[]
        for ix in torch.randperm(len(tr[-1])).split(128):
            z=m(*[a[ix] for a in tr[:-1]])
            loss=F.cross_entropy(z,tr[-1][ix]);opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();ll.append(float(loss.detach()))
        val=nll(predictions(m,dev),dev)
        if not np.isfinite(val):raise RuntimeError("nonfinite dev loss")
        print("ARCH_EPOCH",mode,seed,ep+1,float(np.mean(ll)),val,flush=True)
        if val<bestval-1e-5:bestval=val;best=copy.deepcopy(m.state_dict());stale=0;best_epoch=ep+1
        else:stale+=1
        if stale>=6:break
    m.load_state_dict(best)
    return m,{"seed":seed,"best_epoch":best_epoch,"validation_nll":bestval}
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True);rows,audit,cov=load()
    blocks=[[r for r in rows if lo<=r[0]<hi] for lo,hi in (
      ("2025-01-01","2025-10-01"),("2025-10-01","2026-01-01"),
      ("2026-01-01","2026-07-01"),("2026-07-01","2026-11-01"))]
    print("ARCH_SPLITS",list(map(len,blocks)),flush=True)
    raw=np.concatenate([r[3][1] for r in blocks[0]])
    mu=np.nan_to_num(np.nanmedian(raw,axis=0));sd=np.nan_to_num(np.maximum(np.nanstd(raw,axis=0),.01),nan=1.)
    data=[pack(b,mu,sd) for b in blocks];del raw
    # Sanity check all distributions, including masked invalid positions.
    with torch.no_grad():
        for mode in MODES:
            m=Net(mode) if mode=="line_attention" else GraphNet(mode)
            p=m(*[a[:8] for a in data[0][:-1]]).softmax(-1)
            valid=data[0][1][:8];i,j,k=torch.from_numpy(TRIP).T
            mask=valid[:,i]&valid[:,j]&valid[:,k]
            assert torch.allclose(p.sum(-1),torch.ones(len(p)),atol=1e-6)
            assert (p[~mask]==0).all()
            if mode=="hierarchy_autoregressive":
                z=m(*[a[:8] for a in data[0][:-1]])
                assert torch.allclose(z.exp().sum(-1),torch.ones(len(p)),atol=1e-5)
    models={};meta={};val={}
    for mode in MODES:
        models[mode]=[];meta[mode]=[]
        for seed in SEEDS:
            m,info=train_new(mode,data[0],data[1],seed)
            models[mode].append(m);meta[mode].append(info)
        p=np.mean([predictions(m,data[1]) for m in models[mode]],axis=0)
        val[mode]=nll(p,data[1])
        print("ARCH_SEEDS",mode,json.dumps(meta[mode]),val[mode],flush=True)
    chosen=min(val,key=val.get)
    print("ARCH_CHOICE",json.dumps({"chosen":chosen,"validation":val}),flush=True)
    results={};frozen={}
    for j,label in ((1,"2025_Q4"),(2,"2026_H1"),(3,"2026_H2_available")):
        if not blocks[j]:continue
        pp={};single={}
        for mode,mm in models.items():
            ps=[predictions(m,data[j]) for m in mm]
            pp[mode]=np.mean(ps,axis=0)
            single[mode]=[{"seed":s,**report(p,data[j])} for s,p in zip(SEEDS,ps)]
        frozen[label]=pp
        results[label]={"all":{k:report(p,data[j]) for k,p in pp.items()},"seeds":single}
        print("ARCH_PRED",label,json.dumps(results[label]),flush=True)
    # No feedback to model or selection after reading market or payout.
    for j,label in ((1,"2025_Q4"),(2,"2026_H1"),(3,"2026_H2_available")):
        if label not in results:continue
        book,mask=market_books(blocks[j]);pp=frozen[label]
        results[label]["matched_market"]={k:report(p,data[j],mask) for k,p in pp.items()}
        results[label]["matched_market"]["raw_market"]=report(book,data[j],mask)
        results[label]["accounting"]={k:accounting(blocks[j],p) for k,p in pp.items()}
        results[label]["matched_accounting"]={k:accounting(blocks[j],p,mask) for k,p in pp.items()}
        results[label]["matched_accounting"]["raw_market"]=accounting(blocks[j],book,mask)
        print("ARCH_EVAL",label,json.dumps({k:v for k,v in results[label].items() if k!="seeds"}),flush=True)
    torch.save(dict(mode=chosen,seeds=SEEDS,state_dicts=[m.state_dict() for m in models[chosen]],mu=mu.tolist(),sd=sd.tolist()),OUT/"model.pt")
    (OUT/"summary.json").write_text(json.dumps(dict(status="COMPLETE",research_only=True,real_wagers=False,
        training_uses_odds=False,training_uses_payout_amount=False,prior_model_weights_used=False,
        chosen=chosen,validation_nll=val,training=meta,results=results,audit=audit,
        limitations=["two seeds per architecture, same train period and reused holdouts; no independent proof",
          "all models freshly initialized, feature definitions and data loader reused",
          "graph pooling and autoregressive factorization are experimental architectural choices",
          "same-line relation is pre-race lineup, not measured motion or causal effect",
          "H2 has no matched odds in existing archive; no market comparison there",
          "top-four probability financial audit is not optimized race selection; no production changes"]),
          ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
