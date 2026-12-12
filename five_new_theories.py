"""Five distinct theory adaptations; historical research, never live betting.
Reuse only canonical data/geometry. Fit all target markets independently.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import argparse,itertools,json,time
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from scipy.stats import qmc,norm
import market_formulas as mf
import fifteen_theories as core
import ticket_specific_formulas as old

METHODS=("market","pcmc","frailty","icbt","multicalibration","decision_focused")
MIX=np.array([0.,.25,.5,.75,1.])
TH=(.75,.85,1.,1.15,1.35)
MODES=("atomic","coverage","utility")
CONFIGS=tuple(itertools.product(MODES,TH))
PRIMARY=mf.PERIODS[3:6];REFERENCE=mf.PERIODS[6:8]
EPS=1e-12
mf.Z=float(norm.isf(.05/(2*7*len(METHODS)*len(CONFIGS)*len(PRIMARY)*2)))
def log(x):return np.log(np.maximum(x,EPS))
def soft(x,axis=-1):return np.exp(x-logsumexp(x,axis=axis,keepdims=True))
def normp(x,m):return mf.cap(np.maximum(x,EPS),m)
def centered(x):return x-x.mean(0)
def stage_market(c,m):
    # Market-specific rider evidence: use market's native book, lifted only
    # to recover latent rider ordering for the rider-based theories.
    j=core.lift_book(c,m);ix=c["ix"];n=c["n"]
    return np.stack([np.bincount(ix[:,k],weights=j,minlength=n) for k in range(3)])
def role(c):
    u,lid=core.attrs(c)
    # Predeclared score tiers and tactical clusters, not posterior Bayesian clusters.
    strength=np.digitize(u[:,0],[-.5,.5])
    style=np.argmax(u[:,[2,3]],axis=1)
    cl=(strength*4+style*2+(u[:,9]>0)).astype(int)
    return u,lid,cl
def pair_features(c,m,kind):
    u,lid,cl=role(c);n=c["n"];s=stage_market(c,m)
    d=np.column_stack([u,log(s[0]),log(s[1]),log(s[2])])
    a=d[:,None,:];b=d[None,:,:]
    x=a-b
    if kind=="pcmc":
        same=(lid[:,None]==lid[None,:]).astype(float)
        x=np.concatenate([x,(same[:,:,None]*(a-b))[:,:,:5],
            (a[:,:,1]*b[:,:,3]-b[:,:,1]*a[:,:,3])[:,:,None],
            (a[:,:,2]*b[:,:,4]-b[:,:,2]*a[:,:,4])[:,:,None]],2)
    else:
        # Antisymmetric cluster-pair deviations beyond transitive skill.
        # A fixed cluster graph replaces the paper's Bayesian clustering.
        ids=np.arange(12);i,j=np.triu_indices(12,1)
        z=((cl[:,None,None]==i)&(cl[None,:,None]==j)).astype(float)-((cl[:,None,None]==j)&(cl[None,:,None]==i)).astype(float)
        x=np.concatenate([x,z],2)
    return np.clip(x,-15,15)
class PairFit:
    def __init__(self,m,kind):self.m=m;self.kind=kind;self.x=[];self.y=[];self.w=[]
    def add(self,row,c):
        n=c["n"];a,b=np.triu_indices(n,1);order=np.asarray(row["labels"]["finish_order"],int)-1
        pos=np.empty(n,int);pos[order]=np.arange(n)
        top=3 if self.m in ("wide","3renpuku","3rentan") else 2
        # Target-relevant comparisons: ordered vs unordered, and frame membership.
        keep=np.minimum(pos[a],pos[b])<top
        if self.m in ("wide","3renpuku","2shafuku","2wakufuku"):keep&=np.maximum(pos[a],pos[b])>=top
        if self.m.startswith("2waku"):
            same=np.array([mf.frame(int(i)+1)==mf.frame(int(j)+1) for i,j in zip(a,b)])
            keep&=~same
        a,b=a[keep],b[keep]
        if len(a)==0:return
        self.x.append(pair_features(c,self.m,self.kind)[a,b].astype(np.float32))
        self.y.append((pos[a]<pos[b]).astype(float))
        self.w.append(np.ones(len(a))/len(a))
    def fit(self):
        x=np.concatenate(self.x);y=np.concatenate(self.y);w=np.concatenate(self.w);self.x=[];self.y=[];self.w=[]
        w/=w.sum()
        def obj(b):
            z=x@b;p=expit(z);return float(w@(np.logaddexp(0,z)-y*z)+.008*(b@b)/2),x.T@(w*(p-y))+.008*b
        r=minimize(obj,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":70})
        if not np.isfinite(r.x).all():raise ValueError("pair fit")
        self.beta=r.x
        return {"converged":bool(r.success),"iterations":int(r.nit),"pair_comparisons":len(y),"coef":r.x.tolist()}
@lru_cache(None)
def subsets(n,k):
    if k==0:return np.arange(n)[None,:]
    return np.array(list(itertools.combinations(range(n),n-k)),int)
def choice(c,kind,theta):
    n=c["n"];ix=c["ix"];out=np.ones(len(ix));x=pair_features(c,theta.m,kind)
    win=expit(x@theta.beta);win=np.clip(win,1e-6,1-1e-6)
    # Rates i->j proportional to j beating i; stationary law on remaining set.
    for stage in range(3):
        ss=subsets(n,stage);w=win[ss[:,:,None],ss[:,None,:]]
        if kind=="pcmc":
            Q=w.transpose(0,2,1).copy()
            Q[:,np.arange(Q.shape[1]),np.arange(Q.shape[1])]=0
            Q-=np.eye(Q.shape[1])[None,:,:]*Q.sum(2)[:,:,None]
            A=Q.transpose(0,2,1).copy();A[:,-1,:]=1
            rhs=np.zeros(A.shape[:2]);rhs[:,-1]=1
            pp=np.linalg.solve(A,rhs[...,None])[...,0]
            if np.min(pp)<-1e-7:raise ValueError("negative stationary mass")
            pp=np.maximum(pp,EPS);pp/=pp.sum(1,keepdims=True)
        else:
            # ICBT-derived conditional choice; preserve pairwise nontransitivity.
            # Aggregate log pair-win odds against remaining rivals (not original ICBT ranking likelihood).
            util=np.log(w)-np.log1p(-w)
            pp=soft(util.sum(2)/max(w.shape[1]-1,1))
        lut=np.zeros((1<<n,n))
        mask=np.sum(1<<ss,axis=1)
        lut[mask[:,None],ss]=pp
        remain=(1<<n)-1
        if stage:remain=remain-np.sum(1<<ix[:,:stage],axis=1)
        out*=lut[remain,ix[:,stage]]
    return out/out.sum()
@lru_cache(None)
def shocks(l):
    u=qmc.Sobol(d=l,scramble=True,seed=921).random_base2(4)
    return norm.ppf(np.clip(u,1e-7,1-1e-7))
def frailty(c,m,sigma):
    # Shared lognormal line effect in latent exponential finish-time races.
    # No measured elapsed time available: competing-risk ordering adaptation.
    u,lid,cl=role(c);_,g=np.unique(lid,return_inverse=True)
    s=stage_market(c,m);ix=c["ix"];n=c["n"]
    w=np.exp(.7*log(s)+.3*u[:,0][None,:])
    w=w[None,:,:]*np.exp(sigma*shocks(int(g.max())+1)[:,None,g])
    a=w[:,0,ix[:,0]]/w[:,0,:].sum(1)[:,None]
    b=w[:,1,ix[:,1]]/np.maximum(w[:,1,:].sum(1)[:,None]-w[:,1,ix[:,0]],EPS)
    d=w[:,2,ix[:,2]]/np.maximum(w[:,2,:].sum(1)[:,None]-w[:,2,ix[:,0]]-w[:,2,ix[:,1]],EPS)
    j=(a*b*d).mean(0);return j/j.sum()
def predictors(c,m,pairs):
    out={}
    for kind,theta in pairs.items():out[kind]=core.project(c,choice(c,kind,theta),m)
    for sigma in (0.,.35,.7,1.2):out["frailty"+str(sigma)]=core.project(c,frailty(c,m,sigma),m)
    return out

def target_features(c,m):
    q=c["p"][m];k,ix,g,cm=old.layout(c["n"],m);u,lid,cl=role(c);a=u[ix]
    ordered=m in ("2shatan","3rentan","2wakutan")
    feat=a.reshape(len(ix),-1) if ordered else np.column_stack([a.mean(1),a.min(1),a.max(1)])
    same=np.stack([lid[ix[:,i]]==lid[ix[:,j]] for i,j in itertools.combinations(range(ix.shape[1]),2)],1)
    z=np.column_stack([feat,same.mean(1),np.abs(a[:,:,1]).mean(1),a[:,:,0].mean(1)])
    if g is not None:z=old.agg(z,g,c["p"][cm],len(k))
    cross,_=mf.cross_features(c["p"],m,c["keys"],c["maps"])
    l=log(q*len(q));meta=c["row"]["features"]["race"]
    x=np.column_stack([l,l*l/5,z,cross,l*float("決勝" in meta["race_type"]),l*float("予選" in meta["race_type"])])
    return np.clip(x,-10,10).astype(np.float32),z[:,-3],k
def groupids(c,m,same):
    q=c["p"][m];meta=c["row"]["features"]["race"];n=c["n"]
    oddsbin=np.digitize(log(q*len(q)),[-3,-2,-1,0,1,2,3])
    rt=meta["race_type"];typ=1 if "決勝" in rt else 2 if "予選" in rt else 3 if "選抜" in rt else 0
    grade=1 if str(meta["meeting_grade"]).startswith("G") else 0
    line=np.digitize(same,[.25,.75])
    cross,_=mf.cross_features(c["p"],m,c["keys"],c["maps"])
    crossbin=np.digitize(cross.mean(1),[-.2,0,.2])
    # Overlapping group classes, price bins in each, per market.
    return np.stack([oddsbin,8*typ+oddsbin,8*grade+oddsbin,8*line+oddsbin,8*crossbin+oddsbin,np.full(len(q),n)*8+oddsbin],1)
def formation_pool(c,m,k):
    n=c["n"];q=c["p"][m];u,lid,cl=role(c);ordered=m in ("3rentan","2shatan","2wakutan")
    dim=int(k.max())+1;L=k.shape[1];arr=[];names=[]
    seen=set()
    def add(s,name):
        s=np.asarray(s,bool);count=int(s.sum())
        if count<(2 if m=="3rentan" else 1):return
        sig=np.packbits(s).tobytes()
        if sig not in seen:seen.add(sig);arr.append(s);names.append(name)
    def rank(v):return old.ranks(v)
    marginal=[np.bincount(k[:,j],weights=q,minlength=dim) for j in range(L)]
    if m.startswith("2waku"):
        strength=np.array([u[np.array([mf.frame(i+1)-1==j for i in range(n)]),0].mean() for j in range(dim)])
        lines=[np.unique([mf.frame(i+1)-1 for i in np.flatnonzero(lid==v)]) for v in np.unique(lid)]
    else:strength=u[:,0];lines=[np.flatnonzero(lid==v) for v in np.unique(lid)]
    market_rank=rank(sum(marginal));score_rank=rank(strength)
    # Native formations from market ranks, card scores and actual line membership.
    # All pool widths vary over the full field; no fixed purchase-point ceiling.
    for rr in (market_rank,score_rank):
        for b in range(2,dim+1):
            inside=(rr[k]<b)
            if not ordered:
                add(inside.all(1),"box")
                for a in (1,2) if L==3 else (1,):
                    add(inside.all(1)&((rr[k]<a).sum(1)>=a),"axis"+str(a))
            else:
                for a in (1,2,3):
                    if a>dim:continue
                    if L==3:
                        add((rr[k[:,0]]<a)&inside[:,1:].all(1),"head_shared")
                        add(inside[:,:2].all(1)&(rr[k[:,0]]<a),"head_two")
                        add((rr[k[:,:2]]<a).all(1)&inside[:,2],"fold")
                    else:
                        add((rr[k[:,0]]<a)&inside[:,1],"head")
                        add(inside.all(1),"fold")
    for line in lines:
        if not len(line):continue
        ins=np.isin(k,line)
        if not ordered:
            for a in range(1,L+1):
                for b in range(2,dim+1):
                    add((ins.sum(1)>=a)&((market_rank[k]<b)|ins).all(1),"line_axis"+str(a))
        elif L==3:
            for a in range(1,dim+1):
                add(ins[:,0]&(market_rank[k[:,1:]]<a).all(1),"line_head")
                add(ins[:,:2].all(1)&(market_rank[k[:,2]]<a),"line_fold")
                add(ins[:,0]&(ins[:,1]|ins[:,2])&(market_rank[k[:,1:]]<a).any(1),"line_cross")
        else:
            for a in range(1,dim+1):
                add(ins[:,0]&(market_rank[k[:,1]]<a),"line_head")
                add(ins.any(1)&((market_rank[k]<a)|ins).all(1),"line_fold")
    # Slot-specific independent market ranks; explicit ordered roles.
    if ordered:
        rr=np.stack([rank(v) for v in marginal],1)
        for a in (1,2,3):
            for b in range(1,dim+1):
                s=(rr[k[:,0],0]<a)&(rr[k[:,1],1]<b)
                if L==3:
                    for d in range(1,dim+1):add(s&(rr[k[:,2],2]<d),"slot")
                else:add(s,"slot")
    if not arr:raise ValueError("no formations")
    return np.stack(arr),names
class Multi:
    def fit(self,rows,m):
        q=np.concatenate([r[0] for r in rows]);h=np.concatenate([r[1] for r in rows]);groups=np.concatenate([r[2] for r in rows]);mass=3 if m=="wide" else 1
        p=q*mass;self.rules=[];minn=250
        # Iterative probability residual correction, with simplex projection during training.
        sizes=np.array([len(r[0]) for r in rows]);splits=np.r_[0,np.cumsum(sizes)]
        for step in range(24):
            best=None
            for col in range(groups.shape[1]):
                ids=groups[:,col];cnt=np.bincount(ids);err=np.bincount(ids,weights=h-p)/np.maximum(cnt,1)
                score=np.where(cnt>=minn,np.abs(err)*np.sqrt(cnt),-1)
                i=int(np.argmax(score))
                if score[i]>0 and abs(err[i])>.001 and (best is None or score[i]>best[0]):best=(score[i],col,i,float(err[i]))
            if best is None:break
            _,col,i,delta=best;self.rules.append((col,i,.7*delta))
            p[groups[:,col]==i]+=.7*delta
            for n in np.unique(sizes):
                ids=np.flatnonzero(sizes==n);ind=splits[ids,None]+np.arange(n)[None,:]
                p[ind]=mf.cap(np.maximum(p[ind],EPS),m)*mass
        return {"updates":self.rules,"training_races":len(rows),"approximate":True}
    def predict(self,q,g,m):
        mass=3 if m=="wide" else 1;p=q.copy()*mass
        for col,i,d in self.rules:
            p[g[:,col]==i]+=d;p=normp(p,m)*mass
        return p/mass
def logfit(rows,basekey,dim,m):
    groups=defaultdict(list)
    for x,q,y,pred,g,h in rows:
        base=q if basekey=="market" else pred[basekey]
        groups[len(q)].append((x,base,y))
    arr=[tuple(np.stack([r[i] for r in rr]) for i in range(3)) for rr in groups.values()]
    n=len(rows)
    def obj(b):
        loss=0.;grad=np.zeros(dim)
        for x,q,y in arr:
            for i in range(0,len(q),256):
                xx=x[i:i+256];yy=y[i:i+256];p=soft(log(q[i:i+256])+xx@b.astype(np.float32))
                loss-=np.sum(yy*log(p),dtype=np.float64)
                grad+=np.einsum("bk,bkd->d",p-yy,xx,dtype=np.float64)
        return loss/n+.01*(b@b)/2,grad/n+.01*b
    r=minimize(obj,np.zeros(dim),jac=True,method="L-BFGS-B",options={"maxiter":60})
    if not np.isfinite(r.x).all():raise ValueError("logfit")
    return r.x.astype(np.float32),{"converged":bool(r.success),"iterations":int(r.nit),"coef":r.x.tolist()}
def dfl_train(rows,init,m):
    # Differentiate a soft combinatorial decision among actual native formations.
    # Reward = realized hypothetical net return / sqrt(ticket count).
    # Bounded training reward and likelihood regularization reduce payout outlier domination.
    mass=3 if m=="wide" else 1;b=init.astype(float).copy();rng=np.random.default_rng(61212)
    M=np.zeros_like(b);V=M.copy();step=0;hist=[]
    for epoch in range(5):
        loss=0.
        for batch in np.array_split(rng.permutation(len(rows)),max(1,len(rows)//64)):
            grad=np.zeros_like(b)
            for i in batch:
                x,q,y,odds,pay,A=rows[i];p=soft(log(q)+x@b);N=A.sum(1);scale=np.sqrt(N)
                score=(A@(p*mass*odds)-N)/scale
                value=np.clip((A@pay-N)/scale,-12,12)
                pi=soft(np.r_[0.,score]/.7);reward=np.r_[0.,value];avg=pi@reward
                ds=pi[1:]*(value-avg)/.7
                dp=(ds/scale)@A*(mass*odds)
                dz=p*(dp-p@dp)
                grad-=x.T@dz
                grad+=.35*x.T@(p-y)
                loss-=avg
            grad=grad/max(len(batch),1)+.01*b
            step+=1;M=.9*M+.1*grad;V=.999*V+.001*grad*grad
            b-=.003*(M/(1-.9**step))/(np.sqrt(V/(1-.999**step))+1e-8)
        hist.append(loss/len(rows))
    return b.astype(np.float32),{"epochs":5,"training_races":len(rows),"loss":hist,"coef":b.tolist(),"training_reward_clip":12}
def policy(A,names,q,o,m):
    N=A.sum(1);P=A@q;E=A@(q*o);out={}
    for t in TH:
        s=q*o>=t
        if m=="3rentan" and s.sum()<2:s[:]=False
        out["atomic",t]=(s,"atomic")
        good=E>=t*N
        for mode in ("coverage","utility"):
            val=P/np.sqrt(N) if mode=="coverage" else (E-N)/np.sqrt(N)
            ok=good&(val>0)
            if ok.any():
                i=int(np.argmax(np.where(ok,val,-np.inf)));out[mode,t]=(A[i].astype(bool),names[i])
            else:out[mode,t]=(np.zeros(len(q),bool),"skip")
    return out
def smoke():
    for n in (7,9):
        keys,maps,ix,lookup=core.geo(n)
        q=np.ones(len(ix))/len(ix)
        c={"n":n,"ix":ix,"keys":keys,"maps":maps,"lookup":lookup,"joint":q}
        for m in keys:core.validate(core.project(c,q,m),m)
    # Two-state PCMC orientation and shared-frailty algebra test.
    Q=np.array([[-.2,.2],[.8,-.8]])
    A=Q.T.copy();A[-1,:]=1
    assert np.allclose(np.linalg.solve(A,[0,1]),[.8,.2])
    assert np.allclose(soft(np.zeros(3)),1/3)
    print("SMOKE_OK",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--market",choices=mf.MARKETS);ap.add_argument("--smoke",action="store_true");args=ap.parse_args();smoke()
    if args.smoke:return
    m=args.market;mass=3 if m=="wide" else 1;read=Counter();counts=Counter();t0=time.monotonic()
    def rows(start,end,label):
        for row in core.ordered_rows(start,end):
            read[label]+=1
            if m not in row["final_odds"]:continue
            c=core.race_input(row);h,pay,_=core.actual(row,c,m);day=row["features"]["race"]["race_date"]
            counts[m,mf.PERIODS[mf.period(day)]]+=1
            if read[label]%5000==0:print("READ",m,label,read[label],round(time.monotonic()-t0,1),flush=True)
            yield row,c,h,pay,day
    pairs={k:PairFit(m,k) for k in ("pcmc","icbt")};info={}
    for row,c,h,pay,day in rows("2023-01-01","2023-06-30","pair_train"):
        for v in pairs.values():v.add(row,c)
    for k,v in pairs.items():info[k]=v.fit()
    print("PAIR_FIT",m,flush=True)
    train=[];drows=[];mcrows=[];floss=np.zeros(4);fkeys=["frailty"+str(x) for x in (0.,.35,.7,1.2)]
    for row,c,h,pay,day in rows("2023-07-01","2023-12-31","native_train"):
        q=c["p"][m];x,same,k=target_features(c,m);g=groupids(c,m,same);pred=predictors(c,m,pairs)
        floss-=np.array([log(pred[f])@(h/mass) for f in fkeys])
        train.append((x,q,h/mass,pred,g,h))
        mcrows.append((q,h,g))
        # Packed matrices could be used; float32 avoids repeated conversion in the objective.
        A,_=formation_pool(c,m,k)
        drows.append((x,q,h/mass,c["odds"][m][:,0],pay,np.packbits(A,axis=1)))
    fkey=fkeys[int(np.argmin(floss))]
    info["frailty"]={"selected_sigma":float(fkey[len("frailty"):]),"training_nll":floss.tolist(),"grid":[0,.35,.7,1.2]}
    coef={}
    for name,bk in (("pcmc","pcmc"),("icbt","icbt"),("frailty",fkey),("market_init","market")):
        coef[name],diag=logfit(train,bk,train[0][0].shape[1],m)
        info.setdefault(name,{})["native_residual"]=diag
    mc=Multi();info["multicalibration"]=mc.fit(mcrows,m)
    # Unpack one formation matrix at a time during DFL training.
    class PackedRows:
        def __len__(self):return len(drows)
        def __getitem__(self,i):
            x,q,y,o,pay,a=drows[i]
            return x,q,y,o,pay,np.unpackbits(a,axis=1,count=len(q)).astype(np.float32)
    train.clear();mcrows.clear()
    coef["decision_focused"],info["decision_focused"]=dfl_train(PackedRows(),coef["market_init"],m);drows.clear()
    print("FIT_COMPLETE",m,flush=True)
    def predict(c,x,g):
        q=c["p"][m];p=predictors(c,m,pairs)
        out={"market":q}
        for name,key in (("pcmc","pcmc"),("icbt","icbt"),("frailty",fkey)):
            out[name]=normp(soft(log(p[key])+x@coef[name]),m)
        out["multicalibration"]=mc.predict(q,g,m)
        out["decision_focused"]=normp(soft(log(q)+x@coef["decision_focused"]),m)
        for v in out.values():core.validate(v,m)
        return out
    cal=defaultdict(lambda:np.zeros(len(MIX)))
    for row,c,h,pay,day in rows("2024-01-01","2024-06-30","calibrate"):
        q=c["p"][m];x,same,k=target_features(c,m);g=groupids(c,m,same)
        for name,p in predict(c,x,g).items():cal[name]-=log((1-MIX[:,None])*q+MIX[:,None]*p)@(h/mass)
    mix={name:float(MIX[np.argmin(v)]) for name,v in cal.items()}
    # DFL's purpose is decision quality; retain raw DFL as primary candidate,
    # rather than discard it based on probability-only calibration.
    mix["decision_focused"]=1.
    stat=defaultdict(lambda:np.zeros(8));nll=defaultdict(lambda:np.zeros(5));forms=defaultdict(Counter);hist=defaultdict(Counter);eligible=Counter();payout_audit=defaultdict(lambda:np.zeros(3))
    def evaluate(start,end,label):
        for row,c,h,pay,day in rows(start,end,label):
            period="2024 H2 policy selection" if label=="policy" else mf.PERIODS[mf.period(day)]
            eligible[period]+=1;q=c["p"][m]*mass;o=c["odds"][m][:,0]
            x,same,k=target_features(c,m);g=groupids(c,m,same);A,names=formation_pool(c,m,k);Afloat=A.astype(np.float32)
            winning=h>0
            payout_audit[period]+=np.array([winning.sum(),np.sum((pay[winning]<o[winning]-1e-6)|(pay[winning]>c["odds"][m][winning,1]+1e-6)),np.sum(pay[winning]/o[winning])])
            for name,raw in predict(c,x,g).items():
                pp=((1-mix[name])*c["p"][m]+mix[name]*raw)*mass
                nll[name,period]+=np.array([1,-np.sum(h*log(pp))/mass,-np.sum(h*log(q))/mass,np.sum((h-pp)**2),np.sum((h-q)**2)])
                for (mode,t),(s,kind) in policy(Afloat,names,pp,o,m).items():
                    s=np.asarray(s,bool)
                    key=(name,mode,t,period);stat[key+(day,)]+=old.measure(s,h,pay,pp,q,o)
                    if s.any():forms[key][kind]+=1;hist[key][int(s.sum())]+=1
    evaluate("2024-07-01","2024-12-31","policy")
    def summary(name,mode,t,period):
        key=(name,mode,t,period);a=[v for k,v in stat.items() if k[:4]==key]
        if not a:return {"races":0,"tickets":0,"roi":None,"lift":None}
        return {**mf.summarize(np.stack(a),eligible[period]),"formation_counts":dict(forms[key]),"point_histogram":dict(hist[key])}
    locked={}
    for name in METHODS:
        for arm in ("atomic","structured"):
            cs=[]
            for mode,t in CONFIGS:
                if (mode=="atomic")!=(arm=="atomic"):continue
                v=summary(name,mode,t,"2024 H2 policy selection")
                if v["races"]>=100 and v["roi"] is not None and v["roi"]>.75 and v["lift"] is not None and v["lift"]>1:
                    ci=v.get("roi_simultaneous_approx_ci");cs.append(((ci[0] if ci else v["roi"],v["races"]),mode,t))
            locked[name,arm]=max(cs)[1:] if cs else None
    print("LOCKED",m,json.dumps({"/".join(k):v for k,v in locked.items()}),flush=True)
    evaluate("2025-01-01","2026-10-31","evaluation")
    ref=json.loads(Path("formula-results",m+".json").read_text())["period_counts"]
    for p in mf.PERIODS[1:]:assert counts[m,p]==ref.get(p,0),(m,p,counts[m,p],ref.get(p,0))
    out={"market":m,"archive_races":core.manifest()["complete_races"],"races_read":dict(read),"fit":info,"calibration_mix":mix,"eligible":dict(eligible),"primary":list(PRIMARY),"reference":list(REFERENCE),"methods":{},"payout_audit":{k:v.tolist() for k,v in payout_audit.items()}}
    for name in METHODS:
        item={"probability":{},"curves":{},"locked":{}}
        for p in eligible:
            a=nll[name,p];item["probability"][p]={"races":int(a[0]),"log_loss":float(a[1]/a[0]),"market_log_loss":float(a[2]/a[0]),"brier":float(a[3]/a[0]),"market_brier":float(a[4]/a[0])}
            item["curves"][p]={mode+"/"+str(t):summary(name,mode,t,p) for mode,t in CONFIGS}
        for arm in ("atomic","structured"):
            sel=locked[name,arm];item["locked"][arm]=None if sel is None else {"mode":sel[0],"threshold":sel[1],"periods":{p:summary(name,*sel,p) for p in eligible}}
        out["methods"][name]=item
    dest=Path("five-theories-output");dest.mkdir(exist_ok=True)
    (dest/(m+".json")).write_text(json.dumps(out,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("DONE",m,dict(read),round(time.monotonic()-t0,1),flush=True)
if __name__=="__main__":main()
