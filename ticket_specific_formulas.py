"""Ticket-native re-evaluation. Historical hypothetical returns only.
All candidates, no production changes, no evaluation-period fitting.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import argparse,itertools,json,math,time
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import market_formulas as mf
import fifteen_theories as core

METHODS=("market","cross_logit","rulsif","kliep","shin","ising","hypergraph","aitchison","rank_logit","mixture_choice","consideration","pid")
LOGIT=("cross_logit","ising","hypergraph","aitchison","consideration")
MIX=np.array([0.,.25,.5,.75,1.])
TH=(.85,1.,1.15,1.35)
MODES=("atomic","coverage","net")
CONFIGS=[(f,t) for f in MODES for t in TH]
EPS=1e-12
PRIMARY=mf.PERIODS[3:6]
REFERENCE=mf.PERIODS[6:8]

def log(x):return np.log(np.maximum(x,EPS))
def soft(x):return np.exp(x-logsumexp(x,axis=-1,keepdims=True))
def cap(x,m):return mf.cap(x,m)
def agg(x,idx,w,k):
    x=np.asarray(x)
    den=np.bincount(idx,weights=w,minlength=k)
    a=np.zeros((k,x.shape[1]))
    np.add.at(a,idx,x*w[:,None])
    return a/np.maximum(den[:,None],EPS)

@lru_cache(None)
def layout(n,m):
    keys,maps=mf.geometry(n)
    k=np.array(keys[m],int)-1
    if m.startswith("2waku"):
        cm="2shatan" if m=="2wakutan" else "2shafuku"
        ix=np.array(keys[cm],int)-1
        lookup={v:i for i,v in enumerate(keys[m])}
        pairs=[(mf.frame(a),mf.frame(b)) for a,b in keys[cm]]
        if m=="2wakufuku":pairs=[tuple(sorted(v)) for v in pairs]
        group=np.array([lookup[v] for v in pairs])
        return k,ix,group,cm
    return k,k,None,m

def features(c,m):
    q=c["p"][m];k,ix,group,cm=layout(c["n"],m)
    u,lid=core.attrs(c);ordered=m in ("3rentan","2shatan","2wakutan")
    a=u[ix];pairs=list(itertools.combinations(range(ix.shape[1]),2))
    same=np.stack([(lid[ix[:,i]]==lid[ix[:,j]]).astype(float) for i,j in pairs],1)
    role=np.concatenate([a.reshape(len(ix),-1) if ordered else np.concatenate([a.mean(1),a.min(1),a.max(1)],1),same if ordered else same.mean(1)[:,None]],1)
    edge=np.stack([np.column_stack([a[:,i,:6]*a[:,j,:6],np.abs(a[:,i,:6]-a[:,j,:6]),same[:,z],same[:,z]*(a[:,i,0]+a[:,j,0]),(1-same[:,z])*a[:,i,9]*a[:,j,9]]) for z,(i,j) in enumerate(pairs)],1)
    ising=edge.reshape(len(ix),-1) if ordered else edge.mean(1)
    H=np.column_stack([(lid==l).astype(float) for l in np.unique(lid)]+[(u[:,j]>=np.median(u[:,j])).astype(float) for j in (1,2,3,4)]+[u[:,9],np.ones(c["n"])])
    H=H[:,H.sum(0)>0]
    T=((H/H.sum(0))@H.T)/H.sum(1)[:,None]
    hu=(T@u)[ix];hh=(T@T@u)[ix]
    hg=np.column_stack([hu.reshape(len(ix),-1) if ordered else hu.mean(1),hh.mean(1),np.prod(H[ix],axis=1).sum(1),same.mean(1)])
    # Direct candidate inclusion evidence rather than a common ordered podium.
    att=1/(1+np.exp(-np.clip(u[:,0]+.5*u[:,4],-8,8)))
    consideration=np.column_stack([log(att[ix]).sum(1),att[ix].min(1),att[ix].max(1),same.mean(1)])
    expert=np.column_stack([a[:,:,0].sum(1),a[:,:,4].sum(1),a[:,:,5].sum(1),a[:,:,2].sum(1),a[:,:,3].sum(1)])
    if ordered:
        expert[:,1]+=a[:,0,4];expert[:,3]+=a[:,0,2];expert[:,4]+=a[:,-1,3]
    def convert(x):
        return x if group is None else agg(x,group,c["p"][cm],len(k))
    role,ising,hg,consideration,expert=map(convert,(role,ising,hg,consideration,expert))
    cross,avail=mf.cross_features(c["p"],m,c["keys"],c["maps"])
    clr=log(q);clr-=clr.mean()
    cc=cross-cross.mean(0)
    # Each book is compared on this ticket's actual outcome space.
    comp=np.column_stack([clr,cc,cc.mean(1),cc.std(1),clr*cc.mean(1)/5])
    meta=c["row"]["features"]["race"]
    ctx=np.column_stack([clr/3,(clr/3)**2/3,clr/3*float("決勝" in meta["race_type"]),clr/3*float("予選" in meta["race_type"]),clr/3*float(meta["meeting_grade"].startswith("G"))])
    base=np.column_stack([ctx,role])
    blocks={"cross_logit":np.column_stack([base,cross]),"ising":np.column_stack([base,ising]),"hypergraph":np.column_stack([base,hg]),"aitchison":np.column_stack([base,comp]),"consideration":np.column_stack([ctx,consideration,role]),"rank_logit":np.column_stack([base,cross,ising])}
    # Compact nonnegative categorical / radial kernels, shared only as a basis.
    z=np.column_stack([np.tanh(clr/3),np.tanh(cross.mean(1)),np.tanh(convert(same.mean(1)[:,None])[:,0]),np.tanh(convert(a[:,:,0].mean(1)[:,None])[:,0]),np.tanh(convert(a[:,:,2].mean(1)[:,None])[:,0]),np.tanh(convert(a[:,:,3].mean(1)[:,None])[:,0])])
    basis=np.column_stack([np.ones(len(q)),np.exp(-2*(z[:,:,None]-np.array([-1.,0.,1.]))**2).reshape(len(q),-1),np.exp(-2*(z[:,0]-z[:,1])**2),np.exp(-2*(z[:,2]-z[:,3])**2)])
    # PID source categories: price band, cross-market disagreement, line/role.
    band=np.clip(np.floor((clr+8)/2),0,7).astype(int)
    src=np.digitize(cross.mean(1),[-.3,-.08,.08,.3])
    line=convert(same.mean(1)[:,None])[:,0]
    front=convert(a[:,:,9].mean(1)[:,None])[:,0]
    rolebin=(np.digitize(line,[.25,.75])*3+np.digitize(front,[.25,.75])).astype(int)
    experts=np.column_stack([q,soft(expert[:,0]),soft(expert[:,1]),soft(expert[:,2]),soft(expert[:,3]),soft(expert[:,4])])
    return {**{s:np.clip(v,-15,15).astype(np.float32) for s,v in blocks.items()},"basis":basis.astype(np.float32),"pid":(band,src,rolebin),"experts":experts,"keys":k}

@lru_cache(None)
def prefixes(n,m):
    keys=layout(n,m)[0];out=[]
    for s in range(keys.shape[1]):
        _,parent=np.unique(keys[:,:s],axis=0,return_inverse=True) if s else (None,np.zeros(len(keys),int))
        _,child=np.unique(keys[:,:s+1],axis=0,return_inverse=True)
        idx=np.unique(child,return_index=True)[1]
        out.append((parent,child,parent[idx]))
    return out

def stage_arrays(q,x,n,m,s):
    parent,child,cp=prefixes(n,m)[s]
    nc=len(cp)
    cq=np.bincount(child,weights=q,minlength=nc)
    cx=agg(x,child,q,nc)
    return parent,child,cp,cq,cx

class Fit:
    def __init__(self,m):
        self.m=m;self.mass=3 if m=="wide" else 1
        self.ordered=m in ("3rentan","2shatan","2wakutan")
        self.groups=defaultdict(lambda:defaultdict(list))
        self.aq=self.ay=self.hy=self.bq=None;self.winbasis=[];self.winexperts=[]
        self.pid=np.ones((2,8,5,9))*.05
        self.count=0;self.info={}
    def add_group(self,name,x,q,y):
        self.groups[name][len(q)].append((x.astype(np.float16),q.astype(np.float32),y.astype(np.float32)))
    def train(self,c,f,h):
        q=c["p"][self.m];y=h/self.mass;self.count+=1
        for name in LOGIT:self.add_group(name,f[name],q,y)
        if self.ordered:
            win=int(np.argmax(y))
            for s in range(f["keys"].shape[1]):
                parent,child,cp,cq,cx=stage_arrays(q,f["rank_logit"],c["n"],self.m,s)
                keep=cp==parent[win];cy=(np.arange(len(cp))==child[win]).astype(float)
                self.add_group("rank"+str(s),cx[keep],cq[keep]/cq[keep].sum(),cy[keep])
        else:self.add_group("rank_logit",f["rank_logit"],q,y)
        B=f["basis"].astype(float)
        aq=B.T@(B*q[:,None]);ay=B.T@(B*y[:,None]);hy=B.T@y;bq=B.T@q
        self.aq=aq if self.aq is None else self.aq+aq;self.ay=ay if self.ay is None else self.ay+ay
        self.hy=hy if self.hy is None else self.hy+hy;self.bq=bq if self.bq is None else self.bq+bq
        self.winbasis.append(B[y>0]);self.winexperts.append(f["experts"][y>0])
        for i,w in enumerate((q,y)):np.add.at(self.pid[i],f["pid"],w)
    def fit_logit(self,name):
        groups=self.groups.pop(name);arrays=[]
        for size,rows in groups.items():
            arrays.append(tuple(np.stack([r[j] for r in rows]) for j in range(3)));rows.clear()
        d=arrays[0][0].shape[-1]
        def obj(b):
            loss=0.;grad=np.zeros(d)
            for x,q,y in arrays:
                for i in range(0,len(q),256):
                    xx=x[i:i+256].astype(np.float32);yy=y[i:i+256]
                    p=soft(log(q[i:i+256])+xx@b.astype(np.float32))
                    loss-=np.sum(yy*log(p),dtype=np.float64)
                    grad+=np.einsum("bk,bkd->d",p-yy,xx,dtype=np.float64)
            return loss/self.count+.005*(b@b)/2,grad/self.count+.005*b
        r=minimize(obj,np.zeros(d),jac=True,method="L-BFGS-B",options={"maxiter":65,"ftol":1e-8,"gtol":2e-5})
        if not np.isfinite(r.x).all():raise ValueError("nonfinite fit "+name)
        self.info[name]={"coef":r.x.tolist(),"converged":bool(r.success),"iterations":int(r.nit),"objective":float(r.fun)}
        return r.x.astype(np.float32)
    def fit(self):
        self.coef={name:self.fit_logit(name) for name in list(self.groups)}
        n=self.count;prior=np.zeros(len(self.hy));prior[0]=1
        self.rul=np.linalg.solve((.8*self.aq+.2*self.ay)/n+.005*np.eye(len(prior)),self.hy/n+.005*prior)
        self.eq=np.maximum(self.bq/n,EPS)
        def em(a):
            w=np.ones(a.shape[1])/a.shape[1]
            for i in range(200):
                z=a*w;v=(z/np.maximum(z.sum(1,keepdims=True),EPS)).mean(0)
                if np.max(np.abs(v-w))<1e-8:break
                w=v
            return w
        self.kl=em(np.concatenate(self.winbasis)/self.eq);self.mix=em(np.concatenate(self.winexperts))
        self.winbasis.clear();self.winexperts.clear()
        # I_min decomposition conditional on price band, with actual-vs-market
        # pseudo-sample source labels. Specific-information weighting is a new adaptation.
        self.pidratio=np.zeros((8,5,9))
        for b in range(8):
            t=self.pid[:,b];j=t/t.sum();py=j.sum((1,2));pa=j.sum((0,2));pb=j.sum((0,1));pab=j.sum(0)
            ja=j.sum(2)/py[:,None];jb=j.sum(1)/py[:,None];jab=j/py[:,None,None]
            ia=(ja*log(ja/pa)).sum(1);ib=(jb*log(jb/pb)).sum(1)
            ij=(jab*log(jab/pab)).sum((1,2))
            red=float(py@np.minimum(ia,ib));mi=float(py@ij);syn=max(0.,mi-float(py@ia)-float(py@ib)+red)
            weight=np.clip(syn/max(mi,EPS),0,1)
            la=log(ja[1]/ja[0]);lb=log(jb[1]/jb[0]);lj=log(jab[1]/jab[0])
            self.pidratio[b]=np.clip((la[:,None]+lb[None,:])*.5*(1-weight)+lj*weight,-4,4)
            self.info.setdefault("pid",[]).append({"band":b,"joint_information":mi,"redundancy":red,"synergy":syn,"joint_weight":float(weight)})
        self.info.update(rulsif=self.rul.tolist(),kliep=self.kl.tolist(),mixture_choice=self.mix.tolist())
    def predict(self,c,f):
        m=self.m;q=c["p"][m]
        out={"market":q}
        for name in LOGIT:out[name]=cap(soft(log(q)+f[name]@self.coef[name]),m)
        r=np.clip(f["basis"]@self.rul,1e-5,4.9995)
        out["rulsif"]=cap(q*np.clip(.8*r/(1-.2*r),1e-5,100),m)
        out["kliep"]=cap(q*(f["basis"]/self.eq@self.kl),m)
        # Wide is an overlapping three-winner event: use scaled raw prices and
        # enforce marginal cap. Not a claim of original Shin assumptions for wide.
        o=c["odds"][m];inv=1/np.sqrt(o[:,0]*o[:,1])/self.mass
        out["shin"]=cap(core.shin_book(np.tile((1/np.maximum(inv,EPS))[:,None],(1,2)),Counter()),m)
        out["mixture_choice"]=cap(f["experts"]@self.mix,m)
        out["pid"]=cap(q*np.exp(self.pidratio[f["pid"]]),m)
        if self.ordered:
            p=np.ones(len(q));x=f["rank_logit"]
            for s in range(f["keys"].shape[1]):
                _,child,cp,cq,cx=stage_arrays(q,x,c["n"],m,s)
                logits=log(cq)+cx@self.coef["rank"+str(s)]
                z=np.exp(logits-logits.max())
                den=np.bincount(cp,weights=z,minlength=cp.max()+1)
                p*=z[child]/np.maximum(den[cp[child]],EPS)
            out["rank_logit"]=cap(p,m)
        else:out["rank_logit"]=cap(soft(log(q)+f["rank_logit"]@self.coef["rank_logit"]),m)
        for p in out.values():core.validate(p,m)
        return out

def ranks(x):
    r=np.empty(len(x),int);r[np.argsort(-x,kind="stable")]=np.arange(len(x));return r

def cumulative_candidate(keys,indices,shape,p,ev,kind):
    # Exact sums over all prefix-set sizes; no fixed maximum ticket count.
    ids=np.ravel_multi_index(indices,shape)
    arrays=[np.bincount(ids,weights=w,minlength=np.prod(shape)).reshape(shape) for w in (np.ones(len(p)),p,ev)]
    for i in range(len(shape)):arrays=[a.cumsum(i) for a in arrays]
    return (kind,indices,arrays)

def geometries(keys,p,ev,m):
    n=int(keys.max())+1
    if m in ("3rentan","2shatan","2wakutan"):
        L=keys.shape[1]
        rank=[ranks(np.bincount(keys[:,i],weights=p,minlength=n)) for i in range(L)]
        yield cumulative_candidate(keys,tuple(rank[i][keys[:,i]] for i in range(L)),(n,)*L,p,ev,"slot_formation")
        if L==3:
            # One or several winner candidates, then shared 2/3 pool
            # ranked conditionally on each selected winner set.
            for a in range(n):
                keep=rank[0][keys[:,0]]<=a
                z=np.bincount(keys[keep,1:].ravel(),weights=np.repeat(p[keep],2),minlength=n)
                rr=ranks(z)
                # rank outside head set to overflow bin, so only first slice valid
                xx=np.where(keep,0,1)
                yield cumulative_candidate(keys,(xx,np.maximum(rr[keys[:,1]],rr[keys[:,2]])),(2,n),p,ev,"head_shared_box_"+str(a+1))
                # Conditional asymmetric slots: candidate second/third pools change with head.
                r2=ranks(np.bincount(keys[keep,1],weights=p[keep],minlength=n))
                r3=ranks(np.bincount(keys[keep,2],weights=p[keep],minlength=n))
                yield cumulative_candidate(keys,(xx,r2[keys[:,1]],r3[keys[:,2]]),(2,n,n),p,ev,"head_conditional_"+str(a+1))
            r12=ranks(np.bincount(keys[:,:2].ravel(),weights=np.repeat(p,2),minlength=n))
            yield cumulative_candidate(keys,(np.maximum(r12[keys[:,0]],r12[keys[:,1]]),rank[2][keys[:,2]]),(n,n),p,ev,"first_second_fold")
        else:
            rr=ranks(np.bincount(keys.ravel(),weights=np.repeat(p,L),minlength=n))
            yield cumulative_candidate(keys,(np.maximum(rr[keys[:,0]],rr[keys[:,1]]),),(n,),p,ev,"fold_box")
    else:
        L=keys.shape[1];r=ranks(np.bincount(keys.ravel(),weights=np.repeat(p,L),minlength=n));rr=np.sort(r[keys],axis=1)
        yield cumulative_candidate(keys,(rr[:,-1],),(n,),p,ev,"box")
        # Axis + opponent pool; for trio both 1-axis and 2-axis families.
        for a in range(1,L):
            yield cumulative_candidate(keys,(rr[:,a-1],rr[:,-1]),(n,n),p,ev,"axis_"+str(a))
    # Prefix of EV ranking is separate control, not a formation.
    rr=ranks(ev)
    yield cumulative_candidate(keys,(rr,),(len(keys),),p,ev,"ev_prefix")

def policies(keys,p,odds,m):
    ev=p*odds
    minpoints=2 if m=="3rentan" else 1
    out={};best={}
    for t in TH:
        sel=ev>=t
        if sel.sum()<minpoints:sel=np.zeros(len(p),bool)
        out[("atomic",t)]=(sel,"atomic")
    for kind,idx,arr in geometries(keys,p,ev,m):
        # Formation families only, not arbitrary EV prefixes, for the structured arm.
        if kind=="ev_prefix":continue
        N,P,E=arr
        valid=N>=minpoints
        if kind.startswith("head_"):valid[1:]=False
        if kind.startswith("axis_"):
            # Meaningful axis size <= allowed opponent pool size.
            ii,jj=np.indices(N.shape);valid&=ii<=jj
        for t in TH:
            ok=valid&(E>=t*N)&(P>0)
            if not ok.any():continue
            for mode in ("coverage","net"):
                value=P if mode=="coverage" else E-N
                # Net objective may only be positive; coverage retains <=1 thresholds.
                feasible=ok if mode=="coverage" else ok&(value>0)
                if not feasible.any():continue
                score=np.where(feasible,value,-np.inf);i=np.unravel_index(np.argmax(score),score.shape)
                key=(mode,t);v=(float(score[i]),float(P[i]),-float(N[i]))
                if key not in best or v>best[key][0]:
                    s=np.ones(len(p),bool)
                    for x,a in zip(idx,i):s&=x<=a
                    if int(s.sum())!=int(N[i]):raise ValueError("formation count mismatch")
                    best[key]=(v,s,kind)
    for mode in ("coverage","net"):
        for t in TH:
            v=best.get((mode,t));out[(mode,t)]=(v[1],v[2]) if v else (np.zeros(len(p),bool),"skip")
    return out

def measure(sel,h,pay,p,q,o):
    n=int(sel.sum());hits=float(h[sel].sum())
    return np.array([n>0,n,q[sel].sum(),hits,pay[sel].sum(),hits>0,p[sel].sum(),(q[sel]*o[sel]).sum()])

def smoke():
    for n in (7,9):
        for m,ks in mf.geometry(n)[0].items():
            k=np.asarray(ks)-1;p=np.arange(1,len(k)+1,dtype=float);p/=p.sum();p*=3 if m=="wide" else 1
            for _,(s,f) in policies(k,p,np.ones(len(p))*len(p)*2,m).items():
                assert s.shape==p.shape and s.dtype==bool
                if m=="3rentan":assert s.sum()!=1
    print("SMOKE_OK",flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--market",choices=mf.MARKETS);ap.add_argument("--smoke",action="store_true");args=ap.parse_args();smoke()
    if args.smoke:return
    m=args.market;fit=Fit(m);counts=Counter();read=Counter();t0=time.monotonic()
    def rows(start,end,label):
        for row in core.ordered_rows(start,end):
            read[label]+=1
            if m not in row["final_odds"]:continue
            c=core.race_input(row);f=features(c,m);h,pay,mass=core.actual(row,c,m)
            day=row["features"]["race"]["race_date"];counts[m,mf.PERIODS[mf.period(day)]]+=1
            if read[label]%5000==0:print("READ",m,label,read[label],round(time.monotonic()-t0,1),flush=True)
            yield c,f,h,pay,mass,day
    for c,f,h,pay,mass,day in rows("2023-01-01","2023-12-31","train"):fit.train(c,f,h)
    fit.fit();print("FIT_COMPLETE",m,fit.count,flush=True)
    cal=defaultdict(lambda:np.zeros(len(MIX)))
    for c,f,h,pay,mass,day in rows("2024-01-01","2024-06-30","calibrate"):
        q=c["p"][m]
        for name,p in fit.predict(c,f).items():cal[name]-=log((1-MIX[:,None])*q+MIX[:,None]*p)@(h/mass)
    mix={name:float(MIX[np.argmin(v)]) for name,v in cal.items()}
    # Preserve raw and calibrated predictions; only calibrated variants used
    # for the predeclared formation-policy comparison.
    stat=defaultdict(lambda:np.zeros(8));nll=defaultdict(lambda:np.zeros(5));forms=defaultdict(Counter);hist=defaultdict(Counter);eligible=Counter()
    def evaluate(start,end,label):
        for c,f,h,pay,mass,day in rows(start,end,label):
            period="2024 H2 policy selection" if label=="policy" else mf.PERIODS[mf.period(day)]
            eligible[period]+=1;q=c["p"][m]*mass;o=c["odds"][m][:,0]
            for name,raw in fit.predict(c,f).items():
                pp=((1-mix[name])*c["p"][m]+mix[name]*raw)*mass
                nll[name,period]+=np.array([1,-np.sum(h*log(pp))/mass,-np.sum(h*log(q))/mass,np.sum((h-pp)**2),np.sum((h-q)**2)])
                for (mode,t),(s,kind) in policies(f["keys"],pp,o,m).items():
                    key=(name,mode,t,period)
                    stat[key+(day,)]+=measure(s,h,pay,pp,q,o)
                    if s.any():
                        forms[key][kind]+=1;hist[key][int(s.sum())]+=1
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
                    ci=v.get("roi_simultaneous_approx_ci")
                    cs.append(((ci[0] if ci else v["roi"],v["races"]),mode,t))
            locked[name,arm]=max(cs)[1:] if cs else None
    print("LOCKED",m,json.dumps({"/".join(k):v for k,v in locked.items()}),flush=True)
    evaluate("2025-01-01","2026-10-31","evaluation")
    ref=json.loads(Path("formula-results",m+".json").read_text())["period_counts"]
    for p in mf.PERIODS[1:]:
        assert counts[m,p]==ref.get(p,0),(m,p,counts[m,p],ref.get(p,0))
    out={"market":m,"archive_races":core.manifest()["complete_races"],"races_read":dict(read),"fit":fit.info,"calibration_mix":mix,"eligible":dict(eligible),"primary":list(PRIMARY),"reference":list(REFERENCE),"methods":{}}
    for name in METHODS:
        item={"probability":{},"curves":{},"locked":{}}
        for p in eligible:
            a=nll[name,p];item["probability"][p]={"races":int(a[0]),"log_loss":float(a[1]/a[0]),"market_log_loss":float(a[2]/a[0]),"brier":float(a[3]/a[0]),"market_brier":float(a[4]/a[0])}
            item["curves"][p]={mode+"/"+str(t):summary(name,mode,t,p) for mode,t in CONFIGS}
        for arm in ("atomic","structured"):
            sel=locked[name,arm]
            item["locked"][arm]=None if sel is None else {"mode":sel[0],"threshold":sel[1],"periods":{p:summary(name,*sel,p) for p in eligible}}
        out["methods"][name]=item
    dest=Path("ticket-specific-output");dest.mkdir(exist_ok=True)
    (dest/(m+".json")).write_text(json.dumps(out,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("DONE",m,dict(read),round(time.monotonic()-t0,1),flush=True)
if __name__=="__main__":main()
