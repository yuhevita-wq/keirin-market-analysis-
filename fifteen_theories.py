"""Independent academic-method experiments on ordered top-three outcome laws.
Original papers motivate the specified adaptations; not claimed exact replications.
Fit 2023, probability-only calibration 2024, first 3 half-years primary.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import argparse,itertools,json,math,time
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize
from scipy.special import logsumexp,expit,ndtri
from scipy.stats import qmc,norm
from keirin_data import iter_races,manifest
import market_formulas as mf
METHODS=("hodge","ising","dpp","blade_chest","shin","rank_centrality","trueskill","mallows","cdm","dirichlet","information_projection","yager","sparsemax","dma","dro","market_projection_control")
HISTORY={"hodge","blade_chest","rank_centrality","trueskill"}
GRID={"dpp":(.35,.7,1.4,2.8,5.6),"mallows":(.1,.25,.5,.75,1.,1.5,2.),"sparsemax":(.002,.005,.01,.02,.04,.08,.16)}
LEARN={"ising","cdm","dirichlet","dro"}
MIX=np.array([0.,.25,.5,.75,1.])
THRESH=np.array([0.,.75,.85,.95,1.,1.05,1.1,1.2,1.35,1.5,2.])
PRIMARY=mf.PERIODS[3:6]
REFERENCE=mf.PERIODS[6:8]
REG=.005
EPS=1e-12
mf.Z=float(norm.isf(.05/(2*len(METHODS)*7*(len(THRESH)-1)*3*2*2)))
def normp(x):
    x=np.maximum(x,EPS)
    return x/x.sum(axis=-1,keepdims=True)
def soft(x):return np.exp(x-logsumexp(x,axis=-1,keepdims=True))
def log(x):return np.log(np.maximum(x,EPS))
def rider_key(e):
    # Consistent composite key even where optional official ID is missing.
    # Collision and spelling drift are not proven absent.
    return (str(e["player_name"]),str(e["prefecture"]),str(int(e["term"])))
def ordered_rows(start,end):
    # Archive members are ordered by month, not necessarily by race date.
    # Sort each month for chronological day-level updates.
    month=None;buf=[]
    for row in iter_races(start,end):
        m=row["features"]["race"]["race_date"][:7]
        if month is not None and m!=month:
            yield from sorted(buf,key=lambda r:(r["features"]["race"]["race_date"],r["features"]["race"]["start_time"],r["race_id"]))
            buf=[]
        month=m;buf.append(row)
    yield from sorted(buf,key=lambda r:(r["features"]["race"]["race_date"],r["features"]["race"]["start_time"],r["race_id"]))
@lru_cache(None)
def geo(n):
    keys,maps=mf.geometry(n)
    ix=np.array(keys["3rentan"],int)-1
    code=ix[:,0]*n*n+ix[:,1]*n+ix[:,2]
    lookup=np.full(n**3,-1,int);lookup[code]=np.arange(len(ix))
    return keys,maps,ix,lookup
def input_only(row):
    return {"race_id":row["race_id"],"features":row["features"],"final_odds":row["final_odds"],"price_phase":row["price_phase"]}
def race_input(row):
    es=row["features"]["entries"];n=len(es);keys,maps,ix,lookup=geo(n)
    p,odds=mf.base_probs(row,keys)
    return dict(row=input_only(row),n=n,keys=keys,maps=maps,ix=ix,lookup=lookup,p=p,odds=odds,joint=p["3rentan"])
def winning_index(row,c):
    a,b,d=[int(i)-1 for i in row["labels"]["finish_order"][:3]]
    i=int(c["lookup"][a*c["n"]**2+b*c["n"]+d])
    if i<0:raise ValueError("winning podium absent")
    return i
def attrs(c):
    es=c["row"]["features"]["entries"]
    f=lambda k:np.array([float(e[k]) for e in es])
    total=np.maximum(f("first_count")+f("second_count")+f("third_count")+f("outside_count"),1.)
    u=np.stack([mf.z(f("score")),mf.z(f("b_count")/total),mf.z((f("nige_count")+f("makuri_count"))/total),
      mf.z((f("sashi_count")+f("mark_count"))/total),mf.z(f("win_rate")),mf.z(f("top3_rate")),
      mf.z(f("age")),mf.z(f("term")),mf.z(f("s_count")/total),(f("line_position")==1).astype(float),
      f("line_position")/3.,f("line_size")/3.],1)
    return u,f("line_id")
def project(c,j,m):return mf.cap(mf.project(j,m,c["keys"],c["maps"]),m)
def lift_book(c,m):
    # Latent ordered podium conditional on a random winning ticket in market m.
    j=c["joint"];p=c["p"]
    if m=="3rentan":return j
    ratio=p[m]/np.maximum(project(c,j,m),EPS)
    return normp(j*ratio[c["maps"][m]].mean(1))
def pl(c,base,pair=None):
    """Sequential contextual choice; exact top-three probabilities, all prefixes."""
    n=c["n"];ix=c["ix"];pair=np.zeros((n,n)) if pair is None else pair
    pair=pair.copy();np.fill_diagonal(pair,0)
    a=soft(base+pair.sum(1))
    u2=base[None,:]+pair.sum(1)[None,:]-pair.T
    np.fill_diagonal(u2,-np.inf);b=soft(u2)
    u3=base[None,None,:]+pair.sum(1)[None,None,:]-pair.T[:,None,:]-pair.T[None,:,:]
    ar=np.arange(n)
    u3[ar,:,ar]=-np.inf;u3[:,ar,ar]=-np.inf
    # Diagonal (impossible prefix a==b) still has >=4 available choices.
    d=soft(u3)
    return normp(a[ix[:,0]]*b[ix[:,0],ix[:,1]]*d[ix[:,0],ix[:,1],ix[:,2]])
def contextual_pair(c):
    u,lid=attrs(c);same=(lid[:,None]==lid[None,:]).astype(float)
    a,b=u[:,None,:],u[None,:,:]
    g=np.stack([same, same*a[...,9],same*b[...,9],a[...,0]*b[...,0],
        a[...,1]*b[...,1],a[...,2]*b[...,3],a[...,3]*b[...,2],
        (1-same)*a[...,9]*b[...,9]*np.minimum(a[...,1],b[...,1]),
        same*np.abs(a[...,1]-b[...,1]),(1-same)*np.abs(a[...,2]-b[...,2]),
        a[...,10]*b[...,0],a[...,11]*b[...,0]],-1)
    g[np.arange(c["n"]),np.arange(c["n"])]=0
    return u,g/max(c["n"]-1,1)
def ising_x(c):
    u,lid=attrs(c);ix=c["ix"];a=u[ix]
    # Fixed-cardinality (sum x_i=3) field and pair interactions.
    out=[a.mean(1)]
    pair=[]
    for i,j in ((0,1),(0,2),(1,2)):
        v,w=a[:,i],a[:,j];same=(lid[ix[:,i]]==lid[ix[:,j]]).astype(float)
        pair.append(np.stack([same,v[:,0]*w[:,0],v[:,1]*w[:,1],v[:,2]*w[:,2],
            v[:,3]*w[:,3],v[:,2]*w[:,3]+v[:,3]*w[:,2],
            np.abs(v[:,1]-w[:,1]),same*np.abs(v[:,10]-w[:,10]),
            (1-same)*v[:,9]*w[:,9],same*(v[:,0]+w[:,0]),
            (1-same)*np.minimum(v[:,1],w[:,1]),np.abs(v[:,2]-w[:,2])],1))
    out.append(np.mean(pair,0))
    return np.concatenate(out,1)
def dirichlet_x(c):
    # Rank-equivariant restricted W log(p)+b; no arbitrary car-number intercept.
    q=c["joint"];lp=log(q);lp-=lp.mean()
    rank=np.empty(len(q),int);rank[np.argsort(-q,kind="stable")]=np.arange(len(q))
    bins=np.minimum(rank*4//len(q),3)
    means=np.array([lp[bins==i].mean() for i in range(4)])
    one=np.eye(4)[bins]
    return np.concatenate([lp[:,None],one,one*lp[:,None],(one[:,:,None]*means[None,None,:]).reshape(len(q),16)],1)
def design(c,name):
    if name=="ising":return ising_x(c)
    if name=="dirichlet":return dirichlet_x(c)
    if name=="dro":
        q=c["joint"];lp=log(q*len(q))/3
        return np.column_stack([lp,lp**2/3,mf.structural(c["row"],c["ix"],True)])
    raise ValueError(name)
def sparsemax(z):
    v=np.sort(z)[::-1];cs=np.cumsum(v)-1
    k=np.flatnonzero(v>cs/np.arange(1,len(v)+1))[-1]+1
    return np.maximum(z-cs[k-1]/k,0)
def grid_joint(c,name,value):
    j=c["joint"];n=c["n"];ix=c["ix"]
    if name=="sparsemax":return normp((1-1e-4)*sparsemax(value*log(j))+1e-4*j)
    if name=="mallows":
        first=np.bincount(ix[:,0],weights=j,minlength=n)
        ranks=np.empty(n,int);ranks[np.argsort(-first,kind="stable")]=np.arange(n)
        r=ranks[ix]
        d=r.sum(1)-(r[:,0]<r[:,1])-(r[:,0]<r[:,2])-(r[:,1]<r[:,2])
        return soft(-value*d)
    if name=="dpp":
        u,_=attrs(c)
        # RBF PSD similarity; quality from market podium marginals.
        feat=u[:,[1,2,3,9,10]]
        diff=feat[:,None,:]-feat[None,:,:]
        K=np.exp(-np.sum(diff**2,2)/(2*value**2))+np.eye(n)*1e-4
        subsets=np.array(c["keys"]["3renpuku"],int)-1
        sub=K[subsets[:,:,None],subsets[:,None,:]]
        det=np.maximum(np.linalg.det(sub),EPS)
        inc=np.bincount(ix.ravel(),weights=np.repeat(j,3),minlength=n)
        quality=np.maximum(inc,EPS)
        ps=normp(det*np.prod(quality[subsets],axis=1))
        mp=c["maps"]["3renpuku"][:,0]
        return normp(j/np.maximum(project(c,j,"3renpuku")[mp],EPS)*ps[mp])
    raise ValueError(name)
def shin_book(o,diag):
    r=1/np.sqrt(o[:,0]*o[:,1]);B=r.sum();a=r*r/B
    if B<=1+1e-10:
        diag["shin_nonoverround_fallbacks"]+=1;return normp(r)
    lo,hi=0.,1.-1e-10
    for _ in range(30):
        z=(lo+hi)/2
        p=2*a/(np.sqrt(z*z+4*(1-z)*a)+z)
        if p.sum()>1:lo=z
        else:hi=z
    if abs(p.sum()-1)>1e-5:
        diag["shin_no_root_fallbacks"]+=1;return normp(r)
    return normp(p)
def information_projection(c,diag):
    # EM / generalized iterative scaling for incompatible observed marginals.
    # Minimizes sum_m KL(observed_m || projected_m); finite iterations.
    j=c["joint"].copy();ms=list(c["keys"])
    for _ in range(16):
        correction=np.zeros_like(j)
        for m in ms:
            ratio=c["p"][m]/np.maximum(mf.project(j,m,c["keys"],c["maps"]),EPS)
            correction+=ratio[c["maps"][m]].mean(1)
        j=normp(j*correction/len(ms))
    diag["ipf_l1_sum"]+=float(np.mean([np.abs(c["p"][m]-mf.project(j,m,c["keys"],c["maps"])).sum() for m in ms]))
    diag["ipf_races"]+=1
    return j
def yager(c,diag):
    # Simultaneous conjunctive evidence; conflict transferred to ignorance.
    # Each market is an evidence source, not independent observations in reality.
    reliability=.5;u=(1-reliability)**len(c["keys"])
    masses=np.prod(np.stack([(1-reliability)+reliability*lift_book(c,m) for m in c["keys"]]),0)-u
    masses=np.maximum(masses,0);ignorance=1-masses.sum()
    if ignorance < -1e-8:raise ValueError("invalid Yager mass")
    diag["yager_ignorance_sum"]+=float(ignorance);diag["yager_races"]+=1
    return normp(masses+max(ignorance,0)/len(masses))
def fit_log(groups,robust=False):
    # Grouped exact conditional multinomial likelihood, no outcome subsampling.
    arrays=[]
    for (mo,n,stage),rows in sorted(groups.items()):
        x=np.stack([r[0] for r in rows]).astype(np.float32)
        base=np.stack([r[1] for r in rows]).astype(np.float32)
        yy=np.array([r[2] for r in rows],int)
        arrays.append((mo,x,base,yy))
    groups.clear()
    d=arrays[0][1].shape[-1];months=sorted({a[0] for a in arrays})
    idx={m:i for i,m in enumerate(months)};total=sum(len(a[3]) for a in arrays)
    sizes=np.zeros(len(months));counts=Counter()
    for mo,x,base,y in arrays:sizes[idx[mo]]+=len(y)
    def objective(b):
        loss=np.zeros(len(months));grad=np.zeros((len(months),d))
        bf=b.astype(np.float32)
        for mo,x,base,y in arrays:
            k=idx[mo]
            for i in range(0,len(y),256):
                xx=x[i:i+256];yy=y[i:i+256];bb=base[i:i+256]
                z=bb+np.einsum("bkd,d->bk",xx,bf,optimize=True)
                logz=logsumexp(z,axis=1)
                jj=np.arange(len(yy))
                loss[k]+=np.sum(logz-z[jj,yy],dtype=np.float64)
                p=np.exp(z-logz[:,None]);p[jj,yy]-=1
                grad[k]+=np.einsum("bk,bkd->d",p,xx,optimize=True,dtype=np.float64)
        if robust:
            # Entropic group DRO over months: smooth worst-month NLL.
            v=loss/sizes;w=soft(v/.1)
            obj=.1*(logsumexp(v/.1)-math.log(len(v)))
            g=w@(grad/sizes[:,None])
        else:obj=loss.sum()/total;g=grad.sum(0)/total
        return obj+REG*(b@b)/2,g+REG*b
    res=minimize(objective,np.zeros(d),jac=True,method="L-BFGS-B",options={"maxiter":80,"ftol":1e-9,"gtol":2e-5})
    if not np.isfinite(res.x).all() or not np.isfinite(res.fun):raise ValueError("invalid fit")
    return res.x.astype(np.float32),dict(coef=res.x.tolist(),converged=bool(res.success),iterations=int(res.nit),objective=float(res.fun),training_choices=total,message=str(res.message),months=months,group_robust=robust)
class History:
    def __init__(self,name):
        self.name=name;self.ids={};self.edges=defaultdict(lambda:[0,0]);self.ratings={}
        self.unknown=0;self.total=0;self.official=defaultdict(set)
        if name=="trueskill":
            import trueskill
            self.env=trueskill.TrueSkill(draw_probability=0)
    def update(self,row):
        es=row["features"]["entries"];ids=[]
        for e in es:
            k=rider_key(e)
            if e.get("player_id"):self.official[k].add(str(e["player_id"]))
            ids.append(self.ids.setdefault(k,len(self.ids)))
        if len(set(ids))!=len(ids):raise ValueError("duplicate composite rider key in race")
        order=[ids[int(i)-1] for i in row["labels"]["finish_order"]]
        if self.name=="trueskill":
            r=[(self.ratings.get(i,self.env.create_rating()),) for i in order]
            rr=self.env.rate(r,ranks=list(range(len(r))))
            self.ratings.update({i:a[0] for i,a in zip(order,rr)})
        else:
            for winner,loser in itertools.combinations(order,2):
                a,b=sorted((winner,loser));v=self.edges[(a,b)];v[0]+=1;v[1]+=int(winner==a)
    def fit(self):
        n=len(self.ids);diag=dict(riders=n,observed_pairs=len(self.edges),composite_keys_with_multiple_official_ids=sum(len(v)>1 for v in self.official.values()))
        if self.name=="trueskill":
            self.mu=np.array([self.ratings[i].mu for i in range(n)])
            self.sd=np.sqrt(np.array([self.ratings[i].sigma for i in range(n)])**2+self.env.beta**2)
            return diag
        ij=np.array(list(self.edges));a,b=ij[:,0],ij[:,1]
        v=np.array(list(self.edges.values()),float);count,win=v[:,0],v[:,1]
        flow=np.log((win+.5)/(count-win+.5))
        if self.name=="hodge":
            L=sparse.coo_matrix((np.r_[count,count,-count,-count],(np.r_[a,b,a,b],np.r_[a,b,b,a])),shape=(n,n)).tocsr()
            rhs=np.bincount(a,weights=count*flow,minlength=n)-np.bincount(b,weights=count*flow,minlength=n)
            self.rating=spsolve(L+sparse.eye(n)*1e-3,rhs)
            residual=flow-(self.rating[a]-self.rating[b])
            self.residual={tuple(k):float(r*w/(w+5)) for k,r,w in zip(ij,residual,count)}
            diag["weighted_residual_fraction"]=float(np.sum(count*residual**2)/max(np.sum(count*flow**2),EPS))
        elif self.name=="rank_centrality":
            wins=(win+.5)/(count+1)
            P=sparse.coo_matrix((np.r_[1-wins,wins],(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
            scale=max(float(np.asarray(P.sum(1)).max()),1)
            P=P/scale;P=P+sparse.diags(1-np.asarray(P.sum(1)).ravel())
            v=np.full(n,1/n)
            for it in range(2000):
                w=.98*(P.T@v)+.02/n
                if np.abs(w-v).sum()<1e-10:break
                v=w
            self.rating=np.log(np.maximum(w*n,EPS));diag["iterations"]=it+1
        elif self.name=="blade_chest":
            # Regularized inner-product variant; antisymmetric bilinear interaction.
            d=3;rng=np.random.default_rng(721);init=np.r_[np.zeros(n),rng.normal(0,.06,2*n*d)]
            total=count.sum();deg=np.bincount(np.r_[a,b],weights=np.r_[count,count],minlength=n)
            pen=.01*np.maximum(deg/total,1/n)
            def f(z):
                s=z[:n];bl=z[n:n+n*d].reshape(n,d);ch=z[n+n*d:].reshape(n,d)
                v=s[a]-s[b]+np.sum(bl[a]*ch[b]-bl[b]*ch[a],1)
                err=(count*expit(v)-win)/total
                gs=np.bincount(a,weights=err,minlength=n)-np.bincount(b,weights=err,minlength=n)
                gb=np.zeros_like(bl);gc=np.zeros_like(ch)
                np.add.at(gb,a,err[:,None]*ch[b]);np.add.at(gb,b,-err[:,None]*ch[a])
                np.add.at(gc,b,err[:,None]*bl[a]);np.add.at(gc,a,-err[:,None]*bl[b])
                loss=np.sum(count*np.logaddexp(0,v)-win*v)/total
                loss+=.5*np.sum(pen*(s*s+(bl*bl+ch*ch).sum(1)))
                return loss,np.r_[gs+pen*s,(gb+pen[:,None]*bl).ravel(),(gc+pen[:,None]*ch).ravel()]
            res=minimize(f,init,jac=True,method="L-BFGS-B",options={"maxiter":100,"ftol":1e-8,"gtol":1e-5})
            self.rating=res.x[:n];self.bl=res.x[n:n+n*d].reshape(n,d);self.ch=res.x[n+n*d:].reshape(n,d)
            diag.update(converged=bool(res.success),iterations=int(res.nit),objective=float(res.fun),message=str(res.message),dimension=d)
        return diag
    def prediction(self,c):
        ids=np.array([self.ids.get(rider_key(e),-1) for e in c["row"]["features"]["entries"]]);ok=ids>=0
        self.unknown+=int((~ok).sum());self.total+=len(ids)
        n=c["n"]
        if self.name=="trueskill":
            mu=np.full(n,self.env.mu);sd=np.full(n,math.hypot(self.env.sigma,self.env.beta))
            mu[ok]=self.mu[ids[ok]];sd[ok]=self.sd[ids[ok]]
            vals=mu+sd*quasi(n)
            a=np.argsort(-vals,axis=1)[:,:3]
            k=c["lookup"][a[:,0]*n*n+a[:,1]*n+a[:,2]]
            counts=np.bincount(k,minlength=len(c["ix"]))
            return normp(counts+.01)
        s=np.zeros(n);s[ok]=self.rating[ids[ok]];pair=np.zeros((n,n))
        if self.name=="hodge":
            for i,j in itertools.combinations(range(n),2):
                a,b=ids[i],ids[j]
                if min(a,b)<0:continue
                r=self.residual.get(tuple(sorted((a,b))),0)
                pair[i,j]=r if a<b else -r;pair[j,i]=-pair[i,j]
            pair/=max(n-1,1)
        if self.name=="blade_chest":
            bl=np.zeros((n,self.bl.shape[1]));ch=bl.copy();bl[ok]=self.bl[ids[ok]];ch[ok]=self.ch[ids[ok]]
            pair=(bl@ch.T-ch@bl.T)/max(n-1,1)
        return pl(c,s,pair)
@lru_cache(None)
def quasi(n):
    return ndtri(np.clip(qmc.Sobol(d=n,scramble=True,seed=20261212).random_base2(10),1e-9,1-1e-9))
class DMA:
    def __init__(self):
        self.w=np.ones(5)/5;self.day=None;self.loss=np.zeros(5);self.count=0
    def next(self,day):
        if self.day==day:return
        if self.count:
            # Past-day averaged log likelihood, fixed power forgetting.
            self.w=soft(.99*log(self.w)-self.loss/self.count)
        self.day=day;self.loss[:]=0;self.count=0
    def predict(self,c):
        u,_=attrs(c)
        self.experts=np.stack([c["joint"],pl(c,u[:,0]),lift_book(c,"3renpuku"),lift_book(c,"2shatan"),lift_book(c,"wide")])
        return normp(self.w@self.experts)
    def observe(self,win):
        self.loss-=log(self.experts[:,win]);self.count+=1
class Experiment:
    def __init__(self,name):
        self.name=name;self.diag=Counter();self.fit_info={}
        self.history=History(name) if name in HISTORY else None
        self.dma=DMA() if name=="dma" else None
        self.groups=defaultdict(list);self.grid_loss=np.zeros(len(GRID.get(name,())))
    def train(self,row):
        name=self.name
        if self.history:self.history.update(row);return
        if name not in GRID and name not in LEARN and not self.dma:return
        c=race_input(row);win=winning_index(row,c);day=row["features"]["race"]["race_date"]
        if self.dma:self.dma.next(day);self.dma.predict(c);self.dma.observe(win);return
        if name in GRID:
            self.grid_loss-=np.array([log(grid_joint(c,name,v)[win]) for v in GRID[name]]);return
        if name=="cdm":
            u,pair=contextual_pair(c);mask=np.ones(c["n"],bool)
            for stage,i in enumerate(row["labels"]["finish_order"][:3]):
                x=np.concatenate([u,pair[:,mask].sum(1)],1)
                base=np.where(mask,0.,-np.inf)
                self.groups[(day[:7],c["n"],stage)].append((x.astype(np.float32),base.astype(np.float32),int(i)-1))
                mask[int(i)-1]=False
        else:
            x=design(c,name);self.groups[(day[:7],c["n"],0)].append((x.astype(np.float32),log(c["joint"]).astype(np.float32),win))
    def fit(self):
        if self.history:self.fit_info=self.history.fit()
        elif self.name in LEARN:self.coef,self.fit_info=fit_log(self.groups,self.name=="dro")
        elif self.name in GRID:
            idx=int(np.argmin(self.grid_loss));self.param=GRID[self.name][idx]
            self.fit_info=dict(grid=list(GRID[self.name]),training_nll=self.grid_loss.tolist(),selected=self.param)
        elif self.dma:self.fit_info=dict(forgetting=.99,experts=["market_trifecta","card_score_PL","trio_lift","exacta_lift","wide_lift"],updates="only prior completed day; prequential evaluation")
        else:self.fit_info=dict(fit=False)
    def predict(self,c,day):
        name=self.name
        if self.history:j=self.history.prediction(c)
        elif name in GRID:j=grid_joint(c,name,self.param)
        elif name=="cdm":
            u,pair=contextual_pair(c);d=u.shape[1]
            j=pl(c,u@self.coef[:d],pair@self.coef[d:])
        elif name in LEARN:j=soft(log(c["joint"])+design(c,name)@self.coef)
        elif name=="shin":
            direct={m:shin_book(o,self.diag) for m,o in c["odds"].items() if m!="wide"}
            direct["wide"]=project(c,direct["3rentan"],"wide")
            return direct
        elif name=="information_projection":j=information_projection(c,self.diag)
        elif name=="yager":j=yager(c,self.diag)
        elif self.dma:self.dma.next(day);j=self.dma.predict(c)
        elif name=="market_projection_control":j=c["joint"]
        else:raise ValueError(name)
        if not np.isfinite(j).all() or not np.isclose(j.sum(),1,atol=1e-7):raise ValueError("invalid joint distribution")
        return {m:project(c,j,m) for m in c["keys"]}
    def observe(self,row,c):
        if self.dma:self.dma.observe(winning_index(row,c))
def actual(row,c,m):
    pay=row["labels"]["payout_yen"][m]
    values=np.array([pay.get("-".join(map(str,k)),0)/100 for k in c["keys"][m]],float)
    h=(values>0).astype(float);mass=3 if m=="wide" else 1
    if h.sum()!=mass:raise ValueError("unexpected winning tickets")
    return h,values,mass
def validate(p,m):
    if not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1,atol=1e-6) or (m=="wide" and p.max()>1/3+1e-6):
        raise ValueError("invalid "+m+" probability")
def countcheck(counts,periods):
    for m in mf.MARKETS:
        ref=json.loads(Path("formula-results",m+".json").read_text())
        for p in periods:
            assert counts[(m,p)]==ref["period_counts"].get(p,0),(m,p,counts[(m,p)],ref["period_counts"].get(p,0))
def smoke():
    n=7;keys,maps,ix,lookup=geo(n);j=np.ones(len(ix))/len(ix)
    c={"n":n,"ix":ix,"keys":keys,"maps":maps,"lookup":lookup,"joint":j}
    np.testing.assert_allclose(pl(c,np.zeros(n)),j)
    for m in keys:
        validate(project(c,j,m),m)
    assert np.isclose(sparsemax(np.array([2.,1.,0.])).sum(),1)
    assert np.isclose(shin_book(np.tile([4.,4.],(5,1)),Counter()).sum(),1)
    print("SMOKE_OK",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--method",choices=METHODS);ap.add_argument("--smoke",action="store_true");args=ap.parse_args()
    smoke()
    if args.smoke:return
    if not args.method:raise ValueError("method required")
    ex=Experiment(args.method);counts=Counter();read=Counter()
    t0=time.monotonic()
    for row in ordered_rows("2023-01-01","2023-12-31"):
        ex.train(row);read["2023"]+=1
        for m in row["final_odds"]:counts[m,mf.PERIODS[1]]+=1
        if read["2023"]%5000==0:print("TRAIN_READ",args.method,read["2023"],flush=True)
    countcheck(counts,[mf.PERIODS[1]])
    ex.fit();print("FIT_COMPLETE",args.method,json.dumps(ex.fit_info,ensure_ascii=False),flush=True)
    # Calibration chooses only probability mixture weight by 2024 log loss,
    # never ROI and never any 2025+ outcome.
    cal=defaultdict(lambda:np.zeros(len(MIX)))
    for row in ordered_rows("2024-01-01","2024-12-31"):
        c=race_input(row);day=row["features"]["race"]["race_date"];pred=ex.predict(c,day)
        for m,p in pred.items():
            validate(p,m);h,_,mass=actual(row,c,m);q=c["p"][m]
            pp=(1-MIX[:,None])*q+MIX[:,None]*p
            cal[m]-=(log(pp)@(h/mass));counts[m,mf.PERIODS[2]]+=1
        ex.observe(row,c);read["2024"]+=1
        if read["2024"]%5000==0:print("CALIBRATION_READ",args.method,read["2024"],flush=True)
    countcheck(counts,[mf.PERIODS[2]])
    mix={m:float(MIX[np.argmin(v)]) for m,v in cal.items()}
    print("CALIBRATION_COMPLETE",args.method,json.dumps(mix),flush=True)
    stat=defaultdict(lambda:np.zeros((len(THRESH),8),float))
    probs=defaultdict(lambda:np.zeros(5,float))
    for row in ordered_rows("2025-01-01","2026-10-31"):
        c=race_input(row);day=row["features"]["race"]["race_date"];pname=mf.PERIODS[mf.period(day)]
        raw=ex.predict(c,day)
        for m,p in raw.items():
            validate(p,m);h,pay,mass=actual(row,c,m);q=c["p"][m];counts[m,pname]+=1
            variants={"raw":p,"calibrated":normp((1-mix[m])*q+mix[m]*p)}
            if args.method=="market_projection_control":variants["direct_market"]=q
            qq=q*mass;o=c["odds"][m][:,0]
            for variant,pr in variants.items():
                validate(pr,m);pp=pr*mass
                probs[(variant,m,pname)]+=np.array([1,-np.sum(h*log(pp))/mass,-np.sum(h*log(qq))/mass,np.sum((h-pp)**2),np.sum((h-qq)**2)])
                sel=(pp*o)[None,:]>=THRESH[:,None];n=sel.sum(1);hits=sel@h
                a=np.stack([n>0,n,sel@qq,hits,sel@pay,hits>0,sel@pp,sel@(qq*o)],1)
                stat[(variant,m,pname,day)]+=a
        ex.observe(row,c);read["evaluation"]+=1
        if read["evaluation"]%5000==0:print("EVALUATION_READ",args.method,read["evaluation"],"elapsed",round(time.monotonic()-t0,1),flush=True)
    countcheck(counts,list(PRIMARY)+list(REFERENCE))
    out={"method":args.method,"source_archive_races":manifest()["complete_races"],"races_read":dict(read),"fit":ex.fit_info,
        "mix_by_market":mix,"calibration_nll":{m:v.tolist() for m,v in cal.items()},"diagnostics":dict(ex.diag),
        "primary_periods":list(PRIMARY),"reference_periods":list(REFERENCE),"thresholds":THRESH.tolist(),
        "simultaneous_approx_z":mf.Z,"results":{},"candidates":[]}
    if ex.history:out["history_unknown_riders_calibration_and_evaluation"]={"unknown":ex.history.unknown,"total":ex.history.total}
    if ex.dma:out["dma_last_weights"]=ex.dma.w.tolist()
    grouped=defaultdict(list)
    for (variant,m,pname,day),a in sorted(stat.items()):grouped[(variant,m,pname)].append(a)
    for (variant,m,pname),aa in grouped.items():
        a=np.stack(aa);s=probs[(variant,m,pname)]
        curves={str(float(t)):mf.summarize(a[:,i,:],counts[(m,pname)]) for i,t in enumerate(THRESH)}
        out["results"].setdefault(variant,{}).setdefault(m,{})[pname]={"probability":{"races":int(s[0]),"log_loss":float(s[1]/s[0]),"market_log_loss":float(s[2]/s[0]),"brier":float(s[3]/s[0]),"market_brier":float(s[4]/s[0])},"curves":curves}
    for variant,markets in out["results"].items():
        for m,ps in markets.items():
            if not all(p in ps for p in PRIMARY):continue
            for t in THRESH[1:]:
                a=[ps[p]["curves"][str(float(t))] for p in PRIMARY]
                good=all(v["roi"] is not None and v["roi"]>.75 and v["lift"] is not None and v["lift"]>1 for v in a)
                if not good:continue
                conf=all(v.get("roi_simultaneous_approx_ci") and v["roi_simultaneous_approx_ci"][0]>.75 and v.get("lift_simultaneous_approx_ci") and v["lift_simultaneous_approx_ci"][0]>1 for v in a)
                profit=all(v["roi"]>1 for v in a)
                profit_conf=conf and all(v["roi_simultaneous_approx_ci"][0]>1 for v in a)
                out["candidates"].append({"variant":variant,"market":m,"threshold":float(t),"primary_roi":[v["roi"] for v in a],"primary_races":[v["races"] for v in a],"primary_participation":[v["participation"] for v in a],"primary_lift":[v["lift"] for v in a],
                    "market_superiority_point":True,"market_superiority_simultaneous_approx":bool(conf),"profit_point":bool(profit),"profit_simultaneous_approx":bool(profit_conf),
                    "reference_roi":{p:ps[p]["curves"][str(float(t))]["roi"] for p in REFERENCE if p in ps}})
    folder=Path("fifteen-output");folder.mkdir(exist_ok=True)
    (folder/(args.method+".json")).write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
    print("DONE",args.method,json.dumps({"races_read":dict(read),"candidates":len(out["candidates"]),"strict":sum(x["market_superiority_simultaneous_approx"] for x in out["candidates"])},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
