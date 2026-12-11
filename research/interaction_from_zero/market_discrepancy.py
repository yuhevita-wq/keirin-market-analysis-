"""Independent market-discrepancy experiments, no previous model weights.
The observation is an exact mutually exclusive ticket. Market mass is normalized
inverse final odds; the realized mass is one per race. No actual purchases.
"""
import argparse, collections as C, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, gammaln
from scipy.optimize import minimize
from scipy.stats import norm

SEED=61211
NAMES=("kliep","subset_scan","prim","emm","copula_tail","multicalibration","mmd","bocpd")
FIELDS={int(p.stem[5:]):dict(np.load(p)) for p in sorted(Path("theory-data").glob("field*.npz"))}
if not FIELDS: raise RuntimeError("missing frozen dataset")
MARKETS=("trio","trifecta")
CUTS=np.array(["2024-01-01","2025-01-01","2025-04-01","2025-07-01","2026-01-01"])
# 0 = through 2023, 1 = 2024, 2/3 = validation, 4/5 = historical test
def period(x):return np.searchsorted(CUTS,x,side="right")
def ix_for(n,m):return np.array(list(itertools.combinations(range(n),3) if m=="trio" else itertools.permutations(range(n),3)),int)
def batches(parts,bs=128,chronological=False):
    if chronological:
        days=sorted(set(np.concatenate([d["date"][np.isin(period(d["date"]),parts)] for d in FIELDS.values()])))
        indexes={n:C.defaultdict(list) for n in FIELDS}
        for n,d in FIELDS.items():
            for i in np.flatnonzero(np.isin(period(d["date"]),parts)):indexes[n][d["date"][i]].append(i)
        for day in days:
            for n,d in FIELDS.items():
                ids=np.array(indexes[n].get(day,[]),int)
                for start in range(0,len(ids),bs):
                    yield n,{k:v[ids[start:start+bs]] for k,v in d.items()}
    else:
        for n,d in FIELDS.items():
            ids=np.flatnonzero(np.isin(period(d["date"]),parts))
            for start in range(0,len(ids),bs):
                yield n,{k:v[ids[start:start+bs]] for k,v in d.items()}
def market(g,m):
    o=g[m+"_price"].astype(float);p=1/o;p/=p.sum(1,keepdims=True)
    return o,p,g[m+"_winner"].astype(int),g[m+"_pay"].astype(float)
# Feature categories are fixed before looking at the outcomes. The market
# reference and ticket grouping use only announced cards and final odds.
# All exact tickets partition into cells within each market.
COLS=("field","class","line_shape","pressure","odds_band","rank_pattern","role_pattern","line_topology","strongest_line_count","top2_count","bottom2_count","leader_count","winner_rank_band")
BASE=np.array([5,5,5,5,9,27,64,5,4,4,4,4,3],dtype=np.int64)
def enc(x,base=BASE):
    z=np.zeros(x.shape[:-1],np.int64)
    for j,b in enumerate(base):z=z*b+x[...,j]
    return z
def dec(z,base=BASE):
    a=np.empty((len(z),len(base)),np.int16);q=z.copy()
    for j in range(len(base)-1,-1,-1):a[:,j]=q%base[j];q//=base[j]
    return a
def features(n,g,m,ix,o):
    b=len(o);c=len(ix);r=g["sr"].astype(int);role=g["role"].astype(int);line=g["line"];size=g["size"]
    def broad(x):return np.broadcast_to(np.asarray(x)[:,None],(b,c))
    def constant(x):return np.full((b,c),x)
    cls=np.array([{"S":0,"A":1,"L":2}.get(str(x)[:1],3) for x in g["cls"]])
    shape=np.clip((role==1).sum(1)+(role==0).sum(1)-1,0,4)
    # 0 missing; 1 none, 2 one, 3 two, 4 >=3 active line leaders
    br=g["b"];known=np.isfinite(br)|(role!=1)
    pressure=np.where(known.all(1),1+np.minimum(3,((role==1)&(br>=.30)).sum(1)),0)
    rb=np.where(r<=2,0,np.where(r>=n-1,2,1));rr=rb[:,ix];ro=role[:,ix];li=line[:,ix];sr=r[:,ix]
    if m=="trio":rr=np.sort(rr,axis=2);ro=np.sort(ro,axis=2)
    same=(li[:,:,0]==li[:,:,1]);same2=(li[:,:,0]==li[:,:,2]);same3=(li[:,:,1]==li[:,:,2])
    topo=np.where(same&same2,4,np.where(same,1,np.where(same2,2,np.where(same3,3,0))))
    if m=="trio":topo=np.where(topo==4,2,np.where(topo>0,1,0))
    best=np.any((r[:,None,:]==1)&(line[:,:,None]==line[:,None,:]),axis=2)
    x=np.stack([constant(n-5),broad(cls),broad(shape),broad(pressure),np.digitize(o,[5,10,20,40,80,160,320,640]),
        rr[:,:,0]*9+rr[:,:,1]*3+rr[:,:,2],ro[:,:,0]*16+ro[:,:,1]*4+ro[:,:,2],topo,
        best[:,ix].sum(2),(sr<=2).sum(2),(sr>=n-1).sum(2),(ro==1).sum(2),
        rr[:,:,0] if m=="trifecta" else constant(0)],axis=-1).astype(np.int16)
    if np.any(x<0) or np.any(x>=BASE):raise ValueError("feature range")
    return x
# columns N, market E, observed C, actual payout units, squared payout units
def aggregate(m,parts):
    store=C.defaultdict(lambda:np.zeros(5))
    for n,g in batches(parts):
        o,p,w,pay=market(g,m);x=features(n,g,m,ix_for(n,m),o);code=enc(x);u,inv=np.unique(code.ravel(),return_inverse=True);j=inv.reshape(code.shape)[np.arange(len(w)),w]
        a=np.stack([np.bincount(inv,minlength=len(u)),np.bincount(inv,weights=p.ravel(),minlength=len(u)),np.bincount(j,minlength=len(u)),np.bincount(j,weights=pay,minlength=len(u)),np.bincount(j,weights=pay**2,minlength=len(u))],axis=1)
        for k,v in zip(u,a):store[int(k)]+=v
    return store
def table(store):
    k=np.array(sorted(store),np.int64);return dec(k),np.array([store[int(i)] for i in k]),k
def ratio(a,prior=20):return (a[...,2]+prior)/(a[...,1]+prior)
def poisson(c,e):
    return c*np.log(np.maximum(c,1e-15)/np.maximum(e,1e-15))-c+e
def group(x,a,cols):
    k=enc(x[:,cols],BASE[list(cols)]);u,inv=np.unique(k,return_inverse=True)
    v=np.zeros((len(u),a.shape[1]));np.add.at(v,inv,a)
    return u,v
def lookup(keys,values,q,default=1.):
    if not len(keys):return np.full(q.shape,default)
    i=np.searchsorted(keys,q);safe=np.minimum(i,len(keys)-1)
    return np.where((i<len(keys))&(keys[safe]==q),values[safe],default)
def support(a,b):return (a[:,1]>=25)&(a[:,2]>=20)&(b[:,1]>=15)&(b[:,2]>=15)
def match_group(x,a,cols,other):
    u,v=group(x,a,cols);xx,aa=other;uu,vv=group(xx,aa,cols)
    w=np.stack([lookup(uu,vv[:,j],u,0) for j in range(5)],axis=1)
    return u,v,w
def pooled(t0,t1):
    a=t0.copy()
    for k,v in t1.items():a[k]=a.get(k,np.zeros(5))+v
    return table(a)
def kliep(t0,t1):
    # Direct density ratio via nonnegative additive categorical kernels.
    # Exact KLIEP constraint E_market[r]=1. No separate outcome probability model.
    x,a,_=pooled(t0,t1)
    use=[0,1,2,3,4,5,6,7,8,9,10,11,12]
    # Include a small set of interaction kernels as well as single categories.
    sets=[(j,) for j in use]+[(4,5),(4,6),(4,7),(2,7),(3,7),(5,7),(6,7),(0,5),(8,9)]
    maps=[];cols=[];z=[]
    for ss in sets:
        u,inv=np.unique(enc(x[:,ss],BASE[list(ss)]),return_inverse=True)
        mass=np.bincount(inv,weights=a[:,1]);valid=mass>=35
        mp=np.full(len(u),-1,int);mp[valid]=np.arange(valid.sum())+len(z)
        cols.append(mp[inv]);z.extend((mass[valid]/a[:,1].sum()).tolist());maps.append((ss,u,mp))
    Z=np.array(z);A=np.stack(cols,axis=1);mask=A>=0;safe=np.maximum(A,0)
    # Component 0 is uniform. Mixture weights sum to one; EM maximizes
    # sum actual counts log(r(x)) with normalization constraint.
    weights=np.r_[.6,np.full(len(Z),.4/max(1,len(Z)))]
    for i in range(60):
        r=weights[0]+(weights[1:][safe]/Z[safe]*mask).sum(1)
        new=np.r_[(a[:,2]*weights[0]/r).sum(),np.bincount(safe.ravel(),weights=((a[:,2]/r)[:,None]*weights[1:][safe]/Z[safe]*mask).ravel(),minlength=len(Z))]
        # Weak uniform shrinkage to reduce sparse kernel instability.
        new[0]+=100;new[1:]+=.05;new/=new.sum()
        if np.abs(new-weights).sum()<1e-6:weights=new;break
        weights=new
    def score(x):
        q=np.full(x.shape[:-1],weights[0])
        for ss,u,mp in maps:
            j=lookup(u,mp,enc(x[...,ss],BASE[list(ss)]),-1).astype(int);valid=j>=0;safe=np.maximum(j,0)
            q+=weights[1:][safe]/Z[safe]*valid
        return q
    return score,{"kernels":len(Z),"iterations":i+1,"market_normalization":float(np.dot(score(x),a[:,1])/a[:,1].sum()),"max_fit_ratio":float(score(x).max())}
def subset_scan(t0,t1):
    x,a,_=table(t0);xx,aa,_=table(t1);other=(xx,aa);rules=[]
    # Linear-time subset scanning theorem for Poisson likelihood: sort by C/E,
    # scan prefixes of disjoint strata within each fixed partition.
    sets=[(4,5),(4,6),(4,7),(4,8),(4,9),(4,10),(0,4,7),(2,4,7),(3,4,7),(4,5,7),(4,6,7),(4,8,9)]
    for ss in sets:
        u,v,w=match_group(x,a,ss,other);ok=(v[:,1]>=8)&(v[:,2]>0)
        order=np.flatnonzero(ok);order=order[np.argsort(-v[order,2]/v[order,1])]
        if not len(order):continue
        z=np.cumsum(v[order],axis=0);b=np.cumsum(w[order],axis=0)
        f=poisson(z[:,2],z[:,1]);valid=(z[:,2]>z[:,1])&support(z,b)&(ratio(z)>=1.25)&(ratio(b)>=1.15)
        if not valid.any():continue
        k=np.argmax(np.where(valid,f,-np.inf));ii=order[:k+1];idx=np.sort(ii);rr=min(float(ratio(z[k])),float(ratio(b[k])))
        rules.append((ss,u[idx],rr,float(f[k])))
    def score(x):
        q=np.ones(x.shape[:-1])
        for ss,u,r,f in rules:q=np.maximum(q,lookup(u,np.full(len(u),r),enc(x[...,ss],BASE[list(ss)]),1))
        return q
    return score,{"scans":[{"columns":[COLS[i] for i in ss],"cells":u.tolist(),"conservative_lift":r,"llr":f} for ss,u,r,f in rules]}
def prim(t0,t1):
    x,a,_=table(t0);xx,aa,_=table(t1);boxes=[];available=np.ones(len(x),bool)
    # Patient rule induction: remove up to one category at a step, retain >=
    # 80% of expected mass at each step, then paste back if helpful.
    for box in range(10):
        mask=available.copy();bounds=[set(range(int(b))) for b in BASE];best=None
        for step in range(50):
            v=a[mask].sum(0)
            if v[1]<35:break
            good=[]
            for j in range(len(BASE)):
                vals=x[mask,j];av=a[mask]
                sums=np.stack([np.bincount(vals,weights=av[:,k],minlength=BASE[j]) for k in range(a.shape[1])],axis=1)
                for c in sorted(bounds[j]):
                    z=v-sums[c]
                    if sums[c,0]<=0 or z[1]<max(35,.80*v[1]) or z[1]>=v[1]-1e-9:continue
                    gain=ratio(z)-ratio(v)
                    if gain>1e-7:good.append((gain,j,c,z))
            if not good:break
            _,j,c,z=max(good,key=lambda v:v[0]);bounds[j].remove(c);mask&=x[:,j]!=c
            bmask=np.ones(len(xx),bool)
            for h,s in enumerate(bounds):bmask&=np.isin(xx[:,h],list(s))
            w=aa[bmask].sum(0)
            if z[1]>=35 and w[1]>=20 and z[2]>=25 and w[2]>=15 and ratio(z)>=1.25 and ratio(w)>=1.15:
                value=min(ratio(z),ratio(w))*math.log1p(z[1]+w[1])
                if best is None or value>best[0]:best=(value,[sorted(s) for s in bounds],min(float(ratio(z)),float(ratio(w))))
        if best is None:break
        _,bb,r=best
        # Pasting: enlarge the selected box only when its discovery density
        # ratio improves and the 2024 check remains above the gate.
        for _ in range(12):
            ma=np.ones(len(x),bool);mb=np.ones(len(xx),bool)
            for j,s in enumerate(bb):ma&=np.isin(x[:,j],s);mb&=np.isin(xx[:,j],s)
            old=a[ma].sum(0);cand=None
            for j,s in enumerate(bb):
                for c in set(range(int(BASE[j])))-set(s):
                    nb=[v.copy() for v in bb];nb[j]=sorted(s+[c])
                    ca=np.ones(len(x),bool);cb=np.ones(len(xx),bool)
                    for h,v in enumerate(nb):ca&=np.isin(x[:,h],v);cb&=np.isin(xx[:,h],v)
                    u=a[ca].sum(0);v=aa[cb].sum(0)
                    if ratio(u)>ratio(old)+1e-6 and ratio(v)>=1.15 and (cand is None or ratio(u)>cand[0]):cand=(ratio(u),nb,min(float(ratio(u)),float(ratio(v))))
            if cand is None:break
            _,bb,r=cand
        boxes.append((bb,r));used=np.ones(len(x),bool)
        for j,s in enumerate(bb):used&=np.isin(x[:,j],s)
        available&=~used
    def score(x):
        q=np.ones(x.shape[:-1])
        for bb,r in boxes:
            ok=np.ones(q.shape,bool)
            for j,s in enumerate(bb):ok&=np.isin(x[...,j],s)
            q=np.where(ok,np.maximum(q,r),q)
        return q
    return score,{"boxes":[{"allowed":dict(zip(COLS,bb)),"conservative_lift":r} for bb,r in boxes]}
def emm(t0,t1):
    x,a,_=table(t0);xx,aa,_=table(t1);rules=[]
    # Exceptional model: compare conditional rank/role/topology distribution
    # against market after the global outcome-specific calibration is removed.
    for ctx in [(0,),(1,),(2,),(3,),(0,2),(1,3),(2,3)]:
        for out in [(5,),(6,),(7,),(8,9),(5,7),(6,7)]:
            ss=ctx+out;u,v,w=match_group(x,a,ss,(xx,aa));cc=dec(u,BASE[list(ss)])
            uc=enc(cc[:,:len(ctx)],BASE[list(ctx)]);uo=enc(cc[:,len(ctx):],BASE[list(out)])
            global_keys,global_val=group(x,a,out);gu,gv=group(xx,aa,out)
            r0=lookup(global_keys,ratio(global_val),uo);r1=lookup(gu,ratio(gv),uo)
            for c in np.unique(uc):
                ii=np.flatnonzero(uc==c);v0=v[ii];v1=w[ii]
                # KL divergence between observed conditional law and
                # globally calibrated market conditional law within context.
                def divergence(v,r):
                    p=(v[:,2]+.1)/(v[:,2].sum()+.1*len(v))
                    q=(v[:,1]*r+.1)/(v[:,1]*r).sum()+0 # renormalize smoothing
                    q/=q.sum()
                    return float(np.sum(p*np.log(p/np.maximum(q,1e-15))))
                if v0[:,1].sum()<100 or v1[:,1].sum()<50:continue
                d0=divergence(v0,r0[ii]);d1=divergence(v1,r1[ii])
                ok=support(v0,v1)&(ratio(v0)>1.25)&(ratio(v1)>1.15)&(ratio(v0)/r0[ii]>1.10)&(ratio(v1)/r1[ii]>1.05)
                for j in ii[ok]:
                    rules.append((min(d0,d1)*math.sqrt(v[j,1]),ss,int(u[j]),min(float(ratio(v[j])),float(ratio(w[j]))),d0,d1))
    rules=sorted(rules,reverse=True)[:80]
    def score(x):
        q=np.ones(x.shape[:-1])
        for _,ss,u,r,d0,d1 in rules:q=np.where(enc(x[...,ss],BASE[list(ss)])==u,np.maximum(q,r),q)
        return q
    return score,{"exceptional_cells":[{"columns":[COLS[i] for i in ss],"code":u,"lift":r,"kl_early":d0,"kl_2024":d1} for _,ss,u,r,d0,d1 in rules]}
def multicalibration(t0,t1):
    x,a,_=table(t0);xx,aa,_=table(t1);allx,allv,_=pooled(t0,t1)
    # Iterative group calibration in probability-ratio space. Update group
    # with largest normalized calibration error; freeze on discovery only.
    adj=np.ones(len(allx));rules=[];groups=[]
    for ss in [(4,),(0,4),(1,4),(2,4),(3,4),(4,5),(4,6),(4,7),(4,8),(4,9),(4,10),(0,4,7),(2,4,7),(3,4,7),(4,5,7),(4,6,7)]:
        u,inv=np.unique(enc(allx[:,ss],BASE[list(ss)]),return_inverse=True)
        _,v,w=match_group(x,a,ss,(xx,aa));u0,_=group(x,a,ss); # only stable supported early and 2024 cells
        ok=lookup(u0,support(v,w).astype(float),u,0)>0
        obs=np.bincount(inv,weights=allv[:,2]);exp=np.bincount(inv,weights=allv[:,1])
        groups.append((ss,u,inv,ok,obs,exp))
    for _ in range(100):
        best=None
        for ss,u,inv,ok,c,e in groups:
            current=np.bincount(inv,weights=allv[:,1]*adj,minlength=len(u))
            residual=(c-current)/np.sqrt(np.maximum(current,1))
            z=np.where(ok,np.abs(residual),0);j=int(z.argmax())
            if z[j]>3 and (best is None or z[j]>best[0]):
                factor=float(np.clip((c[j]+10)/(current[j]+10),.7,1.4))
                best=(z[j],ss,int(u[j]),inv==j,factor)
        if best is None:break
        _,ss,u,mask,f=best;adj[mask]*=f;rules.append((ss,u,f))
    def score(x):
        q=np.ones(x.shape[:-1])
        for ss,u,f in rules:q*=np.where(enc(x[...,ss],BASE[list(ss)])==u,f,1)
        return q
    return score,{"updates":[{"columns":[COLS[i] for i in ss],"code":u,"factor":f} for ss,u,f in rules],"iterations":len(rules)}
def mmd(t0,t1):
    # RBF random Fourier kernel mean embedding; the witness estimates where
    # realized results have excess density relative to market predictions.
    x,a,_=table(t0);xx,aa,_=table(t1);rng=np.random.default_rng(SEED)
    width=3.;W=rng.normal(size=(int(BASE.sum()),96))/width;bias=rng.uniform(0,2*np.pi,96)
    offsets=np.r_[0,np.cumsum(BASE)[:-1]]
    def phi(x):
        v=np.zeros(x.shape[:-1]+(96,),np.float32)
        for j in range(len(BASE)):v+=W[offsets[j]+x[...,j]].astype(np.float32)
        return (np.cos(v+bias.astype(np.float32))*math.sqrt(2/96)).astype(np.float32)
    def mean(x,a):
        diff=np.zeros(96)
        for k in range(0,len(x),4096):
            z=phi(x[k:k+4096]);v=a[k:k+4096]
            diff+=(v[:,2]/a[:,2].sum()-v[:,1]/a[:,1].sum())@z
        return diff
    d0=mean(x,a);d1=mean(xx,aa);direction=(d0+d1)/2
    def witness(x):
        shape=x.shape[:-1];flat=x.reshape(-1,len(BASE));out=[]
        for k in range(0,len(flat),4096):out.append(phi(flat[k:k+4096])@direction)
        return np.concatenate(out).reshape(shape)
    # Convert witness to actual/market frequency ratio on fixed 2021–23
    # quantile intervals, checked separately in 2024; not a probability model.
    v=witness(x);cuts=np.unique(np.quantile(v,np.linspace(.0,1,21)[1:-1]))
    b=np.digitize(v,cuts);bb=np.digitize(witness(xx),cuts);K=len(cuts)+1
    s=np.zeros((K,5));t=s.copy();np.add.at(s,b,a);np.add.at(t,bb,aa)
    rr=np.where(support(s,t),np.minimum(ratio(s),ratio(t)),1.)
    return lambda x:rr[np.digitize(witness(x),cuts)],{"mmd2_early":float(d0@d0),"mmd2_2024":float(d1@d1),"witness_alignment":float(d0@d1),"bins":[{"bin":i,"lift":float(rr[i]),"early":s[i].tolist(),"2024":t[i].tolist()} for i in range(K)]}
def pair_codes(n,g,p,ix):
    # finite upper-tail dependence for discrete podium indicators; compare
    # conditional joint exceedance / min(marginals), not asymptotic copula
    # limit (which cannot be identified from a binary podium alone).
    inc=np.eye(n)[ix].sum(1);q=p@inc;ii,jj=np.triu_indices(n,1)
    qij=p@(inc[:,ii]*inc[:,jj])
    r=g["sr"];role=g["role"];line=g["line"]
    a=np.minimum(role[:,ii],role[:,jj]);b=np.maximum(role[:,ii],role[:,jj])
    low=np.minimum(q[:,ii],q[:,jj]);high=np.maximum(q[:,ii],q[:,jj])
    code=(n-5)*2+(line[:,ii]==line[:,jj]).astype(int)
    code=(code*4+a)*4+b
    code=(code*5+np.minimum(4,(low*5).astype(int)))*5+np.minimum(4,(high*5).astype(int))
    code=code*3+(r[:,ii]<=2).astype(int)+(r[:,jj]<=2).astype(int)
    return code.astype(int),q[:,ii],q[:,jj],qij,ii,jj
def copula(m):
    def train(parts):
        acc=np.zeros((5*2*4*4*5*5*3,7))
        for n,g in batches(parts):
            o,p,w,pay=market(g,m);ix=ix_for(n,m);code,qa,qb,qab,ii,jj=pair_codes(n,g,p,ix)
            h=g["finish"]<=3;a=h[:,ii];b=h[:,jj]
            cols=[np.ones_like(qa),a,b,a&b,qa,qb,qab]
            for j,v in enumerate(cols):np.add.at(acc[:,j],code.ravel(),v.ravel())
        return acc
    a=train([0]);b=train([1])
    def dep(v):
        n,ha,hb,hab,ea,eb,eab=v.T
        tail=(hab+10)/(np.minimum(ha,hb)+10)
        mtail=(eab+10)/(np.minimum(ea,eb)+10)
        excess=tail/mtail
        lift=(hab+20)/(eab+20)
        return excess,lift,tail,mtail
    e0,r0,t0,m0=dep(a);e1,r1,t1,m1=dep(b)
    ok=(a[:,6]>=30)&(b[:,6]>=20)&(e0>1.1)&(e1>1.1)&(r0>1.2)&(r1>1.15)
    rr=np.where(ok,np.minimum(r0,r1),1.)
    def score(n,g,m,ix,o,p,x):
        code,qa,qb,qab,ii,jj=pair_codes(n,g,p,ix);v=rr[code]
        matrix=np.ones((len(g["score"]),n,n));matrix[:,ii,jj]=v;matrix[:,jj,ii]=v
        return np.maximum.reduce([matrix[:,ix[:,0],ix[:,1]],matrix[:,ix[:,0],ix[:,2]],matrix[:,ix[:,1],ix[:,2]]])
    return score,{"stable_tail_cells":[{"code":int(j),"early_tail":float(t0[j]),"early_market_tail":float(m0[j]),"2024_tail":float(t1[j]),"2024_market_tail":float(m1[j]),"joint_lift":float(rr[j]),"early_pairs":int(a[j,0]),"2024_pairs":int(b[j,0])} for j in np.flatnonzero(ok)],"note":"finite discrete tail proxy, no asymptotic copula claim; exact-ticket score is a pair-group heuristic"}
# BOCPD model: Gamma-Poisson rate on observed daily hits with expected market
# count as exposure. Run-length posterior truncated at 120 active observations.
# Independent categorical group states; predictions for an entire day frozen
# before ANY outcome from that day is fed back.
def bocpd_scores(m):
    cols=(0,4,7,9);K=int(np.prod(BASE[list(cols)]));days=sorted(set(np.concatenate([d["date"] for d in FIELDS.values()])))
    dayidx={d:i for i,d in enumerate(days)};E=np.zeros((len(days),K));H=E.copy()
    for n,g in batches(range(6)):
        o,p,w,pay=market(g,m);x=features(n,g,m,ix_for(n,m),o);k=enc(x[...,cols],BASE[list(cols)])
        d=np.array([dayidx[v] for v in g["date"]]);np.add.at(E,(np.broadcast_to(d[:,None],k.shape).ravel(),k.ravel()),p.ravel());np.add.at(H,(d,k[np.arange(len(w)),w]),1)
    R=121;logw=np.full((K,R),-np.inf);logw[:,0]=0;alpha=np.full((K,R),10.);beta=alpha.copy();pred=np.ones_like(E);change=np.zeros(K);hazard=1/60
    for day in range(len(days)):
        # One-step predictive mean with hazard (new segment prior mean=1).
        pred[day]=(1-hazard)*(np.exp(logw)*(alpha/beta)).sum(1)+hazard
        ii=np.flatnonzero(E[day]>0)
        if not len(ii):continue
        y=H[day,ii,None];ex=E[day,ii,None];a=alpha[ii];b=beta[ii];lw=logw[ii]
        def ll(a,b):return gammaln(a+y)-gammaln(a)-gammaln(y+1)+a*np.log(b/(b+ex))+y*np.log(ex/(b+ex))
        growth=lw+ll(a,b)+math.log1p(-hazard)
        cp=ll(np.full_like(y,10),np.full_like(y,10)).ravel()+math.log(hazard)+logsumexp(lw,axis=1)
        new=np.concatenate([cp[:,None],growth[:,:R-1]],1);new-=logsumexp(new,axis=1,keepdims=True)
        logw[ii]=new;alpha[ii]=np.concatenate([10+y,a[:,:R-1]+y],1);beta[ii]=np.concatenate([10+ex,b[:,:R-1]+ex],1)
        change[ii]+=np.exp(new[:,0])
    def score(n,g,m,ix,o,p,x):
        d=np.array([dayidx[v] for v in g["date"]]);k=enc(x[...,cols],BASE[list(cols)])
        return pred[d[:,None],k]
    return score,{"groups":K,"days":len(days),"hazard":hazard,"max_run_length":R-1,"max_predictive_ratio":float(pred.max()),"mean_posterior_change_mass":float(change.sum()/max(1,(E>0).sum())),"note":"daily chronological updates including validation and test; only prior days inform each score; Poisson approximation to categorical outcomes"}
# The theory score is a discrepancy statistic, not asserted to be exact
# ticket probability (especially scan, EMM, MMD and copula). The economic
# test uses actual payouts. No rule purchases the whole race universe.
RULES=[(k,v) for k in (1,3,5) for v in (1.3333333333,1.5,1.75,2.,2.5,3.)]
def evaluate(m,predict,parts,rules):
    store=C.defaultdict(list)
    if not rules:return store
    for n,g in batches(parts):
        o,p,w,pay=market(g,m);ix=ix_for(n,m);x=features(n,g,m,ix,o);s=predict(n,g,m,ix,o,p,x)
        if s.shape!=o.shape or not np.isfinite(s).all():raise ValueError("invalid discrepancy scores")
        # Rank by discrepancy, then lower market probability index is NOT
        # favored in ties; stable canonical order is deterministic.
        order=np.argsort(-s,axis=1,kind="stable")[:,:max(k for k,v in rules)]
        for k,v in rules:
            j=order[:,:k];z=np.take_along_axis(s,j,1);ok=(z>=v)&(z*np.take_along_axis(p*o,j,1)>=1.)
            cnt=ok.sum(1);hit=((j==w[:,None])&ok).any(1);expected=(np.take_along_axis(p,j,1)*ok).sum(1)
            for i in np.flatnonzero(cnt):
                store[k,v].append((str(g["date"][i]),int(cnt[i]),float(expected[i]),int(hit[i]),float(pay[i]*hit[i])))
    return store
def metrics(rows):
    if not rows:return {"races":0,"tickets":0,"expected_hits":0.,"hits":0,"actual_hit_rate":None,"market_hit_rate":None,"lift":None,"roi":None,"roi_without_largest":None}
    a=np.asarray([r[1:] for r in rows],float);t,e,h,y=a.sum(0);n=len(rows)
    return {"races":n,"tickets":int(t),"expected_hits":float(e),"hits":int(h),"actual_hit_rate":float(h/n),"market_hit_rate":float(e/n),"lift":float(h/e) if e else None,"roi":float(y/t),"stake_yen":int(t*100),"return_yen":round(y*100),"profit_yen":round((y-t)*100),"roi_without_largest":float((y-a[:,3].max())/t)}
def ci(rows):
    days=C.defaultdict(lambda:np.zeros(4))
    for d,t,e,h,y in rows:days[d]+=np.array([t,e,h,y])
    if len(days)<20:return None
    a=np.array(list(days.values()));rng=np.random.default_rng(SEED);z=[]
    for _ in range(2000):
        t,e,h,y=a[rng.integers(0,len(a),len(a))].sum(0)
        z.append([y/t,h/e])
    b=np.quantile(z,[.025,.975],axis=0)
    return {"roi":b[:,0].tolist(),"lift":b[:,1].tolist()}
def gate(a,b,c):
    return bool(min(a["races"],b["races"])>=100 and min(a["hits"],b["hits"])>=10 and min(a["roi"],b["roi"])>1 and c["roi"]>=1.10 and c["roi_without_largest"]>1 and min(a["lift"],b["lift"])>1)
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--theory",choices=NAMES,required=True);arg=parser.parse_args()
    name=arg.theory;out=Path("market-discrepancy-output")/name;out.mkdir(parents=True,exist_ok=True)
    report={"theory":name,"coverage":sum(len(g["date"]) for g in FIELDS.values()),"markets":{},"limitations":["historical final odds, not verified actionable pre-close prices","overlap with earlier studies; no prospective proof","observational adaptations, not exact original-domain reproductions","structural bins and thresholds explicitly provisional","multiple comparisons, no strategy deployment","only complete trio and trifecta joint archive; no girls with adequate card data","equal-stake historical simulation; no real purchases"]}
    for m in MARKETS:
        if name=="copula_tail":pred,diag=copula(m)
        elif name=="bocpd":pred,diag=bocpd_scores(m)
        else:
            t0=aggregate(m,[0]);t1=aggregate(m,[1])
            print("AGGREGATE",name,m,len(t0),len(t1),flush=True)
            fn={"kliep":kliep,"subset_scan":subset_scan,"prim":prim,"emm":emm,"multicalibration":multicalibration,"mmd":mmd}[name]
            f,diag=fn(t0,t1);pred=lambda n,g,m,ix,o,p,x:f(x)
        (out/(m+"_fit.json")).write_text(json.dumps(diag,ensure_ascii=False,indent=2))
        print("FIT",name,m,json.dumps({k:(len(v) if isinstance(v,list) and len(v)>12 else v) for k,v in diag.items()},ensure_ascii=False),flush=True)
        v1=evaluate(m,pred,[2],RULES);v2=evaluate(m,pred,[3],RULES);rows=[]
        for k,v in RULES:
            a=metrics(v1[k,v]);b=metrics(v2[k,v]);c=metrics(v1[k,v]+v2[k,v])
            rows.append({"k":k,"threshold":v,"q1":a,"q2":b,"pooled":c,"eligible":gate(a,b,c)})
        valid=[r for r in rows if r["eligible"]]
        lock=max(valid,key=lambda r:(min(r["q1"]["roi"],r["q2"]["roi"]),r["pooled"]["races"])) if valid else None
        # A rejected diagnostic is recorded separately, never promoted.
        supported=[r for r in rows if min(r["q1"]["races"],r["q2"]["races"])>=100 and min(r["q1"]["hits"],r["q2"]["hits"])>=10]
        best=max(supported,key=lambda r:min(r["q1"]["roi"],r["q2"]["roi"])) if supported else None
        (out/(m+"_locked.json")).write_text(json.dumps(lock,ensure_ascii=False,indent=2))
        print("VALIDATION",name,m,json.dumps({"locked":lock,"best_supported":best,"rules":rows},ensure_ascii=False),flush=True)
        test=None
        if lock:
            key=(lock["k"],lock["threshold"]);t1=evaluate(m,pred,[4],[key])[key];t2=evaluate(m,pred,[5],[key])[key]
            a=metrics(t1);b=metrics(t2);c=metrics(t1+t2);bounds=ci(t1+t2)
            passed=bool(gate(a,b,c) and c["roi"]>=1.15 and bounds and bounds["roi"][0]>1 and bounds["lift"][0]>1)
            test={"2025_h2":a,"2026_h1":b,"pooled":c,"daily_ci95":bounds,"historical_pass":passed}
        report["markets"][m]={"fit_file":m+"_fit.json","validation_rules":rows,"best_supported":best,"locked":lock,"test":test}
        print("MARKET_RESULT",name,m,json.dumps({"best_supported":best,"locked":lock,"test":test},ensure_ascii=False),flush=True)
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("DONE",name,flush=True)
if __name__=="__main__":main()
