"""Eight separate mathematical adaptations. The research unit is a full race.
All fitted parameters use pre-2025 races only. 2025 H1 locks rules, later blocks
are diagnostics/held-out relative to this fit (not untouched by prior research).
No live purchases. Market = normalized final inverse odds.
"""
import argparse,collections as C,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import f_oneway,levene
from scipy.linalg import lstsq
SEED=20261211
THEORIES=["higher_order","hodge","max_entropy","frustration","pid","context_choice","invariant_causal","compositional"]
FIELDS={}
for p in sorted(Path("theory-data").glob("field*.npz")):
    n=int(p.stem[5:]);FIELDS[n]={k:v for k,v in np.load(p).items()}
if not FIELDS:raise RuntimeError("no prepared races")
def period(d):
    return np.searchsorted(["2025-01-01","2025-04-01","2025-07-01","2026-01-01"],d,side="right")
def comb(n):return np.array(list(itertools.permutations(range(n),3)),int)
def tri(n):return np.array(list(itertools.combinations(range(n),3)),int)
def normp(price):
    p=1./price;return p/p.sum(axis=1,keepdims=True)
def batches(split,cap=None,bs=128):
    rng=np.random.default_rng(SEED)
    for n,d in FIELDS.items():
        idx=np.flatnonzero(np.isin(period(d["date"]),split))
        if cap is not None:
            # proportionate sampling per field; independent of result
            total=sum(np.isin(period(v["date"]),split).sum() for v in FIELDS.values())
            count=max(1,int(cap*len(idx)/max(total,1)))
            if len(idx)>count:idx=np.sort(rng.choice(idx,count,replace=False))
        for start in range(0,len(idx),bs):
            ii=idx[start:start+bs];g={k:v[ii] for k,v in d.items()}
            yield n,g
def standardized(g):
    s=g["score"];return np.clip((s-s.mean(1,keepdims=True))/np.maximum(s.std(1,keepdims=True),.5),-4,4)
def bval(g):return np.nan_to_num(g["b"],nan=.25).clip(0,1)
def types(n,g):
    band=np.where(g["sr"]<=2,0,np.where(g["sr"]>=n-1,2,1))
    return (band*4+g["role"]).astype(int)
def context(n,g):
    s=standardized(g);b=bval(g);line=g["line"];same=line[:,:,None]==line[:,None,:]
    eye=np.eye(n,dtype=bool)[None];team=same&~eye;rivals=~same
    lead=g["role"]==1
    return s,b,team,rivals,lead
def incidence(n,ix):
    return np.eye(n,dtype=float)[ix].sum(axis=1)
def calc(g,ix):
    n=g["score"].shape[1];s,b,team,rivals,lead=context(n,g)
    i,j,k=ix.T
    st=s[:,ix];bt=b[:,ix];role=g["role"][:,ix]
    same=np.stack([team[:,i,j],team[:,i,k],team[:,j,k]],axis=-1)
    return s,b,team,rivals,lead,st,bt,role,same
def tensor(xs):return np.stack(xs,axis=-1).astype(np.float32)
def prior_features(g,ix):
    s,b,team,rivals,lead,st,bt,role,same=calc(g,ix)
    return [st[:,:,0],st[:,:,1],st[:,:,2],(role==1).sum(2),(role==2).sum(2),(role==0).sum(2),bt.mean(2)]
def higher(g,ix,full=True):
    s,b,team,rivals,lead,st,bt,role,same=calc(g,ix)
    f=prior_features(g,ix)+[same.sum(2),same[:,:,0],same[:,:,1],(st[:,:,0]-st[:,:,1])*same[:,:,0],(bt[:,:,0]+bt[:,:,1])*same[:,:,0]]
    if full:
        # Mayfield-Stouffer-inspired third-order products of competing-neighbour
        # pressures: terms indexed by focal, other j and other k.
        n=s.shape[1];eye=np.eye(n,dtype=bool)[None]
        press=(rivals*lead[:,None,:])*b[:,None,:]
        pairpress=((press.sum(2)**2)-(press**2).sum(2))/2
        support=team*s[:,None,:]
        f += [pairpress[:,ix[:,0]],pairpress[:,ix[:,1]],pairpress[:,ix[:,2]],
              (press.sum(2)*support.sum(2))[:,ix[:,0]],
              (same[:,:,0]&same[:,:,1]).astype(float), (~same).all(2).astype(float),
              st.prod(2),bt.prod(2),same[:,:,0]*st[:,:,2],same[:,:,1]*bt[:,:,1],same[:,:,2]*bt[:,:,0]]
    return tensor(f)
def maxent(g,ix,full=True):
    s,b,team,rivals,lead,st,bt,role,same=calc(g,ix)
    # Binary occupancy y_i, exact constraint sum_i y_i=3.
    # Independent fields h_i and pair couplings J_ij; no third-order terms.
    f=[st.sum(2),bt.sum(2),(role==1).sum(2),(role==2).sum(2),(role==0).sum(2)]
    if full:
        f += [same.sum(2),((st[:,:,0]*st[:,:,1])+(st[:,:,0]*st[:,:,2])+(st[:,:,1]*st[:,:,2])),
              ((bt[:,:,0]*bt[:,:,1])+(bt[:,:,0]*bt[:,:,2])+(bt[:,:,1]*bt[:,:,2])),
              same[:,:,0]*(st[:,:,0]+st[:,:,1])+same[:,:,1]*(st[:,:,0]+st[:,:,2])+same[:,:,2]*(st[:,:,1]+st[:,:,2]),
              ((role[:,:,0]==1)&(role[:,:,1]==1)).astype(float)+((role[:,:,0]==1)&(role[:,:,2]==1))+((role[:,:,1]==1)&(role[:,:,2]==1))]
    return tensor(f)
def clr(x):
    log=np.log(np.maximum(x,1e-8));return log-log.mean(1,keepdims=True)
def compositional(g,ix,full=True):
    n=g["score"].shape[1];s,b,team,rivals,lead=context(n,g)
    # Positive score weights (exp of score / 10); positive B-rate composition
    # with explicit pseudocount. Relative line size and team-strength balances.
    c=clr(np.exp((g["score"]-g["score"].max(1,keepdims=True))/10))
    bc=clr(b+.025);weight=np.exp((g["score"]-g["score"].max(1,keepdims=True))/10)
    # Line-level CLR over unique lines, not repeated rider counts.
    lc=np.zeros_like(c);sc=np.zeros_like(c)
    for a in range(len(c)):
        u,inv=np.unique(g["line"][a],return_inverse=True)
        totals=np.bincount(inv,weights=weight[a]);sizes=np.bincount(inv)
        lc[a]=(np.log(totals)-np.log(totals).mean())[inv]
        sc[a]=(np.log(sizes)-np.log(sizes).mean())[inv]
    f=[c[:,ix[:,j]] for j in range(3)]
    if full:
        f += [bc[:,ix[:,j]] for j in range(3)]+[lc[:,ix[:,j]] for j in range(3)]+[sc[:,ix[:,j]] for j in range(3)]
        f += [(c-lc)[:,ix[:,j]] for j in range(3)]
    return tensor(f)
def fit(data,reg=.015):
    # Exact multinomial normalizer for each choice set; not binary approximation.
    k=data[0][0].shape[-1];size=sum(len(w) for _,_,w in data)
    def objective(w):
        cost=0.;grad=np.zeros(k)
        for x,offset,y in data:
            z=offset+np.einsum("bck,k->bc",x,w,optimize=True)
            p=np.exp(z-logsumexp(z,axis=1,keepdims=True))
            cost+=(logsumexp(z,axis=1)-z[np.arange(len(y)),y]).sum()
            p[np.arange(len(y)),y]-=1
            grad+=np.einsum("bc,bck->k",p,x,optimize=True)
        return cost/size+reg*np.dot(w,w)/2,grad/size+reg*w
    a=minimize(objective,np.zeros(k),jac=True,method="L-BFGS-B",options={"maxiter":80,"ftol":1e-8})
    if not np.isfinite(a.fun):raise RuntimeError("nonfinite fit")
    return a.x,{"success":bool(a.success),"iterations":int(a.nit),"objective":float(a.fun),"coefficients":a.x.tolist()}
def offset(g):return np.log(normp(g["trifecta_price"]))
def softpred(g,x,w,off=True):
    z=np.einsum("bck,k->bc",x,w,optimize=True)
    if off:z+=offset(g)
    return np.exp(z-logsumexp(z,axis=1,keepdims=True))
def loglinear(fn,off=True):
    diag={};fits=[]
    for full in (False,True):
        data=[]
        for n,g in batches([0],cap=16000):
            x=fn(g,comb(n),full);o=offset(g) if off else np.zeros(x.shape[:2]);data.append((x,o,g["trifecta_winner"]))
        w,info=fit(data);diag["full" if full else "ablation"]=info;fits.append(w)
    def predict(n,g):
        return tuple(softpred(g,fn(g,comb(n),full),w,off) for full,w in zip((True,False),fits[::-1]))
    return predict,diag
def hodge():
    # Edge flow is mean observed pairwise finish direction across role/rank types.
    cnt=np.zeros((12,12));flow=np.zeros_like(cnt)
    for n,g in batches([0]):
        t=types(n,g);r=g["finish"]
        for i in range(n):
            for j in range(i+1,n):
                a,b=t[:,i],t[:,j];v=np.sign(r[:,j]-r[:,i])
                np.add.at(cnt,(a,b),1);np.add.at(cnt,(b,a),1)
                np.add.at(flow,(a,b),v);np.add.at(flow,(b,a),-v)
    edges=[(i,j) for i in range(12) for j in range(i+1,12) if cnt[i,j]>=30]
    D=np.zeros((len(edges),12));y=np.array([flow[i,j]/cnt[i,j] for i,j in edges])
    for l,(i,j) in enumerate(edges):D[l,i]=1;D[l,j]=-1
    potential=lstsq(D,y)[0];gradient=D@potential;cycle=y-gradient
    lookup={e:i for i,e in enumerate(edges)}
    tris=[(i,j,k) for i,j,k in itertools.combinations(range(12),3) if all(e in lookup for e in ((i,j),(j,k),(i,k)))]
    T=np.zeros((len(edges),len(tris)))
    for l,(i,j,k) in enumerate(tris):
        T[lookup[i,j],l]=1;T[lookup[j,k],l]=1;T[lookup[i,k],l]=-1
    curl=T@lstsq(T,cycle)[0] if T.shape[1] else np.zeros_like(cycle)
    harmonic=cycle-curl
    mats=[]
    for z in (gradient,curl,harmonic):
        m=np.zeros((12,12))
        for (i,j),v in zip(edges,z):m[i,j]=v;m[j,i]=-v
        mats.append(m)
    def fn(g,ix,full):
        n=g["score"].shape[1];t=types(n,g);selected=t[:,ix];inc=incidence(n,ix);f=[]
        for mat in mats[:3 if full else 1]:
            # Within podium order and podium vs remaining entrants.
            a,b,c=selected.transpose(2,0,1)
            direct=mat[a,b]+mat[a,c]+mat[b,c]
            wins=mat[t[:,:,None],t[:,None,:]].sum(2)
            cross=wins[:,ix].sum(2)
            f.extend([direct,cross])
        return tensor(f)
    pred,diag=loglinear(fn)
    diag.update(edges=len(edges),triangles=len(tris),gradient_energy=float(gradient@gradient),curl_energy=float(curl@curl),harmonic_energy=float(harmonic@harmonic),potential=potential.tolist())
    return pred,diag
def frustration():
    # Signed edge weights fitted from excess covariance of podium inclusion
    # relative to the full market, conditional on role/rank types and same line.
    count=np.zeros((12,12,2));summ=np.zeros_like(count)
    for n,g in batches([0]):
        t=types(n,g);ix=comb(n);inc=incidence(n,ix);p=normp(g["trifecta_price"])
        q=p@inc;actual=(g["finish"]<=3).astype(float)
        for i,j in itertools.combinations(range(n),2):
            a,b=t[:,i],t[:,j];same=(g["line"][:,i]==g["line"][:,j]).astype(int)
            expected=p@(inc[:,i]*inc[:,j]);v=(actual[:,i]-q[:,i])*(actual[:,j]-q[:,j])-(expected-q[:,i]*q[:,j])
            for x,y in ((a,b),(b,a)):
                np.add.at(count,(x,y,same),1);np.add.at(summ,(x,y,same),v)
    W=summ/(count+100);W[count<30]=0
    def fn(g,ix,full):
        n=g["score"].shape[1];t=types(n,g);same=(g["line"][:,:,None]==g["line"][:,None,:]).astype(int)
        a,b=np.triu_indices(n,1);w=W[t[:,a],t[:,b],same[:,a,b]]
        spin=2*incidence(n,ix)-1
        energy=(np.abs(w).sum(1,keepdims=True)-w@(spin[:,a]*spin[:,b]).T)/2
        f=[(g["sr"][:,ix]<=2).sum(2),(g["role"][:,ix]==1).sum(2)]
        if full:
            allspin=2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1
            ground=(np.abs(w).sum(1,keepdims=True)-w@(allspin[:,a]*allspin[:,b]).T).min(1)/2
            f += [energy*20,(energy-ground[:,None])*20,
                  (w@(spin[:,a]*spin[:,b]).T)*20]
        return tensor(f)
    pred,diag=loglinear(fn)
    diag.update(positive_edges=int((W>0).sum()),negative_edges=int((W<0).sum()),weights=W.tolist(),support=count.tolist())
    return pred,diag
# PID source X = ordered score bands, Y = line/role topology. Conditional on
# market odds band Z; target T = ticket hit. I_min specific information.
def pidcodes(n,g,ix):
    r=g["sr"][:,ix];band=np.where(r<=2,0,np.where(r>=n-1,2,1))
    x=band[:,:,0]*9+band[:,:,1]*3+band[:,:,2]
    role=g["role"][:,ix];line=g["line"][:,ix]
    topology=(line[:,:,0]==line[:,:,1]).astype(int)+2*(line[:,:,0]==line[:,:,2])+4*(line[:,:,1]==line[:,:,2])
    y=role[:,:,0]*16+role[:,:,1]*4+role[:,:,2]+64*topology
    z=np.digitize(g["trifecta_price"],[5,10,20,40,80,160,320,640])
    return x,y,z
def pid():
    shape=(9,27,512);size=math.prod(shape);N=np.zeros(size);H=np.zeros(size);E=np.zeros(size)
    for n,g in batches([0]):
        x,y,z=pidcodes(n,g,comb(n));code=np.ravel_multi_index((z,x,y),shape)
        np.add.at(N,code.ravel(),1);np.add.at(H,code[np.arange(len(code)),g["trifecta_winner"]],1)
        np.add.at(E,code.ravel(),normp(g["trifecta_price"]).ravel())
    N,H,E=(a.reshape(shape) for a in (N,H,E))
    def atoms(a):
        # a[x,y,t] counts. Redundancy is sum_t p(t) min_i I(T=t;source_i).
        p=a/a.sum();pt=p.sum((0,1))
        def spec(q):
            px=q.sum(1);pxt=q/np.maximum(pt[None,:],1e-20)
            return (pxt*np.log2(np.maximum(pxt,1e-20)/np.maximum(px[:,None],1e-20))).sum(0)
        sx=spec(p.sum(1));sy=spec(p.sum(0));sj=spec(p.reshape(-1,2))
        ix=pt@sx;iy=pt@sy;j=pt@sj;red=pt@np.minimum(sx,sy)
        return np.array([red,ix-red,iy-red,j-ix-iy+red,j])
    vals=[atoms(np.stack([N[z]-H[z],H[z]],-1)) for z in range(9) if N[z].sum()>0]
    weights=[N[z].sum() for z in range(9) if N[z].sum()>0]
    avg=np.average(vals,axis=0,weights=weights)
    # Shrink actual-vs-market frequency ratios, then isolate the joint correction.
    rx=np.log((H.sum(2)+20)/(E.sum(2)+20))
    ry=np.log((H.sum(1)+20)/(E.sum(1)+20))
    rz=np.log((H.sum((1,2))+20)/(E.sum((1,2))+20))
    rxy=np.log((H+10)/(E+10))
    def fn(g,ix,full):
        x,y,z=pidcodes(g["score"].shape[1],g,ix);a=rx[z,x];b=ry[z,y]
        f=[a,b,rz[z]]
        if full:f.append(rxy[z,x,y]-a-b+rz[z])
        return tensor(f)
    # Estimate PID statistics on early discovery, calibrate tilt on 2024 alone
    # to avoid fitting the calibration to the same events: recompute counts
    # already pooled pre-2025; this is in-sample fit, not independent calibration.
    pred,diag=loglinear(fn)
    diag.update(redundancy_bits=float(avg[0]),unique_X_bits=float(avg[1]),unique_Y_bits=float(avg[2]),synergy_bits=float(avg[3]),joint_information_bits=float(avg[4]),note="I_min plug-in, conditional on price bins; finite-sample bias; tilt learned pre-2025")
    return pred,diag
def cdm():
    # CDM pair utility U_i(S)=u_i+sum_{j in S,i!=j} V_ij.
    # Fit ordered sequential choices; context recomputed when an entrant is removed.
    def arrays(g,full):
        n=g["score"].shape[1];s,b,team,rivals,lead=context(n,g);t=types(n,g)
        own=tensor([s,b,g["role"]==1,g["role"]==2,g["role"]==0])
        if not full:return own,np.zeros((len(s),n,n,0),np.float32)
        V=tensor([team.astype(float),team*s[:,None,:],rivals*b[:,None,:],
                   rivals*lead[:,None,:]*b[:,None,:],(s[:,:,None]-s[:,None,:])*team,
                   b[:,:,None]*b[:,None,:]*rivals,team*(g["role"][:,:,None]==2)*(g["role"][:,None,:]==1)])
        for i in range(n):V[:,i,i]=0
        return own,V
    models=[];diag={}
    for full in (False,True):
        data=[]
        for n,g in batches([0],cap=24000):
            own,V=arrays(g,full);order=comb(n)[g["trifecta_winner"]]
            remaining=np.ones((len(own),n),bool)
            for step in range(3):
                x=np.concatenate([own,np.einsum("bijf,bj->bif",V,remaining,optimize=True)],axis=2)
                o=np.where(remaining,0.,-1e9);y=order[:,step]
                data.append((x,o,y));remaining[np.arange(len(y)),y]=False
        w,info=fit(data);models.append(w);diag["full" if full else "ablation"]=info
    def pred(n,g,full,w):
        ix=comb(n);own,V=arrays(g,full);base=np.einsum("bif,f->bi",own,w[:own.shape[-1]])
        pair=np.einsum("bijf,f->bij",V,w[own.shape[-1]:]) if V.shape[-1] else np.zeros((len(base),n,n))
        allu=base+pair.sum(2);logp=np.zeros((len(base),len(ix)))
        for step in range(3):
            u=np.broadcast_to(allu[:,None,:],(len(base),len(ix),n)).copy()
            for prev in range(step):
                rem=ix[:,prev];u-=pair[:,:,rem].transpose(0,2,1)
            for prev in range(step):u[:,np.arange(len(ix)),ix[:,prev]]=-1e9
            logp+=u[:,np.arange(len(ix)),ix[:,step]]-logsumexp(u,axis=2)
        p=np.exp(logp);return p/p.sum(1,keepdims=True)
    return lambda n,g:(pred(n,g,True,models[1]),pred(n,g,False,models[0])),diag
def icp():
    # Linear invariant-prediction screening: residual distribution invariance
    # across year x class environments. Observational, no causal identification.
    def rf(g):
        n=g["score"].shape[1];s,b,team,rivals,lead=context(n,g)
        return tensor([s,b,team.sum(2)/n,(team*s[:,None,:]).sum(2)/n,
                       (rivals*lead[:,None,:]*b[:,None,:]).sum(2)/n])
    X=[];Y=[];E=[]
    for n,g in batches([0]):
        x=rf(g);X.append(x.reshape(-1,x.shape[-1]));Y.append(((n-g["finish"])/(n-1)).ravel())
        E.append(np.repeat(np.char.add(np.char.add(g["date"].astype(str).astype("U4"),":"),g["cls"].astype(str)),n))
    X,Y,E=np.concatenate(X),np.concatenate(Y),np.concatenate(E)
    env=[np.flatnonzero(E==v) for v in np.unique(E) if (E==v).sum()>=200]
    tests=[];accepted=[]
    for k in range(6):
        for subset in itertools.combinations(range(5),k):
            A=np.column_stack([np.ones(len(X)),X[:,subset]])
            w=lstsq(A,Y)[0];res=Y-A@w
            groups=[res[ii] for ii in env];pmean=float(f_oneway(*groups).pvalue);pvar=float(levene(*groups,center="median").pvalue)
            pv=min(1.,2*min(pmean,pvar));ok=bool(pv>=.05/32)
            tests.append({"subset":list(subset),"p_mean_variance":pv,"accepted":ok})
            if ok:accepted.append(set(subset))
    intersection=sorted(set.intersection(*accepted)) if accepted else []
    # Empty intersection is a null result, not permission to select another set.
    if not intersection:
        return lambda n,g:(normp(g["trifecta_price"]),normp(g["trifecta_price"])),{"tests":tests,"intersection":intersection,"accepted_sets":len(accepted),"environments":len(env),"null":True}
    def fn(g,ix,full):
        x=rf(g);cols=intersection if full else [0]
        return np.concatenate([x[:,ix[:,j]][:,:,cols] for j in range(3)],axis=2)
    pred,diag=loglinear(fn)
    diag.update(tests=tests,intersection=intersection,accepted_sets=len(accepted),environments=len(env))
    return pred,diag
def trio_probs(n,p):
    ix=comb(n);tr=tri(n);lookup={tuple(t):i for i,t in enumerate(tr)}
    m=np.array([lookup[tuple(sorted(t))] for t in ix])
    out=np.zeros((len(p),len(tr)))
    for j in range(len(tr)):out[:,j]=p[:,m==j].sum(1)
    return out
def metrics(rows):
    if not rows:return {"races":0,"tickets":0,"hits":0,"roi":None}
    a=np.asarray([r[1:] for r in rows],float);t,paid,hit=a[:,:3].sum(0)
    return {"races":len(rows),"tickets":int(t),"hits":int(hit),"roi":float(paid/t),"stake_yen":int(t*100),"return_yen":round(paid*100),"profit_yen":round((paid-t)*100),"roi_without_largest":float((paid-a[:,1].max())/t)}
def ci(rows):
    if not rows:return None
    days=C.defaultdict(lambda:np.zeros(2))
    for date,t,paid,hit in rows:days[date]+=np.array([t,paid])
    a=np.array(list(days.values()))
    if len(a)<20:return None
    rng=np.random.default_rng(SEED);z=[]
    for _ in range(2000):
        b=a[rng.integers(0,len(a),len(a))].sum(0);z.append(b[1]/b[0])
    return np.quantile(z,[.025,.975]).tolist()
RULES=[(k,v) for k in (1,2,3,5) for v in (1.0,1.10,1.25,1.50,2.0)]
def evaluate(predict,split,rules):
    results=C.defaultdict(list);diagnostics=C.defaultdict(lambda:np.zeros(4))
    for n,g in batches(split):
        p,abl=predict(n,g)
        if not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-5):raise ValueError("invalid prediction")
        for m,q,b in [("trifecta",p,abl),("trio",trio_probs(n,p),trio_probs(n,abl))]:
            price=g[m+"_price"];actual=g[m+"_winner"];paid=g[m+"_pay"];ref=normp(price);idx=np.arange(len(q))
            diagnostics[m]+=np.array([len(q),-np.log(np.maximum(q[idx,actual],1e-15)).sum(),-np.log(np.maximum(b[idx,actual],1e-15)).sum(),-np.log(ref[idx,actual]).sum()])
            if not rules.get(m):continue
            edge=q*price;order=np.argsort(-edge,axis=1)[:,:max(k for k,v in rules[m])]
            for k,v in rules[m]:
                ii=order[:,:k];ok=np.take_along_axis(edge,ii,1)>=v
                num=ok.sum(1);win=((ii==actual[:,None])&ok).any(1)
                for j in np.flatnonzero(num):
                    results[m,k,v].append((str(g["date"][j]),int(num[j]),float(paid[j]*win[j]),int(win[j])))
    return results,{m:{"races":int(v[0]),"full_logloss":float(v[1]/v[0]),"ablation_logloss":float(v[2]/v[0]),"market_logloss":float(v[3]/v[0])} for m,v in diagnostics.items()}
def lock(v1,v2):
    chosen={};allrules=[]
    for m in ("trio","trifecta"):
        ok=[]
        for k,v in RULES:
            a=metrics(v1[m,k,v]);b=metrics(v2[m,k,v]);pool=metrics(v1[m,k,v]+v2[m,k,v])
            eligible=bool(min(a["races"],b["races"])>=100 and min(a["hits"],b["hits"])>=10 and min(a["roi"],b["roi"])>1 and pool["roi"]>=1.10 and pool["roi_without_largest"]>1)
            row={"market":m,"k":k,"threshold":v,"q1":a,"q2":b,"pooled":pool,"eligible":eligible}
            allrules.append(row)
            if eligible:ok.append(row)
        if ok:chosen[m]=max(ok,key=lambda r:(min(r["q1"]["roi"],r["q2"]["roi"]),r["pooled"]["races"],-r["k"]))
    return chosen,allrules
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--theory",choices=THEORIES,required=True);a=parser.parse_args()
    out=Path("theory-output")/a.theory;out.mkdir(parents=True,exist_ok=True)
    funcs={"higher_order":lambda:loglinear(higher),"hodge":hodge,"max_entropy":lambda:loglinear(maxent,off=False),"frustration":frustration,"pid":pid,"context_choice":cdm,"invariant_causal":icp,"compositional":lambda:loglinear(compositional)}
    pred,diag=funcs[a.theory]()
    (out/"fit.json").write_text(json.dumps(diag,ensure_ascii=False,indent=2))
    print("THEORY_FIT",a.theory,json.dumps(diag,ensure_ascii=False),flush=True)
    rules={m:RULES for m in ("trio","trifecta")}
    v1,d1=evaluate(pred,[1],rules);v2,d2=evaluate(pred,[2],rules)
    selected,allrules=lock(v1,v2)
    (out/"locked.json").write_text(json.dumps(selected,ensure_ascii=False,indent=2))
    print("THEORY_LOCK",a.theory,json.dumps(selected,ensure_ascii=False),flush=True)
    locked={m:[(r["k"],r["threshold"])] for m,r in selected.items()}
    t1,d3=evaluate(pred,[3],locked);t2,d4=evaluate(pred,[4],locked)
    result=[]
    for m,r in selected.items():
        key=(m,r["k"],r["threshold"]);a1=metrics(t1[key]);a2=metrics(t2[key]);rows=t1[key]+t2[key];total=metrics(rows);bounds=ci(rows)
        passed=bool(min(a1["races"],a2["races"])>=100 and min(a1["hits"],a2["hits"])>=10 and min(a1["roi"],a2["roi"])>1 and total["roi"]>=1.15 and total["roi_without_largest"]>1 and bounds and bounds[0]>1)
        result.append({**r,"test_2025_h2":a1,"test_2026_h1":a2,"test":total,"daily_ci95":bounds,"pass":passed})
    report={"theory":a.theory,"fit":diag,"validation_rules":allrules,"locked_count":len(selected),"results":result,"passes":sum(r["pass"] for r in result),"diagnostics":[d1,d2,d3,d4],
       "limitations":["adaptations, not exact reproduction of original-domain experiments","historical final odds only; no verified actionable prices","observational; no causal proof","test dates overlap earlier studies","one common complete trifecta/trio dataset; unavailable classes and markets omitted","provisional thresholds; eight-theory multiplicity; no prospective guarantee"]}
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("THEORY_RESULT",a.theory,json.dumps({k:v for k,v in report.items() if k not in ("fit","validation_rules")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
