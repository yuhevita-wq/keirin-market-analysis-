"""Second independent academic-theory study. All methods are documented adaptations.
Reuse the audited half-year evaluator, no edits to the first experiment or production models.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import itertools,math,json
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp,expit,ndtri,betainc
from scipy.optimize import minimize
from scipy.stats import norm
import market_formulas as mf
import fifteen_theories as core
from fifteen_theories import (race_input,winning_index,attrs,project,lift_book,pl,
    fit_log,log,normp,soft,actual,validate,quasi)
METHODS=("discounted_harville","henery_normal","extended_pl","rank_logit","prelec",
    "longshot_context","elimination_aspects","consideration_sets","beta_calibration",
    "venn_abers","hypergraph","aitchison","mixture_pl","cross_nested_logit","beta_linear_pool")
DIRECT={"prelec","longshot_context","beta_calibration","venn_abers"}
LEARN={"rank_logit","hypergraph","aitchison"}
MIXTURE={"extended_pl","mixture_pl"}
GRID={
 "discounted_harville":tuple(itertools.product((.65,.85,1.,1.15),repeat=2)),
 "henery_normal":((.65,0.),(1.,0.),(1.4,0.),(.65,.35),(1.,.35),(1.4,.35)),
 "prelec":tuple(itertools.product((.65,.85,1.,1.15,1.35),(.8,1.,1.2))),
 "longshot_context":tuple(itertools.product((-.4,0.,.4),(-.4,0.,.4),(-.2,.2))),
 "elimination_aspects":(.25,.5,1.,2.),
 "consideration_sets":((.5,.5),(.5,1.5),(0.,.5),(0.,1.5),(-.5,.5),(-.5,1.5)),
 "cross_nested_logit":(.5,.7,.85,1.),
 "beta_linear_pool":tuple(itertools.product((.7,1.,1.3),repeat=2))}
EPS=1e-12
BINS=180
EDGES=np.linspace(-22.,22.,BINS+1)
CENTERS=(EDGES[:-1]+EDGES[1:])/2
def marginal(c):
    j=c["joint"];ix=c["ix"];n=c["n"]
    return np.stack([np.bincount(ix[:,k],weights=j,minlength=n) for k in range(3)])
def ranklaw(c,weights,order=(0,1,2)):
    """Exact law of top-three assignment in an arbitrary order of rank positions."""
    ix=c["ix"];p=np.ones(len(ix));remaining=np.tile(weights.sum(1),(len(ix),1))
    for k in order:
        w=weights[k,ix[:,k]]
        p*=w/np.maximum(remaining[:,k],EPS)
        remaining-=weights[:,ix[:,k]].T
    return normp(p)
def harville(c,a,b):
    w=np.maximum(marginal(c)[0],EPS)
    return ranklaw(c,np.stack([w,w**a,w**b]))
def henery(c,scale,hetero):
    # Normal random-performance model, with means derived from market win probability.
    # This is an approximate Gaussian ranking law, not the original horse-race estimator.
    w=marginal(c)[0];u,_=attrs(c)
    mu=ndtri(np.clip(w,1e-7,1-1e-7))*scale
    # fixed heteroscedastic family based on race-card win-rate relative to rivals
    sd=np.exp(-hetero*np.clip(u[:,4],-2,2))
    val=mu+sd*quasi(c["n"])
    ix=np.argsort(-val,axis=1)[:,:3];n=c["n"]
    k=c["lookup"][ix[:,0]*n*n+ix[:,1]*n+ix[:,2]]
    return normp(np.bincount(k,minlength=len(c["ix"]))+.03)
def stage_design(c,stage,chosen=()):
    # Exogenous market rank marginals plus stage-specific card interactions.
    u,lid=attrs(c);m=marginal(c)
    x=[u,log(m[stage])[:,None],log(m[0])[:,None]]
    if chosen:
        z=np.array(chosen,int)
        same=(lid[:,None]==lid[z][None,:]).astype(float)
        x.extend([same.mean(1)[:,None],(u[:,0,None]-u[z,0][None,:]).mean(1)[:,None],
          (u[:,1,None]*u[z,1][None,:]).mean(1)[:,None],
          (same*(u[:,10,None]-u[z,10][None,:])).mean(1)[:,None]])
    return np.concatenate(x,1)
def rank_logit(c,coef):
    n=c["n"];ix=c["ix"];vals=np.zeros(len(ix))
    for stage in range(3):
        prefixes=np.unique(ix[:,:stage],axis=0) if stage else np.empty((1,0),int)
        for ch in prefixes:
            mask=np.all(ix[:,:stage]==ch,axis=1)
            x=stage_design(c,stage,tuple(ch))
            logits=x@coef[stage]
            logits[ch]=-np.inf
            vals[mask]+=logits[ix[mask,stage]]-logsumexp(logits)
    return normp(np.exp(vals))
def prelec_book(q,a,b):
    return normp(np.exp(-b*(-log(q))**a))
def context_book(q,a,b,d):
    lp=log(q);k=len(q);r=np.empty(k);r[np.argsort(-q,kind="stable")]=np.linspace(0,1,k)
    # Shape of the full choice set: entropy and rank relative to normalized uniform.
    entropy=-np.sum(q*lp)/math.log(k)
    spread=np.std(lp)
    return soft(lp+a*(lp-lp.mean())*(1-entropy)*3+b*(r-.5)*spread+d*(r-.5)**2*spread)
def aspect_weights(c,strength):
    # Tversky EBA with distinctive binary features and singleton aspects.
    u,lid=attrs(c);w=marginal(c)[0];n=c["n"];full=(1<<n)-1
    groups=[(lid==a) for a in np.unique(lid)]
    groups += [u[:,0]>=np.median(u[:,0]),u[:,1]>=np.median(u[:,1]),u[:,9]>0]
    aspects=defaultdict(float)
    for g in groups:
        mask=sum(1<<i for i in range(n) if g[i])
        if mask and mask!=full:aspects[mask]+=strength/len(groups)
    for i in range(n):aspects[1<<i]+=float(w[i])
    @lru_cache(None)
    def choose(S):
        if S&(S-1)==0:
            out=np.zeros(n);out[S.bit_length()-1]=1.;return out
        out=np.zeros(n);den=0.
        for A,v in aspects.items():
            remain=S&A
            if remain and remain!=S:
                out+=v*choose(remain);den+=v
        return out/den
    return choose(full)
def first_then_harville(c,first):
    w=np.maximum(marginal(c)[0],EPS)
    return ranklaw(c,np.stack([np.maximum(first,EPS),w,w]))
@lru_cache(None)
def subsets(n):
    return (np.arange(1,1<<n)[:,None]&(1<<np.arange(n))[None,:])!=0
def consideration(c,offset,slope):
    # Independent latent attention, condition on nonempty set, Luce choice inside set.
    w=marginal(c)[0];n=c["n"];S=subsets(n)
    rank=np.empty(n);rank[np.argsort(-w,kind="stable")]=np.linspace(1.,-1.,n)
    a=expit(offset+slope*rank);prob=np.exp(S@log(a)+(~S)@log(1-a))
    conditional=(S*w)/np.maximum(S@w,EPS)[:,None]
    return normp(prob@conditional)
def hypergraph_design(c):
    u,lid=attrs(c);n=c["n"];ix=c["ix"]
    edges=[]
    for l in np.unique(lid):edges.append((lid==l).astype(float))
    # Multi-rider hyperedges: style clusters, competing leaders, and all riders.
    edges.extend([(u[:,i]>=np.median(u[:,i])).astype(float) for i in (1,2,3,4)])
    edges.extend([u[:,9],np.ones(n)])
    H=np.stack(edges,1);H=H[:,H.sum(0)>0]
    de=H.sum(0);dv=H.sum(1)
    T=((H/de)@H.T)/dv[:,None]
    a=(T@u)[ix];b=(T@T@u)[ix]
    out=np.concatenate([a.mean(1),a[:,0],b.mean(1),u[ix].mean(1)],1)
    # Three-way relations beyond pairwise averages.
    membership=H[ix]
    common=np.prod(membership,axis=1).sum(1)
    all_line=(lid[ix[:,0]]==lid[ix[:,1]])&(lid[ix[:,1]]==lid[ix[:,2]])
    return np.column_stack([out,common,all_line,u[ix,0].prod(1),u[ix,1].prod(1)])
def aitchison_design(c):
    j=c["joint"];base=log(j);base-=base.mean()
    vectors=[]
    for m in mf.MARKETS:
        if m not in c["p"]:vectors.append(np.zeros(len(j)));continue
        z=log(lift_book(c,m));z-=z.mean()
        vectors.append(np.clip(z-base,-12,12))
    mat=np.stack(vectors,1)
    # Centered log ratio coordinates on one common ordered-outcome simplex.
    return np.column_stack([base,mat,mat.mean(1),mat.std(1),base*mat.mean(1)/5])
def experts(c,name):
    if name=="extended_pl":
        # Partial EPL: permute the assignment order of the three podium positions.
        w=np.maximum(marginal(c)[0],EPS);weights=np.tile(w,(3,1))
        return np.stack([ranklaw(c,weights,order) for order in itertools.permutations(range(3))])
    u,_=attrs(c);w=np.maximum(marginal(c)[0],EPS)
    # Latent competing PL regimes: market, strength, front-running and finishing ability.
    return np.stack([ranklaw(c,np.tile(w,(3,1))),pl(c,u[:,0]),
        pl(c,u[:,0]+.55*u[:,1]+.35*u[:,2]),
        pl(c,u[:,0]+.55*u[:,3]+.35*u[:,5])])
def nested_joint(c,mu):
    # Cross-nested GEV: each rider belongs to a line and a style nest.
    u,lid=attrs(c);n=c["n"];ix=c["ix"];w=np.maximum(marginal(c)[0],EPS)
    lines=np.unique(lid);sty=np.argmax(u[:,[1,2,3]],axis=1)
    H=np.column_stack([(lid==l)*.5 for l in lines]+[(sty==i)*.5 for i in range(3)])
    assert np.allclose(H.sum(1),1)
    A=(H*w[:,None])**(1/mu)
    out=np.zeros(len(ix))
    for stage in range(3):
        prefixes=np.unique(ix[:,:stage],axis=0) if stage else np.empty((1,0),int)
        mask=np.ones((len(prefixes),n),bool)
        if stage:mask[np.arange(len(prefixes))[:,None],prefixes]=False
        S=mask@A
        factor=np.where(S>0,np.maximum(S,EPS)**(mu-1),0.)
        num=(factor@A.T)*mask
        probabilities=num/num.sum(1,keepdims=True)
        for i,ch in enumerate(prefixes):
            keep=np.all(ix[:,:stage]==ch,axis=1)
            out[keep]+=log(probabilities[i,ix[keep,stage]])
    return normp(np.exp(out))
def beta_pool(c,a,b):
    # Beta-transformed linear CDF pool on an explicit common outcome order:
    # ordered podiums ranked by original market probability, not car number.
    # Order dependence is an adaptation, not an assertion about natural outcome order.
    q=normp(np.mean([lift_book(c,m) for m in c["keys"]],axis=0))
    order=np.argsort(-c["joint"],kind="stable")
    cum=np.r_[0.,np.cumsum(q[order])];cum[-1]=1.
    p=np.empty(len(q));p[order]=np.diff(betainc(a,b,np.clip(cum,0,1)))
    return normp(p)
def joint_grid(c,name,param):
    if name=="discounted_harville":return harville(c,*param)
    if name=="henery_normal":return henery(c,*param)
    if name=="elimination_aspects":return first_then_harville(c,aspect_weights(c,param))
    if name=="consideration_sets":return first_then_harville(c,consideration(c,*param))
    if name=="cross_nested_logit":return nested_joint(c,param)
    if name=="beta_linear_pool":return beta_pool(c,*param)
    raise ValueError(name)
def direct_grid(q,name,param):
    if name=="prelec":return prelec_book(q,*param)
    if name=="longshot_context":return context_book(q,*param)
    raise ValueError(name)
def bin_ids(p):
    p=np.clip(p,1e-10,1-1e-10);z=np.log(p)-np.log1p(-p)
    return np.clip(np.searchsorted(EDGES,z,side="right")-1,0,BINS-1)
def pava_at(count,success,index,label):
    # Weighted isotonic regression after adding one hypothetical binary label.
    count=count.copy();success=success.copy();count[index]+=1;success[index]+=label
    blocks=[]
    for i in np.flatnonzero(count):
        blocks.append([int(i),int(i),float(count[i]),float(success[i])])
        while len(blocks)>1 and blocks[-2][3]*blocks[-1][2]>blocks[-1][3]*blocks[-2][2]:
            l,r=blocks[-2:];blocks[-2:]=[[l[0],r[1],l[2]+r[2],l[3]+r[3]]]
    for a,b,w,h in blocks:
        if a<=index<=b:return h/w
    raise ValueError("unassigned Venn bin")
class SecondExperiment:
    def __init__(self,name):
        self.name=name;self.history=None;self.dma=None;self.diag=Counter();self.fit_info={}
        self.groups=defaultdict(list);self.loss=defaultdict(lambda:np.zeros(len(GRID.get(name,()))))
        self.hist=defaultdict(lambda:np.zeros((2,BINS),float));self.win_experts=[]
    def train(self,row):
        c=race_input(row);name=self.name;win=winning_index(row,c);day=row["features"]["race"]["race_date"]
        if name in MIXTURE:
            self.win_experts.append(experts(c,name)[:,win]);return
        if name=="rank_logit":
            for stage in range(3):
                chosen=tuple(int(v)-1 for v in row["labels"]["finish_order"][:stage])
                target=int(row["labels"]["finish_order"][stage])-1
                x=stage_design(c,stage,chosen);base=np.zeros(c["n"]);base[list(chosen)]=-np.inf
                self.groups[stage,day[:7],c["n"]].append((x.astype(np.float32),base.astype(np.float32),target))
            return
        if name in LEARN:
            x=hypergraph_design(c) if name=="hypergraph" else aitchison_design(c)
            self.groups[0,day[:7],c["n"]].append((x.astype(np.float32),log(c["joint"]).astype(np.float32),win));return
        if name in DIRECT:
            for m,q in c["p"].items():
                h,_,mass=actual(row,c,m)
                if name in ("beta_calibration","venn_abers"):
                    idx=bin_ids(q*mass);self.hist[m][0]+=np.bincount(idx,minlength=BINS);self.hist[m][1]+=np.bincount(idx,weights=h,minlength=BINS)
                else:
                    for k,param in enumerate(GRID[name]):
                        p=mf.cap(direct_grid(q,name,param),m)
                        self.loss[m][k]-=np.sum(h*log(p))/mass
            return
        for k,param in enumerate(GRID[name]):self.loss["joint"][k]-=log(joint_grid(c,name,param)[win])
    def fit(self):
        name=self.name
        if name in MIXTURE:
            a=np.maximum(np.stack(self.win_experts),EPS);w=np.ones(a.shape[1])/a.shape[1]
            for i in range(300):
                resp=a*w;new=(resp/resp.sum(1,keepdims=True)).mean(0)
                new=normp(new+1e-5)
                if np.abs(new-w).sum()<1e-8:w=new;break
                w=new
            self.weights=w;self.fit_info={"weights":w.tolist(),"iterations":i+1,"converged":i<299,"training_races":len(a),"objective":float(-np.log(a@w).mean())};return
        if name in LEARN:
            self.coef={};stages={}
            for stage in sorted({k[0] for k in self.groups}):
                group={(mo,n,stage):v for (s,mo,n),v in self.groups.items() if s==stage}
                self.coef[stage],stages[str(stage)]=fit_log(group)
            self.groups.clear()
            self.fit_info={"stages":stages,"converged":all(v["converged"] for v in stages.values())};return
        if name=="beta_calibration":
            self.coef={};fits={}
            p=expit(CENTERS);X=np.column_stack([np.log(p),-np.log1p(-p),np.ones(BINS)])
            prior=np.array([1.,1.,0.])
            for m,(n,h) in self.hist.items():
                def f(b):
                    z=X@b;e=expit(z);d=b-prior
                    return (np.sum(n*np.logaddexp(0,z)-h*z)/n.sum()+.0001*(d@d)/2,
                      X.T@(n*e-h)/n.sum()+.0001*d)
                res=minimize(f,prior,jac=True,bounds=[(0,None),(0,None),(None,None)],method="L-BFGS-B",options={"maxiter":200,"ftol":1e-12})
                self.coef[m]=res.x;fits[m]={"coef":res.x.tolist(),"converged":bool(res.success),"events":int(h.sum()),"choices":int(n.sum())}
            self.fit_info={"by_market":fits,"converged":all(x["converged"] for x in fits.values()),"bins":BINS};return
        if name=="venn_abers":
            self.tables={};fits={}
            for m,(n,h) in self.hist.items():
                lo=np.array([pava_at(n,h,i,0) for i in range(BINS)])
                hi=np.array([pava_at(n,h,i,1) for i in range(BINS)])
                assert np.all(lo<=hi+1e-10)
                self.tables[m]=hi/(1-lo+hi)
                fits[m]={"lower":lo.tolist(),"upper":hi.tolist(),"training_choices":int(n.sum()),"events":int(h.sum())}
            self.fit_info={"by_market":fits,"bins":BINS,"adaptation":"binned binary Venn-Abers; normalized within race"};return
        self.params={k:GRID[name][int(np.argmin(v))] for k,v in self.loss.items()}
        self.fit_info={"selected":self.params,"grid":GRID[name],"training_nll":{k:v.tolist() for k,v in self.loss.items()}}
    def predict(self,c,day):
        name=self.name
        if name in DIRECT:
            out={}
            for m,q in c["p"].items():
                if name=="beta_calibration":
                    mass=3 if m=="wide" else 1;p=np.clip(q*mass,1e-10,1-1e-10);b=self.coef[m]
                    raw=expit(b[0]*np.log(p)-b[1]*np.log1p(-p)+b[2])
                elif name=="venn_abers":raw=self.tables[m][bin_ids(q*(3 if m=="wide" else 1))]
                else:raw=direct_grid(q,name,self.params[m])
                out[m]=mf.cap(raw,m);validate(out[m],m)
            return out
        if name in MIXTURE:j=normp(self.weights@experts(c,name))
        elif name=="rank_logit":j=rank_logit(c,self.coef)
        elif name in LEARN:
            x=hypergraph_design(c) if name=="hypergraph" else aitchison_design(c)
            j=soft(log(c["joint"])+x@self.coef[0])
        else:j=joint_grid(c,name,self.params["joint"])
        assert np.isfinite(j).all() and np.isclose(j.sum(),1,atol=1e-7) and np.all(j>=0)
        return {m:project(c,j,m) for m in c["keys"]}
    def observe(self,row,c):pass
def additional_smoke():
    # Synthetic inputs are used only for unit tests, never in measured results.
    n=7;keys,maps,ix,lookup=core.geo(n)
    rng=np.random.default_rng(33);p={m:normp(rng.uniform(.1,1,len(ks))) for m,ks in keys.items()}
    p["wide"]=mf.cap(p["wide"],"wide")
    es=[dict(car_no=i+1,score=80+i,b_count=i,s_count=i,nige_count=i,makuri_count=i%3,sashi_count=i%2,mark_count=i%2,first_count=i,second_count=2,third_count=3,outside_count=10,win_rate=i*2,top3_rate=30+i,age=25+i,term=100+i,line_id=i//3,line_position=i%3+1,line_size=3) for i in range(n)]
    c=dict(n=n,keys=keys,maps=maps,ix=ix,lookup=lookup,joint=p["3rentan"],p=p,row={"features":{"entries":es}})
    for name in GRID:
        if name in DIRECT:
            for v in GRID[name]:validate(mf.cap(direct_grid(p["wide"],name,v),"wide"),"wide")
        else:
            for v in GRID[name]:
                j=joint_grid(c,name,v);assert np.isfinite(j).all() and np.isclose(j.sum(),1),name
    for name in MIXTURE:
        for j in experts(c,name):assert np.isclose(j.sum(),1)
    for x in (hypergraph_design(c),aitchison_design(c)):assert x.shape[0]==len(ix) and np.isfinite(x).all()
    co={i:np.zeros(stage_design(c,i,tuple(range(i))).shape[1]) for i in range(3)}
    np.testing.assert_allclose(rank_logit(c,co),np.ones(len(ix))/len(ix),atol=1e-10)
    count=np.zeros(BINS);h=count.copy();count[50]=10;h[50]=2;count[100]=10;h[100]=8
    assert pava_at(count,h,75,0)<=pava_at(count,h,75,1)
    print("SECOND_SMOKE_OK",flush=True)
if __name__=="__main__":
    additional_smoke()
    core.METHODS=METHODS;core.Experiment=SecondExperiment
    mf.Z=float(norm.isf(.05/(2*len(METHODS)*7*(len(core.THRESH)-1)*3*2*2)))
    core.main()
