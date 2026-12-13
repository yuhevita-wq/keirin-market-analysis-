"""Chimera v1. Canonical odds v2 only. No result inputs."""
import itertools
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
CROSS=np.array([0.22946723562497853,-0.14196688042417313,-0.014309133594663721,0.04054278593653617,-0.002029120264796352,0.04199860539825681,0.11299930461611041,0.1010840024648459,0.0008855010818926285,-0.048876512571530965,0.01537213399843423,0.035466916699299904,-0.004722671516112013,0.02868548966837497,0.028436299360352267,0.0051192124027692335,-0.09712722697577045,-0.032073552138273294,-0.05356882656720336,-0.0004281764602924016,0.005118474123328608,0.0016506802729182356,0.004795398845193637,0.10714050863850526,-0.017139837460812206,0.06933499394945354,0.1356366814464828,-0.032049904054564406,-0.03999422907867945,0.058730201355275256,-0.000498393876842266,0.34016179684261716,-0.05895116122951044,0,0.2100853798628196,0.6914200907093057,0.0499290581446528,0.05034364662103903],np.float32)
DRO=np.array([0.29636593015225005,-0.28450399744800786,0.22385508389292655,-0.07009766254691857,-0.056875112136140014,0.05400587178698625,0.038749577936677396,0.02004873680170374,-0.1876640155677766,-0.06168903589000178,-0.09654667267597726,0.008090911944089814,-0.010021245288330316,-0.01822510249778741,-0.026650440583164757,0.11388685435658588,0.03672726448884513,0.03698525172108042,0.11192973674048377,-0.14168664393696584,-0.07937883544485343,0.12248889632795394,0.02205205437878052],np.float32)
MARKETS=("2shatan","2shafuku","wide","3renpuku","3rentan","2wakutan","2wakufuku")
EPS=1e-12
def frame(c):return c if c<=3 else (c-4)//2+4
@lru_cache(None)
def geometry(n):
    cars=tuple(range(1,n+1))
    keys={"3rentan":tuple(itertools.permutations(cars,3)),"3renpuku":tuple(itertools.combinations(cars,3)),
          "2shatan":tuple(itertools.permutations(cars,2)),"2shafuku":tuple(itertools.combinations(cars,2)),
          "wide":tuple(itertools.combinations(cars,2))}
    if n==9:
        keys["2wakutan"]=tuple((a,b) for a in range(1,7) for b in range(1,7) if a!=b or a>=4)
        keys["2wakufuku"]=tuple((a,b) for a in range(1,7) for b in range(a,7) if a!=b or a>=4)
    idx={m:{k:i for i,k in enumerate(ks)} for m,ks in keys.items()}
    maps=defaultdict(list)
    for a,b,c in keys["3rentan"]:
        pair=(a,b);trip=tuple(sorted((a,b,c)))
        vals={"3rentan":[(a,b,c)],"3renpuku":[trip],"2shatan":[pair],"2shafuku":[tuple(sorted(pair))],
              "wide":list(itertools.combinations(trip,2))}
        if n==9:
            fs=(frame(a),frame(b));vals.update({"2wakutan":[fs],"2wakufuku":[tuple(sorted(fs))]})
        for m,v in vals.items():maps[m].append([idx[m][x] for x in v])
    return keys,{m:np.asarray(v,dtype=np.int64) for m,v in maps.items()}
def normalize(a):
    a=np.maximum(a,EPS)
    return a/a.sum(axis=-1,keepdims=True)
def cap(a,m):
    # Distribution of a random winning ticket: wide has 3 winners, so <=1/3.
    p=normalize(a)
    if m!="wide":return p
    lim=1/3
    for _ in range(p.shape[-1]):
        fixed=p>=lim
        if not np.any(p>lim+1e-10):break
        free=np.where(fixed,0,p)
        left=np.maximum(0,1-fixed.sum(axis=-1,keepdims=True)*lim)
        p=np.where(fixed,lim,free*left/np.maximum(free.sum(axis=-1,keepdims=True),EPS))
    if np.any(p>lim+1e-6) or not np.allclose(p.sum(-1),1,atol=1e-6):raise ValueError("wide marginal constraint")
    return p
def project(joint,m,keys,maps):
    v=maps[m];k=v.shape[1]
    return np.bincount(v.ravel(),weights=np.repeat(joint/k,k),minlength=len(keys[m]))
def base_probs(row,keys):
    books=row["final_odds"]
    if set(books)!=set(keys):raise ValueError("market mismatch")
    probs={};odds={}
    for m,ks in keys.items():
        names=["-".join(map(str,k)) for k in ks]
        if set(names)!=set(books[m]):raise ValueError("combination mismatch")
        o=np.asarray([books[m][k] for k in names],float)
        if o.shape!=(len(ks),2) or not np.isfinite(o).all() or np.any(o[:,0]<1) or np.any(o[:,1]<o[:,0]):raise ValueError("invalid odds")
        odds[m]=o
        probs[m]=cap(1/np.sqrt(o[:,0]*o[:,1]),m)
    return probs,odds
def cross_features(p,target,keys,maps):
    # For each alternate market, map its book to a common ordered-podium law.
    # Start with trifecta. Reweight by market/projected ratio; wide is overlapping,
    # so geometric mean over the three pair ratios (an approximation, not IPF).
    joint=p["3rentan"];cross=[];available=[]
    for m in MARKETS:
        if m==target or m not in p:
            cross.append(np.zeros(len(p[target])));available.append(0);continue
        if m=="3rentan":adjusted=joint
        else:
            implied=project(joint,m,keys,maps)
            logratio=np.log(np.maximum(p[m],EPS)/np.maximum(implied,EPS))
            adjusted=normalize(joint*np.exp(np.clip(logratio[maps[m]].mean(1),-10,10)))
        q=cap(project(adjusted,target,keys,maps),target)
        cross.append(np.clip(np.log(np.maximum(q,EPS)/np.maximum(p[target],EPS)),-6,6))
        available.append(1)
    return np.stack(cross,axis=1),np.array(available)
def z(v):
    v=np.asarray(v,float);return np.clip((v-v.mean())/max(v.std(),1e-6),-4,4)
def structural(row,ix,ordered):
    es=row["features"]["entries"];n=len(es)
    # Existing card columns only; no finish, payout, or post-race information.
    if [e["car_no"] for e in es]!=list(range(1,n+1)):raise ValueError("entrant order")
    def f(k):return np.asarray([float(e[k]) for e in es])
    total=np.maximum(f("first_count")+f("second_count")+f("third_count")+f("outside_count"),1)
    score=z(f("score"));b=z(f("b_count")/total);s=z(f("s_count")/total)
    speed=z((f("nige_count")+f("makuri_count"))/total);chase=z((f("sashi_count")+f("mark_count"))/total)
    win=z(f("win_rate"));top=z(f("top3_rate"));age=z(f("age"));term=z(f("term"));gear=z(f("gear"))
    lid=f("line_id");pos=f("line_position");sz=f("line_size")
    leaders=pos==1;line_strength=np.asarray([score[lid==v].mean() for v in lid])
    leader_pressure=np.asarray([np.max(b[(lid!=v)&leaders],initial=-4) for v in lid])
    conflict=np.maximum(0,np.minimum(b,leader_pressure))*leaders
    take=lambda v:v[ix]
    first=lambda v:take(v)[:,0] if ordered else take(v).max(1)
    pair=list(itertools.combinations(range(ix.shape[1]),2))
    same=np.mean([lid[ix[:,a]]==lid[ix[:,c]] for a,c in pair],axis=0)
    comp=np.mean([np.abs(b[ix[:,a]]-b[ix[:,c]]) for a,c in pair],axis=0)
    features=[take(score).mean(1),first(score),take(score).min(1),take(b).mean(1),first(b),take(s).mean(1),
              take(speed).mean(1),take(chase).mean(1),take(win).mean(1),take(top).mean(1),
              take(age).mean(1),take(term).mean(1),take(gear).mean(1),take(leaders).mean(1),
              first(leaders.astype(float)),take(pos).mean(1)/3,take(sz).mean(1)/3,
              take(line_strength).mean(1),take(conflict).mean(1),same,comp]
    return np.stack(features,axis=1)

def softmax(v):
    v=v-v.max(1,keepdims=True);v=np.exp(v);return v/v.sum(1,keepdims=True)
def get_x(g,d):return g["x"][...,:d]

def features_only(row,target):
    es=row["features"]["entries"];n=len(es);keys,maps=geometry(n)
    if target not in keys:return None
    p,odds=base_probs(row,keys);q=p[target];o=odds[target]
    if target.startswith("2waku"):
        # Frame features are averages over eligible ordered/unordered car pairs,
        # not a fictional single rider assigned to a frame.
        carmarket="2shatan" if target=="2wakutan" else "2shafuku"
        ck=keys[carmarket]
        x0=structural(row,np.asarray(ck)-1,carmarket=="2shatan")
        group={k:i for i,k in enumerate(keys[target])}
        i=np.array([group[(frame(a),frame(b)) if target=="2wakutan" else tuple(sorted((frame(a),frame(b))) )] for a,b in ck])
        denom=np.bincount(i,minlength=len(q))
        x=np.stack([np.bincount(i,weights=x0[:,j],minlength=len(q))/denom for j in range(x0.shape[1])],1)
    else:
        x=structural(row,np.asarray(keys[target])-1,target in ("2shatan","3rentan"))
    meta=row["features"]["race"];rt=meta["race_type"];g=meta["meeting_grade"]
    logq=np.clip(np.log(q*len(q))/3,-5,5)
    a3=float("チャレンジ" in rt);sc=float(all(str(e["class"]).startswith("S") for e in es))
    # Context-specific favorite/longshot effects; race-constant terms alone cancel.
    context=np.stack([logq,logq**2/3,logq*a3,logq*sc,logq*(n-7)/2,logq*float(g.startswith("G")),
                      logq*float("決勝" in rt),logq*float("予選" in rt),logq*x[:,19],x[:,0]*x[:,19]],1)
    cross,avail=cross_features(p,target,keys,maps)
    full=np.concatenate([context,x,cross],1).astype(np.float32)
    return dict(q=q.astype(np.float32)[None,:],lo=o[:,0].astype(np.float32)[None,:],hi=o[:,1].astype(np.float32)[None,:],x=full[None,:,:],avail=avail.astype(np.float32)[None,:])


def shin_book(o,diag):
    # Identical arithmetic to fifteen_theories.py (raw Shin).
    r=1/np.sqrt(o[:,0]*o[:,1]);B=r.sum();a=r*r/B
    def normp(x):
        x=np.maximum(x,1e-12)
        return x/x.sum(axis=-1,keepdims=True)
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

def predict(row):
    if set(row)!={'race_id','features','final_odds','price_phase'} or row['price_phase'] not in ('preclose','final'):raise ValueError('input')
    n=len(row['features']['entries'])
    if not 5<=n<=9:raise ValueError('size')
    keys,maps=geometry(n)
    p,o=base_probs(row,keys)
    g=features_only(row,'wide')
    cross=cap(softmax(np.log(np.maximum(g['q'],EPS))+np.einsum('bkd,d->bk',g['x'],CROSS,optimize=True)),'wide')[0]*3
    shin=cap(project(shin_book(o['3rentan'],Counter()),'wide',keys,maps),'wide')*3
    q=p['3rentan']
    lp=np.log(np.maximum(q*len(q),EPS))/3
    design=np.column_stack([lp,lp**2/3,structural(row,np.array(keys['3rentan'])-1,True)])
    z0=np.log(np.maximum(q,EPS))+design@DRO
    joint=np.exp(z0-np.logaddexp.reduce(z0))
    out={}
    for market,cut in [('wide',1.),('3rentan',1.),('2shafuku',1.1),('2wakutan',1.05)]:
        if market not in keys:continue
        probs=[cross,shin] if market=='wide' else [cap(project(joint,market,keys,maps),market)]
        if any(not np.all(np.isfinite(a)) or not np.isclose(a.sum(),3 if market=='wide' else 1) for a in probs):raise ValueError('probability')
        lo=o[market][:,0]
        mask=(cross*g['lo'][0]>=1)&(shin*lo>=1) if market=='wide' else probs[0]*lo>=cut
        out[market]=[dict(key='-'.join(map(str,keys[market][i])),odds=o[market][i].tolist(),prob=[float(a[i]) for a in probs]) for i in np.where(mask)[0]]
    return out
