"""Phase 11: probabilistic pooling, not single-race payout supervision.
Historical research only. Freeze phase 7 portfolios and original gate.
Train a race-normalized correction using every possible trifecta outcome.
Pick regularization by forward log loss, not profit. Evaluate a predeclared
probability-based filter and month-deletion sensitivity; never tune on 2026.
"""
from parimutuel import load,join,fit,examples,train_gate,scored,predict
from ticket_allocation import EXPECTED,KEY,CUTOFF
from allocation_roi import risk
from race_gate import flat
from scipy.optimize import minimize
from collections import defaultdict
from pathlib import Path
import json, numpy as np
OUT=Path("capital-probability-pooling-results")
COST=400
REGS=(0.01,0.1,1.0)
def prepare(rows,models):
    out=[]
    for day,dt,rid,cx,fs in rows:
        f=fs[0];keys,price,q,y,hit,O,A=f
        p=predict(f,"3連単","combined",models)
        pm=predict(f,"3連単","market",models)
        ix=np.argsort(-(p*price),kind="stable")[:4]
        lp=np.log(np.maximum(p,1e-30))
        lq=np.log(np.maximum(q,1e-30))
        d=np.clip(lp-lq,-6,6);d2=np.clip(lp-np.log(np.maximum(pm,1e-30)),-6,6)
        sel=np.zeros(len(p));sel[ix]=1
        rank=np.zeros(len(p));rank[ix]=np.arange(4,0,-1)/4
        # Shared coefficients across all outcomes. Use relative market shape,
        # original structural signal, and field-context interactions.
        z=np.column_stack([np.log(price)/5,d,d2,d*d/4,d2*d2/4,O[:,2],sel,rank,A[:,54:57],
                          A[:,0]/9,A[:,18]/9,A[:,36]/9,A[:,13]/4,A[:,31]/4,A[:,49]/4])
        ctx=np.r_[cx[:4]/np.array([9,5,5,5]),cx[-4:]/15,
                  q.max(),-np.sum(q*lq)/6]
        core=np.column_stack([d,d2,sel,np.log(price)/5])
        X=np.column_stack([z,(core[:,:,None]*ctx[None,None,:]).reshape(len(p),-1)])
        # Race-constant columns are unidentifiable; center within race.
        X=(X-X.mean(axis=0)).astype(np.float32)
        out.append(dict(day=day,time=dt,rid=rid,keys=tuple(keys[i] for i in ix),
            ix=ix,price=price[ix],pay=int(y[ix].sum()),hit=hit,lp=lp,X=X,
            original=float(np.mean(p[ix]*price[ix]))))
    return sorted(out,key=lambda r:(r["day"],r["time"],r["rid"]))
def batches(rs):
    groups=defaultdict(list)
    for r in rs:groups[len(r["lp"])].append(r)
    out=[]
    for g in groups.values():
        for start in range(0,len(g),128):
            a=g[start:start+128]
            out.append((np.stack([r["X"] for r in a]),np.stack([r["lp"] for r in a]),
                        np.array([r["hit"] for r in a])))
    return out
def probabilities(s):
    s=s-s.max(axis=-1,keepdims=True);e=np.exp(s);return e/e.sum(axis=-1,keepdims=True)
def learn(rs,reg):
    b=batches(rs);n=len(rs);dim=b[0][0].shape[-1]
    def obj(w):
        val=0.;grad=np.zeros(dim)
        for X,lp,y in b:
            p=probabilities(lp+X@w);i=np.arange(len(y))
            val-=np.log(np.maximum(p[i,y],1e-30)).sum()
            grad+=np.einsum("nt,ntd->d",p,X)-X[i,y].sum(axis=0)
        return float(val/n+reg*(w@w)),grad/n+2*reg*w
    opt=minimize(obj,np.zeros(dim),jac=True,method="L-BFGS-B",options={"maxiter":100,"ftol":1e-9})
    if not np.isfinite(opt.fun):raise RuntimeError("nonfinite probability fit")
    print("POOL_FIT",n,reg,bool(opt.success),float(opt.fun),flush=True)
    return opt.x
def evaluate_prob(rs,w):
    losses=[];br=[];edge=[];hits=[];pred=[]
    for r in rs:
        p=probabilities(r["lp"]+r["X"]@w)
        losses.append(-np.log(max(p[r["hit"]],1e-30)))
        ix=r["ix"];ph=float(p[ix].sum());h=int(r["hit"] in ix)
        hits.append(h);pred.append(ph);br.append((ph-h)**2)
        edge.append(float(np.mean(p[ix]*r["price"])))
    return dict(logloss=float(np.mean(losses)),portfolio_brier=float(np.mean(br)),
        predicted_hit_rate=float(np.mean(pred)),actual_hit_rate=float(np.mean(hits)),
        mean_expected_roi=float(np.mean(edge))),np.array(edge)
def report(rs,mask):
    a=[r for r,b in zip(rs,mask) if b]
    if not a:return dict(races=0,stake=0,payout=0,net=0,roi=None,max_drawdown_yen=0,max_cumulative_deficit_yen=0)
    led=[(0.,r["day"],r["time"],r["rid"],"3連単",4,r["pay"],"free",r["keys"]) for r in a]
    f=flat(led);f["net"]=f["payout"]-f["stake"]
    f.update(risk(a,COST,np.array([r["pay"] for r in a],dtype=np.int64)))
    f["fraction"]=len(a)/len(rs)
    return f
def main():
    OUT.mkdir(exist_ok=True);raw,ca,cov=load();rows,audit=join(raw);del raw
    a=[r for r in rows if r[0]<"2025-07-01"]
    g=[r for r in rows if "2025-07-01"<=r[0]<"2025-10-01"]
    v=[r for r in rows if "2025-10-01"<=r[0]<"2026-01-01"]
    t=[r for r in rows if "2026-01-01"<=r[0]<"2026-07-01"]
    models=fit(a)
    eg,_,_=examples(g,models,"pool_original_gate");gates=train_gate(eg);del eg
    ev,_,_=examples(v,models,"pool_validation");et,_,_=examples(t,models,"pool_test")
    vg=scored(ev,gates)[KEY];tg=scored(et,gates)[KEY];del ev,et
    vm=flat([r for r in vg if r[0]>=CUTOFF]);tm=flat([r for r in tg if r[0]>=CUTOFF])
    replay=(vm["races"],vm["stake"],vm["payout"],tm["races"],tm["stake"],tm["payout"])
    print("POOL_REPLAY",replay,flush=True)
    if replay!=EXPECTED:raise RuntimeError("phase 7 reproduction mismatch")
    gr=prepare(g,models);vr=prepare(v,models);tr=prepare(t,models)
    del rows,a,g,v,t
    def check(rs,sc):
        by={r[3]:r for r in sc}
        for r in rs:
            x=by[r["rid"]]
            if r["keys"]!=x[8] or r["pay"]!=x[6]:raise RuntimeError("portfolio changed")
        return np.array([by[r["rid"]][0]>=CUTOFF for r in rs])
    vb=check(vr,vg);tb=check(tr,tg)
    # July-August fit, September forward selection. Zero correction is
    # a candidate. Use proper categorical scoring only, never payout amounts.
    early=[r for r in gr if r["day"]<"2025-09-01"]
    late=[r for r in gr if r["day"]>="2025-09-01"]
    zero=np.zeros(gr[0]["X"].shape[-1])
    trials={"original":evaluate_prob(late,zero)[0]}
    for reg in REGS:
        w=learn(early,reg);trials[str(reg)]=evaluate_prob(late,w)[0]
    best=min(trials,key=lambda k:trials[k]["logloss"])
    print("POOL_CALIBRATION_SELECTION",json.dumps({"chosen":best,"september":trials},ensure_ascii=False),flush=True)
    weights=zero if best=="original" else learn(gr,float(best))
    # Leave one chronological month out, fitted on the remaining two.
    # Not a confidence interval: only a sensitivity diagnostic.
    sensitivity=[]
    for m in ("2025-07","2025-08","2025-09"):
        rr=[r for r in gr if not r["day"].startswith(m)]
        sensitivity.append(zero if best=="original" else learn(rr,float(best)))
    del gr,early,late
    def analysis(rs,base,label):
        original,old=evaluate_prob(rs,zero);new,edge=evaluate_prob(rs,weights)
        s=np.stack([evaluate_prob(rs,w)[1] for w in sensitivity])
        low=np.minimum(edge,s.min(axis=0))
        print("POOL_PROB",label,json.dumps({"original":original,"corrected":new},ensure_ascii=False),flush=True)
        # Thresholds fixed in advance; no realized payout-based threshold search.
        masks={"phase7":base,
               "pooled_break_even":base&(edge>=1.),
               "primary_stable_break_even":base&(low>=1.),
               "stable_margin_5pct_diagnostic":base&(low>=1.05),
               "stable_margin_10pct_diagnostic":base&(low>=1.10)}
        result={k:report(rs,mask) for k,mask in masks.items()}
        for k,x in result.items():print("POOL_RESULT",label,k,json.dumps(x,ensure_ascii=False),flush=True)
        return dict(probability={"original":original,"corrected":new},policies=result)
    val=analysis(vr,vb,"2025_Q4");test=analysis(tr,tb,"2026_H1")
    payload=dict(status="COMPLETE",research_only=True,real_wagers=False,capital_target=None,
        replay_exact=True,reg_selection=trials,chosen_regularization=best,validation=val,test=test,
        limitations=["observed finish is one draw per race, no true per-race probabilities",
            "phase7 original gate still payout-trained, new correction only uses outcome likelihood",
            "fixed tickets and original gate; no production changes",
            "month deletion sensitivity is not a confidence interval",
            "2026 H1 reused, final quotes not verified pre-close",
            "expected return threshold does not guarantee positive realized profit",
            "5% and 10% thresholds diagnostic and predeclared, no retrospective winner selection"])
    (OUT/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
if __name__=="__main__":main()
