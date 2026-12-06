"""V29: forced two-ticket finals only. Compare relearned probability and
direct monetary return, training on forced races alone versus pooled sparse
races. Preserve all other V20 purchases and exactly two tickets in scope.
Separate zero/one original qualifying ticket. Fixed chronological selection;
historical holdout is reused, not independent. Research only.
"""
import argparse,itertools,json,time
from pathlib import Path
from collections import defaultdict
import importlib.util
import numpy as np
import joblib
import xgboost as xgb

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("v28",ROOT/"finals_v20_rerank_v28/train.py")
v28=importlib.util.module_from_spec(spec);spec.loader.exec_module(v28)
v27=v28.v27
OUT=Path("forced_output")
SEED=2901;COST=.95
DESIGNS=v28.DESIGNS
SCOPES=("forced","pooled")
PRESERVE=("replace_both","retain_qualified")
ROUNDS=(80,240)
V28_SPEC={"kind":"tree","design":"base113","arch":"joint","mode":"fresh",
          "depth":4,"reg":10,"rounds":80,"payout":"0.3",
          "scope":"pooled","score":"consensus","preserve":"replace_both",
          "family":"probability"}
def dump(p,x):v28.dump(p,x)
def forced(r):return r["forced"]>0
def cohort(rows):return [r for r in rows if forced(r)]
def trainrows(rows,scope):
    return cohort(rows) if scope=="forced" else [r for r in rows if r["count"]<=4]
def load():
    fs=v28.load()
    assert [len(cohort(f)) for f in fs]==[22,57,19,55]
    assert [sum(r["count"]<=4 for r in f) for f in fs]==[56,98,71,153]
    for f in fs:
        for r in cohort(f):
            q=np.flatnonzero(r["base"]>COST)
            assert r["count"]==2 and len(q)==2-r["forced"]
            assert r["selected"][q].all()
    return fs
def select(r,s,preserve):
    assert forced(r) and len(s)==len(r["selected"]) and np.isfinite(s).all()
    keep=list(np.flatnonzero(r["base"]>COST)) if preserve=="retain_qualified" else []
    for i in v28.order(s):
        if len(keep)==2:break
        if i not in keep:keep.append(int(i))
    assert len(keep)==2
    return np.array(keep,int)
def policy(rows,scores,preserve):
    assert len(rows)==len(scores)
    return [v28.record(r,select(r,s,preserve)) for r,s in zip(rows,scores,strict=True)]
def unchanged(r):return v28.record(r,np.flatnonzero(r["selected"]))
def merge(rows,changed):
    m={r["rid"]:r for r in changed};assert len(m)==len(changed)
    rr=[m[r["rid"]] if forced(r) else unchanged(r) for r in rows]
    assert len(m)==sum(forced(r) for r in rows)
    assert all(r["count"]==r["old_count"] for r in rr)
    return rr
def audit(rr):
    if not rr:return {"races":0}
    return {"baseline":v27.metrics(rr,True),"learned":v27.metrics(rr),"paired":v28.paired(rr)}
def strata(rr):
    return {str(k):audit([r for r in rr if r["forced"]==k]) for k in (1,2)}
def brief(rr):
    x=v28.paired(rr)
    return {"races":len(rr),"net_delta":x["net_delta"],"without_best_day":x["without_best_day"],
            "ci95":x["ci95"],"recovered_hits":x["recovered_hits"],"lost_hits":x["lost_hits"],
            "changed_races":x["changed_races"],
            "baseline_net":sum(r["old_net"] for r in rr),"new_net":sum(r["net"] for r in rr)}
def score_prob(p,g,r,kind):
    if kind=="probability":return p
    val=p*g
    if kind=="value":return val
    assert kind=="consensus"
    return np.minimum(val,r["d"])
def prob_results(tr,te,kind,design,arch):
    for scope in SCOPES:
        train=trainrows(tr,scope)
        payouts={"frozen":v28.payouts(te,None)}
        for reg in (.3,3.):
            payouts[str(reg)]=v28.payouts(te,v28.payout_fit(train,reg))
        for s in v28.specs(kind,design,arch):
            start=time.monotonic();m=v28.fit_probability(train,s)
            for rounds in ((0,) if kind=="linear" else ROUNDS):
                p=v28.predict_probability(te,s,m,rounds)
                acc=v28.accuracy(te,p)
                for score in ("probability","value","consensus"):
                    for pn,g in payouts.items():
                        if score=="probability" and pn!="frozen":continue
                        scores=[score_prob(a,b,r,score) for a,b,r in zip(p,g,te,strict=True)]
                        for preserve in PRESERVE:
                            config={**s,"family":"probability","scope":scope,"rounds":rounds,
                                    "score":score,"payout":pn,"preserve":preserve}
                            rr=policy(te,scores,preserve)
                            yield config,rr,acc
            print("PROB_FIT",scope,s,{k:v["info"] for k,v in m.items()},
                  "seconds",round(time.monotonic()-start,2),flush=True)

def gross_pack(rows,design,offset,training,cap="raw"):
    X=[];b=[];y=[];w=[];lens=[]
    for r in rows:
        a=v28.candidate_x(r,design);n=len(a);lens.append(n)
        X.append(a)
        if offset=="consensus":z=np.maximum(r["base"],1e-8)
        else:z=np.maximum(r["factor"],1e-8)
        b.append(np.log(z))
        if training:
            z=np.zeros(n);z[r["winner"]]=r["payout"];y.append(z)
            w.append(np.full(n,1/n))
    X=np.concatenate(X);b=np.concatenate(b)
    if not training:return xgb.DMatrix(X,base_margin=b),lens
    y=np.concatenate(y);w=np.concatenate(w);w=w/w.mean()
    if cap=="q99":y=np.minimum(y,np.quantile(y[y>0],.99))
    return xgb.DMatrix(X,label=y,weight=w,base_margin=b),lens
def gross_fit(train,s):
    dm,_=gross_pack(train,s["design"],s["offset"],True,s["cap"])
    m=xgb.train({"objective":"count:poisson","eta":.035,"max_depth":s["depth"],
        "lambda":s["reg"],"min_child_weight":5,"max_bin":64,"nthread":2,
        "seed":SEED,"tree_method":"hist"},dm,num_boost_round=max(ROUNDS))
    return m,{"races":len(train),"candidates":dm.num_row(),"rounds":max(ROUNDS)}
def gross_predict(test,s,m):
    dm,lens=gross_pack(test,s["design"],s["offset"],False)
    p=np.asarray(m.predict(dm,iteration_range=(0,s["rounds"])),float)
    assert np.isfinite(p).all()
    return np.split(p,np.cumsum(lens)[:-1])
def gross_results(tr,te,design):
    for scope,offset,cap,depth,reg in itertools.product(SCOPES,("consensus","factor"),("raw","q99"),(2,4),(10.,40.)):
        train=trainrows(tr,scope)
        s=dict(family="gross",design=design,scope=scope,offset=offset,cap=cap,depth=depth,reg=reg)
        start=time.monotonic();m,info=gross_fit(train,s)
        for rounds in ROUNDS:
            ss={**s,"rounds":rounds}
            scores=gross_predict(te,ss,m)
            for preserve in PRESERVE:
                config={**ss,"preserve":preserve}
                yield config,policy(te,scores,preserve),None
        print("GROSS_FIT",s,info,"seconds",round(time.monotonic()-start,2),flush=True)
def search(family,design,kind,arch):
    fs=load();results={}
    for i in (1,2):
        tr=sum(fs[:i],[]);te=cohort(fs[i])
        assert max(r["date"] for r in tr)<min(r["date"] for r in te)
        it=prob_results(tr,te,kind,design,arch) if family=="probability" else gross_results(tr,te,design)
        for s,rr,acc in it:
            key=json.dumps(s,sort_keys=True)
            entry={"window":i+1,"performance":brief(rr),"strata":{k:v["paired"] if "paired" in v else v for k,v in strata(rr).items()},"accuracy":acc}
            results.setdefault(key,{"spec":s,"windows":[]})["windows"].append(entry)
    assert all(len(r["windows"])==2 for r in results.values())
    dump(OUT/"development.json",list(results.values()))
    print("FORCED_SEARCH_DONE",family,design,kind,arch,len(results),flush=True)

def fit_eval(tr,te,s,save=False):
    train=trainrows(tr,s["scope"])
    if s["family"]=="probability":
        m=v28.fit_probability(train,s)
        ps=v28.predict_probability(te,s,m,s["rounds"])
        pm=None if s["payout"]=="frozen" else v28.payout_fit(train,float(s["payout"]))
        g=v28.payouts(te,pm)
        scores=[score_prob(a,b,r,s["score"]) for a,b,r in zip(ps,g,te,strict=True)]
        info={"probability":{k:v["info"] for k,v in m.items()},"accuracy":v28.accuracy(te,ps)}
        model={"spec":s,"probability":m,"payout":pm}
    else:
        m,info=gross_fit(train,s);scores=gross_predict(te,s,m)
        model={"spec":s,"gross":m}
    rr=policy(te,scores,s["preserve"])
    if save:
        OUT.mkdir(exist_ok=True);joblib.dump(model,OUT/"research_model.joblib",compress=3)
        dump(OUT/"forced_ticket_audit.json",[{**q,
            "original_tickets":[list(r["tickets"][i]) for i in q["old_ids"]],
            "new_tickets":[list(r["tickets"][i]) for i in q["ids"]],
            "winning_ticket":list(r["tickets"][r["winner"]]),
            "new_scores":[float(score[i]) for i in q["ids"]]} for r,q,score in zip(te,rr,scores,strict=True)])
    return rr,info

def simple_controls(te):
    out={}
    for k in ("probability","value","consensus","direct"):
        vals=[r["p"] if k=="probability" else r["factor"] if k=="value" else r["base"] if k=="consensus" else r["d"] for r in te]
        for preserve in PRESERVE:
            rr=policy(te,vals,preserve)
            out[k+":"+preserve]=audit(rr)
    return out

def final():
    paths=list(Path("v29_dev").rglob("development.json"));assert len(paths)==20
    rec=[r for p in paths for r in json.loads(p.read_text())]
    # 8 linear and 8 tree jobs; 4 gross jobs.
    assert len(rec)==8*(6+16)*2*7*2+4*2*2*2*2*2*2*2
    for r in rec:
        w=[x["performance"] for x in r["windows"]]
        r["supported"]=all(x["net_delta"]>0 and x["without_best_day"]>=-1e-7 for x in w)
        r["worst_delta_per_race"]=min(x["net_delta"]/x["races"] for x in w)
        r["total_delta"]=sum(x["net_delta"] for x in w)
    good=[r for r in rec if r["supported"]]
    best=max(good or rec,key=lambda r:(r["worst_delta_per_race"],r["total_delta"],json.dumps(r["spec"],sort_keys=True)))
    # Record strata and family/scope support before evaluating July-October.
    by={}
    for f,scope in itertools.product(("probability","gross"),SCOPES):
        a=[r for r in rec if r["spec"]["family"]==f and r["spec"]["scope"]==scope]
        by[f+":"+scope]={"total":len(a),"supported":sum(r["supported"] for r in a)}
    frozen={"total":len(rec),"supported":len(good),"chosen":best,"by_family_scope":by,"diagnostic_only":not bool(good)}
    dump(OUT/"frozen.json",frozen);dump(OUT/"all_development.json",rec)
    print("FROZEN_FORCED",json.dumps(frozen),flush=True)
    fs=load();tr=sum(fs[:3],[]);te=cohort(fs[3])
    base=[unchanged(r) for r in te]
    assert len(tr)==450 and len(cohort(tr))==98 and len(te)==55
    assert v27.metrics(base)["tickets"]==110 and v27.metrics(base)["hits"]==3
    rr,info=fit_eval(tr,te,best["spec"],True)
    allrr=merge(fs[3],rr);ab=v27.metrics(allrr,True)
    assert ab["tickets"]==2085 and ab["hits"]==40 and np.isclose(ab["net"],171615.)
    v28rr,v28info=fit_eval(tr,te,V28_SPEC)
    result={"frozen":frozen,"fit":info,"forced":audit(rr),"strata":strata(rr),
            "all":audit(allrr),"v28_forced_comparator":audit(v28rr),
            "v28_all_comparator":audit(merge(fs[3],v28rr)),
            "simple_controls_diagnostic":simple_controls(te),
            "historical_holdout_reused":True,"production_changed":False,
            "limits":["55 forced historical evaluation races; only 98 earlier forced races.",
                      "Exactly two tickets retained; all other races unchanged.",
                      "Protecting one originally qualified ticket is a research alternative, not an imposed production rule.",
                      "Conditional payout and gross regression use historical payouts, not live odds.",
                      "No fresh data or independent validation; selection uses earlier windows only."]}
    dump(OUT/"summary.json",result)
    print("FORCED_RESULT",json.dumps(result),flush=True)

def selftest():
    r={"rid":"s","date":"2026-01-01","group":"test","count":2,"forced":1,
        "base":np.array([1.2,.6,.5,.4]),"selected":np.array([True,True,False,False]),
        "winner":2,"payout":6.}
    score=np.array([.1,.2,1.1,1.0])
    assert select(r,score,"replace_both").tolist()==[2,3]
    assert select(r,score,"retain_qualified").tolist()==[0,2]
    rr=policy([r],[score],"retain_qualified")
    assert rr[0]["delta"]==600 and rr[0]["count"]==2
    assert merge([r],rr)==rr
    v28.selftest()
    print("FORCED_SELFTEST_PASSED",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--family",choices=("probability","gross"))
    p.add_argument("--kind",choices=("linear","tree"));p.add_argument("--arch",choices=v28.ARCHS)
    p.add_argument("--design",choices=DESIGNS);p.add_argument("--final",action="store_true")
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.self_test:selftest()
    elif a.final:final()
    else:search(a.family,a.design,a.kind,a.arch)
