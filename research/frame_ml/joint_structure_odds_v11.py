"""V11: jointly model structural evidence and market odds.
Ablation: identical temporal folds, market-only, market+own, market+raw structure.
Audit actual probability and return versus break-even, not just prediction ranking.
2025 H1 development only; no changes to deployed systems or live bets.
"""
import json,os,sys
from pathlib import Path
import numpy as np
import market_first_v7 as v7
import final_study_v5 as v5
import train_odds_v4 as v4
import train_v1 as v1
OUT=Path("research/frame_ml/output_v11_joint")
OUT.mkdir(parents=True,exist_ok=True)
def save(r):
    (OUT/"summary.json").write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
def structural(rs,car,books,k,m,o):
    # 72 candidate pairs, observed pre-race line/role/ability features.
    # basic_line schema: 14 context, two 26-element rider blocks, 19 differences, same-line.
    f=np.stack([r["f"]["basic_line"][0] for r in rs])
    assert f.shape[1:]==(72,86),f.shape
    a,b=f[:,:,14:40],f[:,:,40:66]
    same=f[:,:,-1]
    pa,pb=a[:,:,17],b[:,:,17]
    assert np.isin(same,[0,1]).all() and np.isin(pa,[1,2,3,4,5,6,7,8,9]).all()
    # Structural events have meanings independent of odds; the conditional
    # market model learns how these interact with the market price.
    event=np.stack([same,same*(pa==1)*(pb==2),same*(pa==2)*(pb==1),
      (1-same)*(pa==1)*(pb==1),(1-same)*(pa==1)*(pb>=2),
      (1-same)*(pa>=2)*(pb==1),(pa>=3)|(pb>=3),
      (a[:,:,3]-b[:,:,3])/10,(a[:,:,5]-b[:,:,5])/10,
      (a[:,:,3]+b[:,:,3])/200,(a[:,:,5]+b[:,:,5])/20,
      (a[:,:,18]+b[:,:,18])/6],2).astype(float)
    assert np.isfinite(event).all()
    idx=v1.O_IDX if k==1 else v1.U_IDX[v1.O_IDX]
    n=m.shape[1]
    q=v7.norm(1/np.array([books[r["rid"]]["2shatan"] for r in rs]))
    features=[]
    for w in (car,q):
        den=v1.agg(w,idx,n)
        for j in range(event.shape[2]):
            z=v1.agg(w*event[:,:,j],idx,n)/den
            features.append(z)
    z=np.stack(features,2)
    # Interactions with market price and strength of independent evidence.
    p=v1.agg(car,idx,n)
    return np.concatenate([z,z[:,:,:7]*v7.log(o)[:,:,None],
       z[:,:,:7]*v7.log(p/m)[:,:,None],z[:,:,:7]-z[:,:,12:19]],2)
def audit(p,m,o,y,days,mask):
    p,m,o,y,days=p[mask],m[mask],o[mask],y[mask],days[mask]
    hit=np.arange(p.shape[1])[None,:]==y[:,None]
    ev=p*o;res=[]
    for lo,hi in [(0,.8),(.8,.9),(.9,1),(1,1.1),(1.1,1.25),(1.25,1.5),(1.5,np.inf)]:
        z=(ev>=lo)&(ev<hi)
        if not z.any():continue
        count=int(z.sum())
        # Each historical candidate counted once. Cluster uncertainty by day.
        d=np.unique(days);n=np.array([z[days==a].sum() for a in d])
        ret=np.array([(z[days==a]*hit[days==a]*o[days==a]).sum() for a in d])
        rng=np.random.default_rng(42);i=rng.integers(0,len(d),size=(2000,len(d)))
        denom=n[i].sum(1);valid=denom>0
        draws=100*ret[i].sum(1)[valid]/denom[valid]
        res.append({"ev_band":[lo,None if not np.isfinite(hi) else hi],
           "candidates":count,"hits":int(hit[z].sum()),
           "expected_hits_model":float(p[z].sum()),"expected_hits_market":float(m[z].sum()),
           "break_even_expected_hits":float((1/o[z]).sum()),
           "predicted_return_pct":100*float(ev[z].mean()),
           "actual_return_pct":100*float((hit[z]*o[z]).mean()),
           "day_cluster_roi95":[float(x) for x in np.quantile(draws,[.025,.975])] if len(draws) else None})
    return res
def run():
    assert os.environ.get("KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM")
    rows=[r for r in v1.records() if r["day"]<"2025-07-01"]
    raw,cov=v4.archive_join([r for r in rows if r["day"]>="2023-01-01"])
    fixed={"chosen_using_2023":{k:{"transform":"transpose" if k in ("2wakutan","2shatan") else "identity"} for k in v4.MARKETS}}
    books=v5.corrected(raw,fixed);del raw
    out={"status":"RUNNING","coverage":cov,"markets":{},"protocol":{
      "learn":"2023 chronological OOF base; market model fitted on 2023",
      "compare":"2024; select architecture by logloss only",
      "development_audit":"2025 H1 after refit 2023-24",
      "odds":"market input AND 1/odds break-even; no duplicate deduction",
      "structural_features":"line relations, first/second role, ability and internal frame composition",
      "no_legacy_skip":True,"no_ticket_selection":True,"final_odds_only":True,
      "later_periods":"not used in this run; previously examined"}}
    save(out)
    for k,(rs,car,direct) in v7.own_forecasts(rows,books).items():
        d=np.array([r["day"] for r in rs]);y=v1.labels(rs,k)
        tr=d<"2024-01-01";va=(d>="2024-01-01")&(d<"2025-01-01");dev=d>="2025-01-01"
        assert (int(tr.sum()),int(va.sum()),int(dev.sum()))==(2150,2098,1064)
        o,m,cp,other,base,xm,xf=v7.build_features(rs,car,direct,books,k)
        cash=np.array([r["payout"][k-1] for r in rs]);assert np.all(np.abs(o[np.arange(len(y)),y]*100-cash)<=1)
        xs=structural(rs,car,books,k,m,o)
        specs={"market_only":xm,"market_plus_own":xf,
          "market_plus_structure":np.concatenate([xm,xs],2),
          "market_own_structure":np.concatenate([xf,xs],2)}
        p24={"market":m,"own":base};p25=dict(p24)
        for name,x in specs.items():
            for reg in (.15,1.):
                key=name+"_"+str(reg)
                p24[key]=v7.conditional(x,m,y,tr,reg)
                p25[key]=v7.conditional(x,m,y,tr|va,reg)
        scores={n:{"2024":v4.score(p24[n][va],y[va]),"2025H1":v4.score(p25[n][dev],y[dev])} for n in p24}
        selected=min(scores,key=lambda n:scores[n]["2024"])
        result={"scores":scores,"selected_by_2024_logloss":selected,
            "selected_2024_audit":audit(p24[selected],m,o,y,d,va),
            "selected_2025H1_audit":audit(p25[selected],m,o,y,d,dev),
            "market_plus_own_reference_2025H1":audit(p25["market_plus_own_0.15"],m,o,y,d,dev),
            "structural_full_2025H1":audit(p25["market_own_structure_0.15"],m,o,y,d,dev)}
        market="2枠単" if k==1 else "2枠複";out["markets"][market]=result
        print("V11_MARKET",market,json.dumps(result,ensure_ascii=False),flush=True);save(out)
    out["status"]="COMPLETE";save(out);print("V11_COMPLETE",flush=True)
if __name__=="__main__":
    if "--selftest" in sys.argv:
        o=np.array([[2.,3.,6.]])
        m=v7.norm(1/o)
        assert np.allclose((1/o)/m,(1/o).sum(1)[:,None])
        print("SELFTEST_OK")
    else:run()
