"""Transportable race representations and competing learning algorithms."""
from dataclasses import dataclass
from datetime import date
from itertools import permutations
import unicodedata

import numpy as np
from scipy.special import softmax

FIELDS=('score','win_rate','top2_rate','top3_rate','age','term','b_count','s_count',
        'nige_count','makuri_count','sashi_count','mark_count')
SIMPLE_FIELDS=('score','win_rate','top2_rate','top3_rate','b_count','s_count',
               'nige_count','makuri_count','sashi_count','mark_count')
ROLE_NAMES=('単騎','先頭','番手','3番手以降')
EPS=1e-12


def normalize(a):
    return unicodedata.normalize('NFKC',str(a if a is not None else '')).strip()


def number(a):
    try:
        return float(normalize(a).rstrip('%').replace(',',''))
    except ValueError:
        return np.nan


def key(ticket):
    return '-'.join(map(str,ticket))


def centered(values):
    return values-values.mean(axis=0)


def role(position, size):
    if size==1:
        return 0
    if position==1:
        return 1
    return 2 if position==2 else 3


def soft_group(z):
    return np.maximum(softmax(z),EPS)


@dataclass
class Block:
    x: np.ndarray
    y: np.ndarray
    groups: list


class Race:
    def __init__(self, data):
        self.data=data
        riders={int(c):r for c,r in data['riders'].items()}
        arrangement={int(c):roles for c,roles in data['roles'].items()}
        ids=sorted(riders)
        if not 3<=len(ids)<=9 or set(ids)!=set(arrangement):
            raise ValueError('出走表と並びの車番が一致しません')
        self.ordinal=date.fromisoformat(data['date']).toordinal()
        self.tickets=list(permutations(ids,3))
        self.index={comb:i for i,comb in enumerate(self.tickets)}
        self.n=len(ids)
        if 'payouts' in data:
            pay=data['payouts']
            self.pay=np.array([pay.get(key(c),0) for c in self.tickets],float)
            if not self.pay.any() or not set(pay)<={key(t) for t in self.tickets}:
                raise ValueError('確定払戻の組番が候補集合にありません')
            self.y=(self.pay>0).astype(float)
            self.y/=self.y.sum()
        else:
            self.pay=None
            self.y=np.zeros(len(self.tickets))
        self.stake_count=len(data.get('v20') or ())
        self.v20=np.array([self.index[tuple(c)] for c in data.get('v20',[])],dtype=int)

        raw=np.array([[number(riders[c].get(k)) for k in FIELDS] for c in ids])
        miss=~np.isfinite(raw)
        stats=np.zeros_like(raw)
        for i,values in enumerate(raw.T):
            observed=values[~miss[:,i]]
            if len(observed):
                stats[:,i]=np.where(miss[:,i],0,(values-observed.mean())/max(observed.std(),0.75))
        idx=np.array([[ids.index(c) for c in ticket] for ticket in self.tickets],int)
        teams=np.array([arrangement[c][0] for c in ids])
        pos=np.array([arrangement[c][1] for c in ids])
        size=np.array([arrangement[c][2] for c in ids])
        role_idx=np.array([role(p,s) for p,s in zip(pos,size)])
        role_bits=np.eye(4)[role_idx]
        style_bits=np.array([[normalize(riders[c].get('style'))==s for s in ('逃','両','追')] for c in ids],float)
        same_team=teams[:,None]==teams
        line_mean=same_team@stats[:,:1]/same_team.sum(axis=1,keepdims=True)
        line_max=np.max(np.where(same_team,stats[:,0][None,:],-np.inf),axis=1)
        line_b=np.max(np.where(same_team,stats[:,6][None,:],-np.inf),axis=1)
        role_features=np.column_stack((role_bits,pos,size,line_mean,line_max,line_b))
        ratio_fields=[FIELDS.index(k) for k in SIMPLE_FIELDS]
        rider_mini=np.column_stack((stats[:,ratio_fields],style_bits))
        rider_full=np.column_stack((stats,style_bits,role_features,miss))
        t=teams[idx]
        eq=np.column_stack((t[:,0]==t[:,1],t[:,0]==t[:,2],t[:,1]==t[:,2]))
        sc=stats[:,0][idx]
        pr=stats[:,1][idx]
        pair_diffs=np.column_stack((sc[:,0]-sc[:,1],sc[:,1]-sc[:,2],sc[:,0]-sc[:,2],
                                    pr[:,0]-pr[:,1],pr[:,1]-pr[:,2],sc.min(axis=1),sc.sum(axis=1)))
        self.raw_full=np.column_stack((rider_full[idx].reshape(len(idx),-1),eq,pair_diffs,
            eq*pair_diffs[:,:3],size[idx],role_idx[idx]))
        self.rider_only=np.column_stack((rider_mini[idx].reshape(len(idx),-1),pair_diffs))
        self.line_only=np.column_stack((stats[:,:4][idx].reshape(len(idx),-1),
            role_features[idx].reshape(len(idx),-1),eq,pair_diffs[:,:3]))
        self.classes={
            'first':[int(a) for a,b,c in self.tickets],
            'pair':[(a,b) for a,b,c in self.tickets],
            'shape':[(tuple(e),tuple(r)) for e,r in zip(eq.tolist(),role_idx[idx].tolist(),strict=True)],
        }
        self.designs={}

    def view(self,name):
        if name=='full':
            return self.raw_full
        if name=='riders':
            return self.rider_only
        if name=='lines':
            return self.line_only
        if name=='nonlinear':
            a=np.clip(self.raw_full,-5,5)
            rng=np.random.default_rng(20261206)
            r=rng.standard_normal((a.shape[1],96))/np.sqrt(a.shape[1])
            return np.column_stack((a,np.tanh(a@r),a[:,::3]**2))
        raise ValueError(name)


def stage_flags(value):
    return [int(s in value) for s in ("準決勝","特選","予選","選抜")]


def finish(row):
    return row.get("finish") or np.nan


def mean_or_missing(values, fn=np.mean):
    nums = [x for x in values if np.isfinite(x)]
    return float(fn(nums)) if nums else np.nan


def meeting_features(race):
    history=race.data["history"]
    cars=sorted(map(int,race.data["riders"]))
    assert history.keys()==race.data["riders"].keys()
    indices={c:i for i,c in enumerate(cars)}
    combos=np.array([[indices[c] for c in t] for t in race.tickets])
    recent, examples, extended, shared = [],[],[],{}
    for car in cars:
        rows=history[str(car)]
        assert all(r["date"]<race.data["date"] and r["race_id"][:10]==race.data["id"][:10] for r in rows)
        last=rows[-1] if rows else {}
        ranks=[finish(r) for r in rows]
        laps=[r["last_lap"] or np.nan for r in rows]
        last_form=[finish(last), last.get("last_lap") or np.nan, bool(rows), *stage_flags(last.get("stage",""))]
        recent.append(last_form)
        full=[*last_form,len(rows),mean_or_missing(ranks),mean_or_missing(ranks,np.min),mean_or_missing(laps),
              mean_or_missing(laps,np.min),ranks[-2]-ranks[-1] if len(ranks)>1 else np.nan,
              sum(x==1 for x in ranks),sum(x<=3 for x in ranks),sum(not np.isfinite(x) for x in ranks)]
        examples.append(full)
        extended.append([*full,*[int(mark in last.get("sb","")) for mark in "SB"],
                         *[int(last.get("method")==meth) for meth in ("逃","捲","差","マ")],
                         *[sum(r["method"]==meth for r in rows) for meth in ("逃","捲","差","マ")],
                         *[sum(mark in r["sb"] for r in rows) for mark in "SB"]])
        shared[car]={r["race_id"]:r["finish"] for r in rows if r["finish"] is not None}

    def transform(values):
        matrix=np.array(values,dtype=np.float32)
        present=np.isfinite(matrix).any(axis=0)
        matrix[:,present]-=np.nanmedian(matrix[:,present],axis=0)
        return matrix[combos].reshape(len(combos),-1)

    pairs={}
    for a in cars:
        for b in cars:
            if a!=b:
                mutual=sorted(shared[a].keys() & shared[b].keys())
                diff=[shared[b][key]-shared[a][key] for key in mutual]
                pairs[a,b]=[len(diff),diff[-1] if diff else np.nan,mean_or_missing(diff)]
    pair_matrix=np.array([[*pairs[a,b],*pairs[a,c],*pairs[b,c]] for a,b,c in race.tickets],dtype=np.float32)
    base=centered(race.view("full")).astype(np.float32)
    return {
        "base":base,
        "recent":np.column_stack((base,transform(recent))),
        "meet":np.column_stack((base,transform(examples),pair_matrix)),
        "action":np.column_stack((base,transform(extended),pair_matrix)),
    }
