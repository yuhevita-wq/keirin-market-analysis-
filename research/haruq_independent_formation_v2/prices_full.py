"""Authorized archive reader; never persist plaintext odds, keys or per-race prices."""
from collections import Counter
import gzip,itertools,json,os,tempfile
from pathlib import Path
import numpy as np
from forms import outcomes

class Prices:
 def __init__(self,root,kind):
    self.root=root;self.kind=kind;self.key=None;self.tmp=None;self.audit=Counter()
    self.secret='KEIRIN_SEVEN_BET_PRIVATE_KEY_PEM'
    if os.environ.get(self.secret):
        from research.deletion_ai import secure_seven_bet_bridge as bridge
        self.bridge=bridge;self.tmp,self.key=bridge.secure_key_temp()
        p=root/'research/snowberg_observation_corrected_20261027/compact.json'
        d=json.loads(p.read_text())
        self.gates={(int(x['year']),int(x['cars'])) for x in d['orientation']['sample_checks'] if x['result_match'] and x['markets']['2shatan']['corrected_matches']==x['markets']['2shatan']['labelled_prices_checked'] and x['markets']['2shatan']['original_matches']<x['markets']['2shatan']['corrected_matches']}
    else:
        self.audit['secret_unavailable']=1
 def close(self):
    if self.tmp:self.tmp.cleanup()
 def load(self,year,wanted):
    book={}
    if self.key:
        bridge=self.bridge
        try: cat,_=bridge.catalog(f'{year}-01-01',f'{year}-12-31')
        except AssertionError as e:
            if isinstance(e.args[0],tuple) and e.args[0][0]=='Empty ciphertext catalog':
                self.audit['empty_sealed_year']+=1;cat={}
            else:raise
        label,_=bridge.verified_results(year)
        byday={}
        for rid,v in wanted.items():byday.setdefault(v[0],set()).add(rid)
        for day,files in cat.items():
            if day not in byday:continue
            union={};bad=set()
            with tempfile.TemporaryDirectory(prefix='private_dual_day_') as t:
                for f,sha in files:
                    for rid,rows in bridge.decrypt_sealed(f,sha,self.key,t).items():
                        if rid not in byday[day] or rid in bad:continue
                        v=sorted(rows)
                        if rid in union and union[rid]!=v:
                            bad.add(rid);union.pop(rid,None)
                        else:union[rid]=v
            self.audit['conflicting_encrypted_books']+=len(bad)
            for rid,rows in union.items():
                dt,cars,finish=wanted[rid]
                if tuple(label.get(rid,()))!=tuple(finish):self.audit['podium_conflict_or_missing']+=1;continue
                norm,reason=bridge.normalize_book(rid,day,rows)
                if reason:self.audit[reason]+=1;continue
                if self.kind=='exacta' and (year,len(cars)) not in self.gates:self.audit['orientation_gate_missing']+=1;continue
                kind='2shatan' if self.kind=='exacta' else '3renpuku'
                prices={}
                for r in rows:
                    if r[2]!=kind:continue
                    t=tuple(map(int,r[3].split('-')))
                    # Previous independent explicit-label audit: ordered archive was reversed.
                    t=t[::-1] if self.kind=='exacta' else tuple(sorted(t))
                    lo,hi=float(r[4]),float(r[5])
                    if lo!=hi or t in prices:prices={};break
                    prices[t]=lo
                self.add(book,rid,cars,prices,'sealed')
            self.audit['days_decrypted']+=1
            if self.audit['days_decrypted']%90==0:print('Private price audit',year,dict(self.audit),flush=True)
    # Readable trio grid independently audited; do not substitute trifecta-derived prices.
    if self.kind=='trio':
        p=self.root/f'data/odds_only/odds_{year}.jsonl.gz'
        if p.exists():
            resultfile=self.root/f'data/result_universe_v2/combined/results_{year}.jsonl.gz'
            with gzip.open(resultfile,'rt') as f:
                truth={r['race_id']:tuple(map(int,r['finish_order'])) for l in f if (r:=json.loads(l))}
            with gzip.open(p,'rt') as f:
                for l in f:
                    x=json.loads(l);rid=x['race_id']
                    if rid not in wanted or rid in book:continue
                    day,cars,finish=wanted[rid]
                    if truth.get(rid)!=tuple(finish):continue
                    prices={tuple(sorted(map(int,k.split('=')))):float(v) for k,v in x['odds'].get('3連複',{}).items()}
                    self.add(book,rid,cars,prices,'readable')
    return book
 def add(self,book,rid,cars,prices,source):
    expected=[tuple(cars[i] for i in v) for v in outcomes(len(cars),self.kind)]
    if set(expected)!=set(prices):self.audit['grid_mismatch']+=1;return
    o=np.array([prices[k] for k in expected],np.float32)
    if not np.isfinite(o).all() or (o<1).any():self.audit['bad_price']+=1;return
    book[rid]=o;self.audit['joined_'+source]+=1
