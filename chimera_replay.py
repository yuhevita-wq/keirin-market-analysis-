from keirin_data import iter_races
from chimera.engine import predict
from collections import Counter,defaultdict
import json,itertools
stats=defaultdict(lambda:defaultdict(Counter))
seen=set()
for r in iter_races('2025-01-01','2026-10-31'):
    d=r['features']['race']['race_date']
    part=sum(d>=x for x in ['2025-07-01','2026-01-01','2026-07-01','2026-10-01'])
    assert r['race_id'] not in seen
    seen.add(r['race_id'])
    pred=predict({k:r[k] for k in ['features','race_id','final_odds','price_phase']})
    for ms in itertools.chain.from_iterable(itertools.combinations(('wide','3rentan','2shafuku','2wakutan'),i) for i in range(1,5)):
        name='+'.join(ms)
        if not any(m in pred for m in ms):continue
        pay=[r['labels']['payout_yen'][m].get(t['key'],0) for m in ms for t in pred.get(m,[])]
        for k in [str(part),'primary' if part<3 else 'reference']:
            stats[k][name]['max_payout']=max(stats[k][name]['max_payout'],sum(pay))
            stats[k][name].update(eligible=1,races=int(bool(pay)),tickets=len(pay),hit_races=int(any(pay)),returned=sum(pay))
    if len(seen)%2000==0:print(len(seen),flush=True)
assert len(seen)==37226
print(json.dumps(stats))
open('chimera/replay.json','w').write(json.dumps(stats,indent=2))
