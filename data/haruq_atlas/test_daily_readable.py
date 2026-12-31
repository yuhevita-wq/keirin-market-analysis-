"""Offline regression tests: never calls the network."""
import json
import sys
import tempfile
import types
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch
class HTTPError(Exception):
    def __init__(self, message, response=None):
        super().__init__(message)
        self.response=response
class Response:
    status_code=200
requests=types.SimpleNamespace(HTTPError=HTTPError,Response=Response)
import collect_daily_readable as d

DAY=date(2026,12,1)
R1="1120261201010001"; R2="1120261201010002"; R3="1120261201010003"
def sample(rid, day=DAY):
    races=[dict(race_id=rid,race_date=str(day),entry_count="5",line_status="published")]
    entries=[dict(race_id=rid,race_date=str(day),car_no=str(i),player_name=f"選手{i}") for i in range(1,6)]
    results=[dict(**e,finish_position=str(i)) for i,e in enumerate(entries,1)]
    return races[0],entries,results,[dict(race_id=rid,race_date=str(day),ticket_type="3連単",payout_yen="1000")]

class Session:
    last_response=types.SimpleNamespace(text="calendar")
    headers={}
    def close(self):pass
class ExcludedRace(Exception):pass
calls=[]
state={"fail":True,"block":False,"urls":{R1:"url1",R2:"url2",R3:"url3"}}
def discover(s,day,pause):return state["urls"]
def collect(s,day,rid,url,grades):
    calls.append(rid)
    if rid==R3:raise ExcludedRace()
    if rid==R2 and state["fail"]:
        if state["block"]:
            response=requests.Response();response.status_code=429
            raise requests.HTTPError("rate limited",response=response)
        raise ValueError("temporary parse failure")
    return sample(rid)
fake=types.SimpleNamespace(Session=Session,card=types.SimpleNamespace(USER_AGENT="test"),
    odds=types.SimpleNamespace(discover=discover,ExcludedRace=ExcludedRace),
    grade_parser=types.SimpleNamespace(discover_meeting_grades_from_daily_html=lambda x:{}),collect=collect)

with tempfile.TemporaryDirectory() as t, patch.dict(sys.modules,{"collect_november_readable":fake,"requests":requests}):
    root=Path(t)
    assert d.plan(root,DAY,DAY+timedelta(days=2),2)==[DAY+timedelta(days=2),DAY]
    assert d.collect_day(root,DAY)==3
    p=d.folder(root,DAY)
    s=d.load_summary(p)
    assert s["saved_ids"]==[R1] and s["missing_ids"]==[R2] and s["girls_ids"]==[R3]
    assert not d.complete(root,DAY)
    # Shrunk discovery cannot cause false completion.
    state["urls"]={R1:"url1",R3:"url3"}
    assert d.collect_day(root,DAY)==3 and d.load_summary(p)["missing_ids"]==[R2]
    state["urls"]={R1:"url1",R2:"url2",R3:"url3"}
    state["block"]=True
    assert d.collect_day(root,DAY)==42 and d.load_summary(p)["blocked"]
    state["fail"]=False
    assert d.collect_day(root,DAY)==0 and d.complete(root,DAY)
    assert calls.count(R1)==1 and calls.count(R3)==1 and calls.count(R2)==3
    before={f:d.digest(p/f) for f in d.FILES}
    assert d.collect_day(root,DAY)==0 and before=={f:d.digest(p/f) for f in d.FILES}
    d.coverage(root,DAY+timedelta(days=2))
    c=json.loads((root/"daily-index.json").read_text())
    assert c["complete_days"]==1 and c["totals"]["saved_races"]==2
    assert c["contiguous_through"]==str(DAY) and c["incomplete_dates"]==["2026-12-02","2026-12-03"]
    # Data corruption detected, not silently declared complete.
    (p/"entries.csv.gz").write_bytes(b"corrupted")
    assert not d.complete(root,DAY)
    assert DAY in d.plan(root,DAY,DAY+timedelta(days=1),2)
print("ATLAS offline tests passed: partial, retry, shrinking calendar, 429, deduplication, integrity, coverage.")
