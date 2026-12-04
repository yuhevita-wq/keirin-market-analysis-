"""Single-race V14/V15 entry_line inference, no result or payout input."""
import json,sys,itertools
from pathlib import Path
import numpy as np
import joblib
import importlib.util
root=Path(__file__).resolve().parents[1]
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
strength=load_module("strength",root/"finals_strength_v14/train.py")
s=load_module("selection",root/"finals_set_selection_v15/train.py")
# Live adapter: remove ONLY the label extraction block from V15 build.
# Exact same feature generation; no fictitious winner/payout.
import inspect
src=inspect.getsource(s.build)
start=src.index(" paid=r[\"paid\"].get(b)")
end=src.index(" return {",start)
src=src[:start]+src[end:]
src=src.replace(',"winner":y,"pay":pay','')
assert '"winner":y' not in src and 'r["paid"]' not in src and 'r["podium"]' not in src
exec(compile(src,"live_build","exec"),s.__dict__)
data=[
[1,"藤岡祐馬","神奈川",27,129,"逃",3.92,74.11,4,7,5,1,1,0,5,2,3,9,26.3,36.8,52.6],
[2,"桜井雄太","愛知",35,100,"逃",3.92,76.50,1,5,2,11,1,2,9,7,1,7,37.5,66.6,70.8],
[3,"齊藤宏樹","東京",27,129,"逃",3.92,75.23,4,11,9,4,0,0,9,4,0,8,42.8,61.9,61.9],
[4,"中野楚樂","宮城",24,129,"逃",3.92,81.04,8,12,7,9,3,0,18,1,2,0,85.7,90.4,100.0],
[5,"大中拓磨","兵庫",37,111,"逃",3.93,74.20,11,6,1,1,6,1,6,3,4,7,30.0,45.0,65.0],
[6,"山田圭二","愛知",54,70,"追",3.92,73.16,2,0,0,0,4,1,2,3,5,14,8.3,20.8,41.6],
[7,"藤野竜也","栃木",26,117,"追",3.92,76.16,3,0,0,0,7,4,4,7,7,6,16.6,45.8,75.0]]
keys="car player_name prefecture age term style gear score s_count b_count nige_count makuri_count sashi_count mark_count first_count second_count third_count outside_count win_rate top2_rate top3_rate".split()
es={a[0]:{**dict(zip(keys,a)),"class":"A3"} for a in data}
lm={c:(i,j+1,len(g)) for i,g in enumerate([[1,5],[3,7],[4,2],[6]]) for j,c in enumerate(g)}
r={"rid":"202612043809","date":"2026-12-04","group":"F2_A3","es":es,"lm":lm}
assert not {"paid","podium","label"} & set(r)
model=joblib.load("strength/entry_line/model.joblib")
assert model["mode"]=="entry_line"
inp=strength.make_input(r,"entry_line")
pred=strength.predict(inp,model["models"],model["temperatures"])
f=strength.serialize([inp],[pred])[0]
output={"source":"https://keirin.kdreams.jp/shizuoka/racedetail/3820261202030009/","race":r["rid"],"mode":"entry_line","winner_probabilities":pred[2][0][()],"bets":{}}
for b in s.BETS:
 z=joblib.load(Path("selection")/b/"entry_line"/b/"model.joblib")
 assert z["mode"]=="entry_line" and z["bet"]==b
 rr=s.build(r,f,b)
 assert not {"winner","pay"} & set(rr)
 result={}
 for k in s.COUNTS:
  choices,audit=s.choose_sets(rr,k,z["model"])
  frozen=z["frozen"][str(k)]
  name=frozen["profit_choice"]
  ids=choices[name]
  row={"algorithm":name,"positive_both_dev":frozen["positive_both_dev"],
       "robust_relative_choice":frozen["robust_relative_choice"],
       "tickets":[{"ticket":list(rr["tickets"][i]),"probability":float(rr["p"][i])} for i in ids],
       "joint_probability":float(rr["p"][list(ids)].sum()),"audit":audit}
  result[str(k)]=row
  print("PREDICTION",b,k,json.dumps(row,ensure_ascii=False),flush=True)
 output["bets"][b]=result
print("WINNER",json.dumps(output["winner_probabilities"]),flush=True)
Path("live_output").mkdir(exist_ok=True)
Path("live_output/prediction.json").write_text(json.dumps(output,ensure_ascii=False,indent=2))
print("LIVE INFERENCE COMPLETE",flush=True)
