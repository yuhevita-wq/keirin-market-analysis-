"""Read immutable odds-free predictions, compare market only; do not fit any probability model."""
import argparse,hashlib,pickle,gzip
from pathlib import Path
from independent_audit import evaluate_market
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--frozen',type=Path,required=True);p.add_argument('--kind',choices=['exacta','trio'],required=True)
a=p.parse_args()
sha=hashlib.sha256(a.frozen.read_bytes()).hexdigest()
assert sha==(a.out/'frozen_predictions_sha256.txt').read_text().strip(), 'frozen independent prediction checksum mismatch'
with gzip.open(a.frozen,'rb') as f:info,records=pickle.load(f)
assert info['odds_used'] is False and info['kind']==a.kind
try:
 evaluate_market(records,a.out,a.kind,Path('.'),info)
finally:
 a.frozen.unlink(missing_ok=True)
