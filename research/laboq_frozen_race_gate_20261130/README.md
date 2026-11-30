# Frozen LaboQ race gate
This branch does not change LaboQ, Haruq or Grade9. It trains one race-level gate
for the five existing pools together, with per-pool diagnostics. The source
version must be the actual deployed LaboQ version; old LaboQ studies or Haruq
predictions cannot substitute for it.

## Required inputs
Place a UTF-8 JSONL ledger at `research/laboq_frozen_race_gate_20261130/input/ledger.jsonl`
and the exact 40-character source commit SHA at `input/source.sha` in the same
directory. Export from the deployed source with its original ticket amounts,
all eligible races (including losses), actual pre-deadline snapshots and
official returns. No final odds as pre-race features. No missing races silently
dropped, and explicitly empty bundles. Keep a separate coverage audit.
Do not upload secrets, API tokens, keys or personal information.

Each row:
- race_id, source_sha, snapshot_at, cutoff_at, result_at (ISO 8601 timezone)
- feature_provenance: pre_cutoff
- features: only approved numeric and categorical names in train.py (missing
  values allowed; no post-race information)
- bundles: wide, quinella, exacta, trio, trifecta, each with tickets (list of
  {key, stake} from frozen generator) and official_return (total yen for bundle).
  A non-purchased empty original bundle has tickets=[] and official_return=0.

Train and validate using past months, then test on the next month without
looking at its outcomes. Primary objective is summed net yen profit, not
highest ROI. Compare all-buy, learned race gate and no-buy. In validation
only, require at least 20 selected races and profit after removing the largest
race payout; these are research guardrails, not user-defined production rules.
All five original bundles are bought together or skipped together. Per-pool
metrics are diagnostics only; there is no ticket selection or stake optimization.
Previous historical research overlaps these dates; do not label a retrospective
walk-forward result as genuinely unseen live performance.

Run:
```sh
python -m pip install numpy pandas scikit-learn
python research/laboq_frozen_race_gate_20261130/train.py --ledger research/laboq_frozen_race_gate_20261130/input/ledger.jsonl --source-sha "$(cat research/laboq_frozen_race_gate_20261130/input/source.sha)"
```
No actual ledger is present at creation. Real training and profitability are
not yet established. The exported source and ticket replay parity must also
be verified independently; provenance fields alone are not proof.
