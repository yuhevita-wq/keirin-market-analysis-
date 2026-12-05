"""Recover the exact V18/V20 scores before tracing their historical misses."""
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.modules["stage_training"] = load_module(ROOT / "finals_stage_v22/train.py", "stage_training")
from stage_training import (dump, make_features, mapped_baseline, metrics, outcome,
                            OUT, paired, rank, realized_path, selection, target)


def miss_gate(factor, direct, hit):
    if hit:
        return "selected"
    if factor <= .95 and direct <= .95:
        return "both_below_cost"
    if factor <= .95:
        return "probability_times_payout_below_cost"
    if direct <= .95:
        return "direct_return_below_cost"
    raise AssertionError("a positive-margin ticket disappeared from the selection")


def frozen_scores(v20, row, model, version):
    x = {k: v for k, v in row.items() if k not in ("winner", "payout")}
    if version == "v20":
        (x,), keep = v20.masked([x], "v18_head_context")
        assert list(model["keep"]) == keep
        assert tuple(model["direct_keys"]) == v20.DK
        assert tuple(model["payout_keys"]) == v20.GK
    probabilities, payouts, returns = v20.v18.predict(x, model["model"])
    p = probabilities["conditional:0.03"]
    g = payouts["learned:q99"]
    d = returns["learned:q99"] if version == "v18_196" else np.median(
        np.stack([returns[key] for key in v20.DK]), axis=0)
    return p, g, d


def audit():
    OUT.mkdir(exist_ok=True)
    v20 = load_module(ROOT / "finals_pruning_v20/train.py", "pruning_v20")
    paths = {"v18_196": Path("v18/model.joblib"), "v20": Path("v21/composition_model.joblib")}
    hashes = {k: sha256(v.read_bytes()).hexdigest() for k, v in paths.items()}
    assert hashes["v18_196"] == "739cbfe3a005445bf85646d23411236a77e92804111e2e355a98afa8ffb956f5"
    assert hashes["v20"] == "f91b9137a355368197bc9992ebe427b3dd1ee3c9f8078e95fec69eebd9547920"
    models = {k: joblib.load(v) for k, v in paths.items()}
    _, _, _, source, _, _ = joblib.load("ablation_prepared/folds.joblib")
    assert len(source) == 324
    examples = [(make_features(r), target(r)) for r in source]
    saved = {
        "v18_196": mapped_baseline(examples, "v18/holdout_policy196.json"),
        "v20": mapped_baseline(examples, "v20/refit_v18_head_context_rows.json"),
    }
    traces = []
    details = {}
    for version, model in models.items():
        rows, gates, deep = [], Counter(), Counter()
        for j, (r, (f, (y, pay))) in enumerate(zip(source, examples, strict=True)):
            p, g, d = frozen_scores(v20, r, model, version)
            factor = p * g
            ids, forced = selection(np.minimum(factor, d))
            row = outcome(f, y, pay, ids, forced)
            rows.append(row)
            assert set(row["ids"]) == set(saved[version][j]["ids"]), (version, f["rid"])
            gate = miss_gate(factor[y], d[y], row["hit"])
            gates[gate] += 1
            if row["count"] >= 21:
                deep[gate] += 1
            # Replacing the conditional payout by the actual winning payout is
            # a counterfactual diagnostic. It never generates a purchase.
            true_payout_factor = float(p[y] * pay)
            trace = {"version": version, "rid": f["rid"], "date": f["date"],
                     "finish": realized_path(f, p, y), "winning_ticket": list(f["tickets"][y]),
                     "winning_probability_rank": int(rank(p)[y]),
                     "probability_top_same_count": bool(rank(p)[y] <= row["count"]),
                     "hit": bool(row["hit"]), "count": row["count"], "forced": forced,
                     "winning_payout_yen": pay * 100, "estimated_winning_payout_yen": float(g[y] * 100),
                     "winning_factor_gross_yen": float(factor[y] * 100),
                     "winning_direct_gross_yen": float(d[y] * 100),
                     "factor_with_actual_winning_payout_yen": true_payout_factor * 100,
                     "payout_only_would_clear_failed_gate": bool(
                         factor[y] <= .95 and d[y] > .95 and true_payout_factor > .95),
                     "gate": gate}
            traces.append(trace)
        per_model = [r for r in traces if r["version"] == version]
        details[version] = {"metrics": metrics(rows), "exact_matches": len(rows),
                            "gates": gates, "gates_21_plus": deep,
                            "missed_in_probability_top_same_count": sum(
                                not r["hit"] and r["probability_top_same_count"] for r in per_model),
                            "payout_only_would_clear_failed_gate": sum(
                                r["payout_only_would_clear_failed_gate"] for r in per_model),
                            "finish_nll": {stage: float(-np.mean(np.log(
                                [r["finish"][stage]["probability"] for r in per_model])))
                                for stage in per_model[0]["finish"]}}
    report = {"historical_holdout_reused": True, "model_hashes": hashes, "results": details,
              "v20_vs_v18": paired(saved["v20"], saved["v18_196"], examples, True)}
    dump("frozen_exact_summary.json", report)
    dump("frozen_exact_races.json", traces)
    print("EXACT FROZEN ATTRIBUTION", json.dumps(report), flush=True)


if __name__ == "__main__":
    audit()
