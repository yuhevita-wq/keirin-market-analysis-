"""Learn race/line attributes consistently associated with V5 finish errors.

All fits are diagnostic conditional-choice comparisons. Nothing selects tickets.
The held-out probabilities are frozen, forward predictions from the V5 study.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("error_learning_output")
STAGES = ("first", "second_given_first", "third_given_first_two")
FIELDS = {
    "ability": ("score",),
    "recent_record": ("win_rate", "top2_rate", "top3_rate"),
    "tactics": ("s_count", "b_count"),
    "experience": ("age", "term"),
    "line_role": ("line_position", "line_size", "same_line_first", "same_line_second",
                  "ahead_of_first_on_line", "ahead_of_second_on_line", "line_score_max"),
    "line_opposition": ("rival_line_score_max", "line_score_gap", "rival_leaders",
                        "rival_leader_b_max", "line_leader_b"),
}
L2 = .12
SEED = 2218


def finite(x):
    z = np.asarray(x, float)
    return z[np.isfinite(z)]


def maximum(values):
    z = finite(values)
    return float(z.max()) if z.size else np.nan


def number(src, value):
    try:
        v = float(src.num(value))
    except (ValueError, TypeError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def attributes(src, entries, lines, car, prefix):
    line, pos, size = lines[car][:3]
    previous = list(prefix) + [None] * (2 - len(prefix))
    crew = [c for c in entries if lines[c][0] == line]
    rival = [c for c in entries if lines[c][0] != line]
    own_leaders = [c for c in crew if lines[c][1] == 1 and lines[c][2] > 1]
    rival_leaders = [c for c in rival if lines[c][1] == 1 and lines[c][2] > 1]
    scores = {c: number(src, entries[c].get("score")) for c in entries}
    own_score = maximum([scores[c] for c in crew])
    rival_score = maximum([scores[c] for c in rival])
    attrs = {key: number(src, entries[car].get(key))
             for family, keys in FIELDS.items() if family not in ("line_role", "line_opposition")
             for key in keys}
    attrs.update(line_position=float(pos), line_size=float(size), line_score_max=own_score,
                 rival_line_score_max=rival_score, line_score_gap=own_score-rival_score,
                 rival_leaders=float(len(rival_leaders)),
                 rival_leader_b_max=maximum([number(src, entries[c].get("b_count")) for c in rival_leaders]),
                 line_leader_b=maximum([number(src, entries[c].get("b_count")) for c in own_leaders]))
    for label, rider in zip(("first", "second"), previous, strict=True):
        same = rider is not None and lines[rider][0] == line
        attrs[f"same_line_{label}"] = float(same)
        attrs[f"ahead_of_{label}_on_line"] = float(same and pos < lines[rider][1])
    return attrs


def race_examples(src, row):
    race = row["r"]
    entries, lines = race["es"], race["lm"]
    tickets = [tuple(t) for t in row["c"]]
    prob = np.asarray(row["q"], float)
    assert len(tickets) == len(set(tickets)) == len(prob) and np.isclose(prob.sum(), 1)
    assert set(entries) == set(lines)
    y = int(row["y"])
    assert 0 <= y < len(tickets)
    actual = tickets[y]
    for depth, stage in enumerate(STAGES):
        prefix = actual[:depth]
        options = sorted(set(entries) - set(prefix))
        match = [c for c, t in enumerate(tickets) if t[:depth] == prefix]
        sums = defaultdict(float)
        for idx in match:
            sums[tickets[idx][depth]] += prob[idx]
        assert set(sums) == set(options)
        p = np.maximum([sums[c] for c in options], 1e-12)
        p /= p.sum()
        feats = [attributes(src, entries, lines, car, prefix) for car in options]
        yield {"rid": str(race["rid"]), "date": str(race["date"]), "stage": stage,
               "actual_index": options.index(actual[depth]), "actual": actual[depth],
               "options": options, "p": p, "attrs": feats}


def columns(rows, fields):
    return np.asarray([[a[f] for f in fields] for race in rows for a in race["attrs"]], float)


def fit(rows, fields):
    x = columns(rows, fields)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    x = np.clip(scaler.fit_transform(imputer.fit_transform(x)), -8., 8.)
    lp = np.concatenate([np.log(r["p"]) for r in rows])
    lengths = np.array([len(r["p"]) for r in rows])
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    actual = starts + [r["actual_index"] for r in rows]

    def loss(w):
        s = lp + x @ w
        mx = np.maximum.reduceat(s, starts)
        exp = np.exp(s - np.repeat(mx, lengths))
        total = np.add.reduceat(exp, starts)
        q = exp / np.repeat(total, lengths)
        value = np.mean(mx + np.log(total) - s[actual]) + .5 * L2 * (w @ w)
        q[actual] -= 1.
        return value, x.T @ q / len(rows) + L2 * w

    result = minimize(loss, np.zeros(len(fields)), jac=True, method="L-BFGS-B",
                      options={"maxiter": 250, "ftol": 1e-10, "gtol": 1e-7})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"conditional choice failed: {result.message}")
    return (imputer, scaler, result.x), {"races": len(rows), "candidate_choices": len(x),
        "iterations": int(result.nit), "coefficients_per_standard_deviation": dict(zip(fields, result.x.tolist()))}


def compare(rows, fields, model):
    imputer, scaler, w = model
    x = np.clip(scaler.transform(imputer.transform(columns(rows, fields))), -8., 8.)
    edge = np.r_[0, np.cumsum([len(r["p"]) for r in rows])]
    gains, records = [], []
    for i, row in enumerate(rows):
        p = row["p"]
        y = row["actual_index"]
        offset = np.log(p)
        s = offset + x[edge[i]:edge[i + 1]] @ w
        gain = float(s[y] - logsumexp(s) - offset[y])
        gains.append(gain)
        old_rank = int(np.flatnonzero(np.argsort(-p, kind="stable") == y)[0]) + 1
        rank = int(np.flatnonzero(np.argsort(-s, kind="stable") == y)[0]) + 1
        old_best = int(np.argmax(p))
        records.append({"rid": row["rid"], "date": row["date"], "winner": row["actual"],
                        "original_top": row["options"][old_best], "original_rank": old_rank,
                        "diagnostic_rank": rank, "log_loss_gain": gain,
                        "winner_attributes": row["attrs"][y], "original_top_attributes": row["attrs"][old_best]})
    days = defaultdict(list)
    for r, g in zip(rows, gains, strict=True):
        days[r["date"]].append(g)
    sums = np.asarray([sum(v) for v in days.values()])
    sizes = np.asarray([len(v) for v in days.values()])
    sample = np.random.default_rng(SEED).integers(0, len(sums), size=(4000, len(sums)))
    bounds = np.quantile(sums[sample].sum(1) / sizes[sample].sum(1), [.025, .975])
    return {"mean_log_loss_gain": float(np.mean(gains)), "day_bootstrap_ci95": bounds.tolist(),
            "original_top1": sum(r["original_rank"] == 1 for r in records),
            "diagnostic_top1": sum(r["diagnostic_rank"] == 1 for r in records),
            "recovered_top1": sum(r["original_rank"] > 1 and r["diagnostic_rank"] == 1 for r in records),
            "lost_top1": sum(r["original_rank"] == 1 and r["diagnostic_rank"] > 1 for r in records)}, records


def out_of_time(train, test):
    assert train and test and max(x["date"] for x in train) < min(x["date"] for x in test)
    assert not {x["rid"] for x in train} & {x["rid"] for x in test}


def splits(days, rows):
    mids = set(days[:len(days)//2])
    return [x for x in rows if x["date"] in mids], [x for x in rows if x["date"] not in mids]


def read_v5():
    path = ROOT / "finals_joint_v6/train.py"
    spec = importlib.util.spec_from_file_location("joint_inputs", path)
    joint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(joint)
    folds, manifest = joint.load()
    # The first V5 block carries a V2 fallback, so use only V5-predicted folds.
    blocks = [list(x) for x in folds[1:]]
    return joint.v, blocks, manifest


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    return None if isinstance(value, float) and not np.isfinite(value) else value


def write(name, contents):
    (OUT / name).write_text(json.dumps(clean(contents), ensure_ascii=False, indent=2, allow_nan=False))


def run():
    src, blocks, manifest = read_v5()
    OUT.mkdir(exist_ok=True)
    assert len(blocks) == 3
    assert len(blocks[-1]) == 324
    stages = [{stage: [] for stage in STAGES} for _ in blocks]
    for store, fold in zip(stages, blocks, strict=True):
        for race in fold:
            for example in race_examples(src, race):
                store[example["stage"]].append(example)

    frozen_report, evaluation_report, details = {}, {}, {}
    all_fields = tuple(x for family in FIELDS.values() for x in family)
    variants = {**FIELDS, "all": all_fields,
                **{"without_" + k: tuple(x for x in all_fields if x not in v) for k, v in FIELDS.items()}}
    for stage in STAGES:
        seed, mid, holdout = [fold[stage] for fold in stages]
        d1, d2 = splits(sorted({x["date"] for x in mid}), mid)
        frozen_report[stage] = {}
        for k, fields in variants.items():
            windows = []
            for train, test in ((seed, d1), (seed + d1, d2)):
                out_of_time(train, test)
                model, info = fit(train, fields)
                score, _ = compare(test, fields, model)
                windows.append({"fit": info, "test_races": len(test), **score})
            frozen_report[stage][k] = windows
        print("FORWARD DEVELOPMENT", stage, len(seed), len(d1), len(d2), flush=True)
    write("development.json", frozen_report)

    frozen_trace = json.loads(Path("frozen_exact/frozen_exact_races.json").read_text())
    v20 = {r["rid"]: r for r in frozen_trace if r["version"] == "v20"}
    assert len(v20) == 324
    for stage in STAGES:
        seed, mid, holdout = [fold[stage] for fold in stages]
        assert {r["rid"] for r in holdout} == set(v20)
        out_of_time(seed + mid, holdout)
        evaluation_report[stage], details[stage] = {}, {}
        for k, fields in variants.items():
            model, info = fit(seed + mid, fields)
            score, rows = compare(holdout, fields, model)
            evaluation_report[stage][k] = {"fit": info, **score}
            if k in FIELDS or k == "all":
                for row in rows:
                    frozen = v20[row["rid"]]
                    row["v20_ticket_hit"] = frozen["hit"]
                    row["v20_stage_rank"] = frozen["finish"][stage]["rank"]
                    row["v20_points"] = frozen["count"]
                details[stage][k] = rows
                misses = [r for r in rows if not r["v20_ticket_hit"] and r["v20_stage_rank"] > 1]
                evaluation_report[stage][k]["v20_miss_stage_cohort"] = {
                    "races": len(misses),
                    "v5_original_top1": sum(r["original_rank"] == 1 for r in misses),
                    "v5_diagnostic_top1": sum(r["diagnostic_rank"] == 1 for r in misses),
                    "mean_v5_log_loss_gain": float(np.mean([r["log_loss_gain"] for r in misses])) if misses else None,
                }
        overall = evaluation_report[stage]["all"]["mean_log_loss_gain"]
        for family in FIELDS:
            only = evaluation_report[stage][family]
            removed = evaluation_report[stage]["without_" + family]
            dev = frozen_report[stage][family]
            only["full_model_gain_minus_without_family"] = overall - removed["mean_log_loss_gain"]
            only["positive_in_both_dev_windows"] = all(r["mean_log_loss_gain"] > 0 for r in dev)
            only["supported"] = only["positive_in_both_dev_windows"] and only["day_bootstrap_ci95"][0] > 0
        print("EVALUATION", stage, json.dumps(clean({
            k: {m: v[m] for m in ("mean_log_loss_gain", "day_bootstrap_ci95", "recovered_top1", "lost_top1", "supported") if m in v}
            for k, v in evaluation_report[stage].items() if k in FIELDS or k == "all"})), flush=True)

    paths = ("relationship_prepared/folds.joblib", "v5_final/holdout_predictions.joblib")
    fingerprints = {}
    for path in paths:
        with Path(path).open("rb") as f:
            fingerprints[path] = hashlib.file_digest(f, "sha256").hexdigest()
    write("summary.json", {"reference": "V5 out-of-time probabilities", "fold_sizes": [len(f) for f in blocks],
          "holdout_already_used_in_prior_studies": True, "fit_scope": "diagnosis only",
          "input_hashes": fingerprints, "evaluation": evaluation_report, "upstream": manifest})
    write("race_diagnostics.json", details)


def self_test():
    rows = []
    for k in range(20):
        rows.append({"rid": str(k), "date": f"2026-01-{k+1:02d}",
                     "actual": 2, "actual_index": 1, "options": [1, 2, 3],
                     "p": np.array([.5,.3,.2]), "attrs": [{"x": 0}, {"x": 2}, {"x": 0}]})
    out_of_time(rows[:12], rows[12:])
    model, stats = fit(rows[:12], ("x",))
    result, logs = compare(rows[12:], ("x",), model)
    assert stats["candidate_choices"] == 36 and len(logs) == 8
    assert result["mean_log_loss_gain"] > 0 and result["diagnostic_top1"] == 8
    print("Chronology, grouped loss, and paired diagnostics tested.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test() if args.self_test else run()
