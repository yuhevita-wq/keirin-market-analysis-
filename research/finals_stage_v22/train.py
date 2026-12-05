"""Forward-chained 3rentan failure analysis, with independent fitted stages."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

OUT = Path("stage_output")
COST = .95
STAGES = ("first", "second_given_first", "third_given_first_two")
MIN_PROB = 1e-14
POLICIES = ("upstream", "finish_only", "payout_only", "finish_and_payout", "learned_selection")
RAW_WIDTH = 55


def log(x):
    return np.log(np.maximum(x, MIN_PROB))


def normalize(x):
    p = np.maximum(np.asarray(x, dtype=float), MIN_PROB)
    return p / p.sum()


def softmax(x):
    return np.exp(x - logsumexp(x))


def rank(x):
    return np.argsort(np.argsort(-x, kind="stable"), kind="stable") + 1


def group_mass(p, groups):
    return np.array([p[ix].sum() for ix in groups])


def make_features(row):
    # The first 55 columns belong to the V6 race/entry/line and role inputs
    # inherited by V17. Downstream price forecasts start after the V6 block.
    raw = np.asarray(row["X"][:, :RAW_WIDTH], dtype=float)
    assert raw.shape == (row["n"], RAW_WIDTH)
    raw[~np.isfinite(raw)] = np.nan
    tickets = tuple(map(tuple, row["cs"]))
    veterans = normalize(row["p5"])
    recent = normalize(row["frozen_p"])
    assert len(tickets) == len(set(tickets)) == row["n"]
    mapping = {tuple(c): i for i, c in enumerate(tickets)}
    riders = sorted({c for t in tickets for c in t})
    assert len(tickets) == len(riders) * (len(riders) - 1) * (len(riders) - 2)
    assert all(len(t) == len(set(t)) == 3 for t in tickets)
    groups = {}
    cells = {}
    for prefix in ((), *((c,) for c in riders),
                   *itertools.permutations(riders, 2)):
        options = [c for c in riders if c not in prefix]
        indices = [np.array([i for i, t in enumerate(tickets) if t[:len(prefix) + 1] == prefix + (c,)])
                   for c in options] if len(prefix) < 2 else [
                       np.array([mapping[prefix + (c,)]]) for c in options]
        vs = group_mass(veterans, indices)
        rs = group_mass(recent, indices)
        # Probability-weighted role/entry context is available before the race.
        context = []
        for ix in indices:
            x = raw[ix]
            valid = np.isfinite(x)
            w = normalize(veterans[ix])[:, None]
            den = (w * valid).sum(axis=0)
            context.append(np.divide((w * np.where(valid, x, 0.)).sum(axis=0), den,
                                     out=np.full(RAW_WIDTH, np.nan), where=den > 0))
        pv, pr = normalize(vs), normalize(rs)
        groups[prefix] = (np.column_stack((context, log(pv), log(pr), log(pr) - log(pv))),
                          log(pv), tuple(options))
        cells[prefix] = indices
    return {"rid": str(row["rid"]), "date": str(row["date"]), "group": str(row["group"]),
            "tickets": tickets, "groups": groups, "cells": cells, "raw": raw,
            "p": veterans, "recent": recent, "g": np.maximum(row["gbase"], 1e-7),
            "d": np.maximum(row["direct"], 1e-7), "line": np.asarray(row["line"], dtype=int)}


def target(row):
    winner, pay = int(row["winner"]), float(row["payout"])
    assert 0 <= winner < row["n"] and np.isfinite(pay) and pay > 0
    return winner, pay


def fit_choice(examples):
    x = np.concatenate([e[0] for e in examples])
    off = np.concatenate([e[1] for e in examples])
    lengths = np.array([len(e[1]) for e in examples])
    boundaries = np.r_[0, np.cumsum(lengths)[:-1]]
    winners = boundaries + [e[2] for e in examples]
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    scaler = StandardScaler()
    x = np.clip(scaler.fit_transform(imputer.fit_transform(x)), -8, 8)
    reg = .15

    def objective(coef):
        z = off + x @ coef
        max_z = np.maximum.reduceat(z, boundaries)
        e = np.exp(z - np.repeat(max_z, lengths))
        denom = np.add.reduceat(e, boundaries)
        p = e / np.repeat(denom, lengths)
        loss = np.mean(max_z + np.log(denom) - z[winners]) + .5 * reg * (coef @ coef)
        p[winners] -= 1
        return loss, x.T @ p / len(examples) + reg * coef

    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 300, "gtol": 1e-7, "ftol": 1e-10})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"conditional choice failed: {result.message}")
    return (imputer, scaler, result.x), {"races": len(examples), "choices": len(x),
                                         "iterations": result.nit, "objective": result.fun}


def predict_choice(model, features, offsets):
    imputer, scaler, coef = model
    x = np.clip(scaler.transform(imputer.transform(features)), -8, 8)
    return softmax(offsets + x @ coef)


def finish_fit(rows):
    models = []
    reports = []
    for depth, stage in enumerate(STAGES):
        examples = []
        for f, (winner, _) in rows:
            t = f["tickets"][winner]
            x, off, options = f["groups"][t[:depth]]
            examples.append((x, off, options.index(t[depth])))
        model, result = fit_choice(examples)
        models.append(model)
        reports.append({"stage": stage, **result})
    return models, reports


def finish_predict(f, models):
    factors = np.ones((len(f["tickets"]), 3))
    for depth, (x, offsets, _) in f["groups"].items():
        fitted = predict_choice(models[len(depth)], x, offsets)
        for ix, value in zip(f["cells"][depth], fitted):
            factors[ix, len(depth)] = value
    p = factors.prod(axis=1)
    if not np.isclose(p.sum(), 1.):
        raise ValueError(f"probability mass did not sum to one for {f['rid']}")
    return p


def payout_features(f):
    p, g, d = (f[k] for k in ("recent", "g", "d"))
    return np.column_stack((log(g), log(d), log(p), rank(p) / len(p),
                            log(d) - log(g) - log(p), f["raw"][:, 19:55]))


def regressor(loss, iterations, leaf):
    return HistGradientBoostingRegressor(loss=loss, max_iter=iterations,
        max_leaf_nodes=7, min_samples_leaf=leaf, learning_rate=.04,
        l2_regularization=20., early_stopping=False, max_bins=64, random_state=2217)


def payout_fit(rows):
    x = np.stack([payout_features(f)[y] for f, (y, _) in rows])
    y = np.asarray([pay for _, (_, pay) in rows])
    # Mean payout model, stabilized at the 99th percentile of training winners.
    clip = np.quantile(y, .99)
    model = regressor("poisson", 180, 12).fit(x, np.minimum(y, clip))
    return model, {"winning_tickets": len(y), "iterations": model.n_iter_,
                   "train_p99_yen": float(100 * clip)}


def predict(rows, finish, payout):
    out = []
    for f in rows:
        p = finish_predict(f, finish)
        g = np.maximum(payout.predict(payout_features(f)), 1e-7)
        out.append((p, g))
    return out


def selection_features(f, p, g):
    n = len(p)
    p0, g0, d = (f[k] for k in ("p", "g", "d"))
    v = p * g
    blocks = [log(p), log(p0), log(g), log(g0), log(v), log(d),
              log(p) - log(p0), log(g) - log(g0), log(v) - log(d),
              rank(p) / n, rank(v) / n, rank(d) / n]
    for ids in (f["line"],):
        blocks.extend([log(np.bincount(ids, weights=p)[ids]),
                       log(np.bincount(ids, weights=v)[ids])])
    # All legal tickets enter training, including the old policy's exclusions.
    return np.column_stack(blocks)


def selection_fit(oof):
    inputs, labels, weights = [], [], []
    limit = np.quantile([t[1] for _, t, _ in oof], .99)
    for f, (winner, pay), (p, g) in oof:
        x = selection_features(f, p, g)
        n = len(p)
        y = np.zeros(n)
        y[winner] = min(pay, limit)
        inputs.append(x)
        labels.append(y)
        weights.append(np.full(n, 1 / n))
    x, y, w = (np.concatenate(a) for a in (inputs, labels, weights))
    if len(oof) < 50 or np.count_nonzero(y) != len(oof):
        raise ValueError("insufficient or inconsistent out-of-time selection labels")
    model = regressor("poisson", 240, 100).fit(x, y, sample_weight=w / w.mean())
    return model, {"races": len(oof), "candidate_rows": len(y),
                   "positive_labels": int(np.count_nonzero(y)), "iterations": model.n_iter_,
                   "train_p99_yen": float(100 * limit)}


def selection(score):
    natural = np.flatnonzero(score > COST)
    ids = natural if len(natural) >= 2 else np.argsort(-score, kind="stable")[:2]
    return np.sort(ids), max(0, 2 - len(natural))


def policy_scores(f, p, g, model):
    p0, g0, d = (f[k] for k in ("p", "g", "d"))
    return {
        "upstream": np.minimum(p0 * g0, d),
        "finish_only": np.minimum(p * g0, d),
        "payout_only": np.minimum(p0 * g, d),
        "finish_and_payout": np.minimum(p * g, d),
        "learned_selection": np.maximum(model.predict(selection_features(f, p, g)), 0),
    }


def outcome(f, winner, pay, ids, forced=0):
    hit = int(winner in ids)
    return {"rid": f["rid"], "date": f["date"], "group": f["group"], "ids": list(map(int, ids)),
            "count": len(ids), "hit": hit, "forced": forced,
            "payout": 100 * pay * hit, "net": 100 * (pay * hit - COST * len(ids))}


def metrics(rows):
    stake = 100 * sum(r["count"] for r in rows)
    pay = sum(r["payout"] for r in rows)
    daily = Counter()
    for r in rows:
        daily[r["date"]] += r["net"]
    equity = np.r_[0., np.cumsum([daily[k] for k in sorted(daily)])]
    net = pay - COST * stake
    return {"races": len(rows), "hits": sum(r["hit"] for r in rows),
            "hit_rate_pct": 100 * np.mean([r["hit"] for r in rows]),
            "mean_count": stake / 100 / len(rows), "max_count": max(r["count"] for r in rows),
            "forced_tickets": sum(r["forced"] for r in rows),
            "roi_pct": 100 * (pay / stake + 1 - COST), "net_yen": net,
            "net_excluding_largest_payout_yen": net - max(r["payout"] for r in rows),
            "max_daily_drawdown_yen": float(np.max(np.maximum.accumulate(equity) - equity))}


def paired(rows, control, examples, bootstrap=False):
    assert [r["rid"] for r in rows] == [r["rid"] for r in control]
    gains = Counter()
    stats = Counter()
    for a, b, (_, (winner, pay)) in zip(rows, control, examples, strict=True):
        added = set(a["ids"]) - set(b["ids"])
        removed = set(b["ids"]) - set(a["ids"])
        stats["added"] += len(added)
        stats["removed"] += len(removed)
        stats["recovered_hits"] += a["hit"] > b["hit"]
        stats["lost_hits"] += a["hit"] < b["hit"]
        stats["added_net_yen"] += 100 * (pay * (winner in added) - COST * len(added))
        stats["removed_net_yen"] += 100 * (pay * (winner in removed) - COST * len(removed))
        gains[a["date"]] += a["net"] - b["net"]
    delta = sum(gains.values())
    assert np.isclose(delta, stats["added_net_yen"] - stats["removed_net_yen"])
    res = {**stats, "net_delta_yen": delta,
           "delta_without_best_gain_day_yen": delta - max(0, max(gains.values()))}
    if bootstrap:
        rng = np.random.default_rng(2217)
        days = np.array(list(gains.values()))
        values = rng.choice(days, size=(4000, len(days)), replace=True).sum(axis=1)
        res["paired_bootstrap_95_yen"] = np.quantile(values, [.025, .975]).tolist()
    return res


def realized_path(f, p, winner):
    t = f["tickets"][winner]
    path = {}
    for depth, stage in enumerate(STAGES):
        prefix = t[:depth]
        _, _, options = f["groups"][prefix]
        probs = normalize(group_mass(p, f["cells"][prefix]))
        at = options.index(t[depth])
        path[stage] = {"rank": int(rank(probs)[at]), "probability": float(probs[at])}
    assert np.isclose(np.prod([x["probability"] for x in path.values()]), p[winner])
    return path


def mapped_baseline(examples, frozen_file):
    saved = json.loads(Path(frozen_file).read_text())
    assert len(saved) == len(examples)
    output = []
    for (f, (winner, pay)), record in zip(examples, saved, strict=True):
        assert f["rid"] == str(record["rid"])
        by_ticket = {t: i for i, t in enumerate(f["tickets"])}
        ids = [by_ticket[tuple(t)] for t in record["tickets"]]
        assert len(ids) == len(set(ids)) >= 2
        row = outcome(f, winner, pay, ids, record.get("forced", 0))
        assert row["hit"] == record["hit"]
        output.append(row)
    return output


def evaluate(examples, preds, select_model, saved=None):
    policies = {name: [] for name in POLICIES}
    traces = []
    for j, ((f, (winner, pay)), (p, g)) in enumerate(zip(examples, preds, strict=True)):
        scores = policy_scores(f, p, g, select_model)
        for name, score in scores.items():
            ids, forced = selection(score)
            policies[name].append(outcome(f, winner, pay, ids, forced))
        trace = {"rid": f["rid"], "date": f["date"], "group": f["group"],
                 "winner": list(f["tickets"][winner]), "winning_payout_yen": 100 * pay,
                 "old_path": realized_path(f, f["p"], winner),
                 "learned_path": realized_path(f, p, winner),
                 "winning_probability_rank": {"old": int(rank(f["p"])[winner]),
                                              "learned": int(rank(p)[winner])},
                 "estimated_payout_yen": {"old": float(100 * f["g"][winner]),
                                          "learned": float(100 * g[winner])},
                 "winning_gross": {name: float(score[winner]) for name, score in scores.items()},
                 "selection": {}}
        controls = {name: vec[j] for name, vec in (saved or {}).items()}
        controls.update({name: rows[-1] for name, rows in policies.items()})
        for name, row in controls.items():
            k = row["count"]
            probability_hit = bool(rank(p)[winner] <= k)
            last = {"hit": bool(row["hit"]), "count": k, "forced": row["forced"],
                    "same_count_learned_probability_hit": probability_hit,
                    "same_count_upstream_probability_hit": bool(rank(f["p"])[winner] <= k)}
            if name in policies:
                last["missed_below_expected_cost"] = not row["hit"] and scores[name][winner] <= COST
            trace["selection"][name] = last
        trace["learned_selected_tickets"] = [
            {"ticket": list(f["tickets"][i]), "hit": i == winner,
             "learned_p": float(p[i]), "learned_payout_yen": float(g[i] * 100),
             "learned_gross_yen": float(scores["learned_selection"][i] * 100)}
            for i in policies["learned_selection"][-1]["ids"]]
        traces.append(trace)
    return policies, traces


def diagnostic_summary(traces):
    stage_scores = {}
    for stage in STAGES:
        stage_scores[stage] = {}
        for name in ("old_path", "learned_path"):
            p = [r[name][stage]["probability"] for r in traces]
            stage_scores[stage][name] = {"nll": float(-np.mean(log(p))),
                "top1_pct": float(100 * np.mean([r[name][stage]["rank"] == 1 for r in traces]))}
    actual = np.array([r["winning_payout_yen"] for r in traces])
    payout = {}
    for name in ("old", "learned"):
        pred = np.array([r["estimated_payout_yen"][name] for r in traces])
        payout[name] = {"mean_yen": float(pred.mean()), "actual_mean_yen": float(actual.mean()),
                        "median_abs_log_error": float(np.median(np.abs(log(pred) - log(actual)))),
                        "mae_yen": float(np.mean(np.abs(pred - actual)))}
    attribution = {}
    for name in traces[0]["selection"]:
        at = [r["selection"][name] for r in traces]
        at_missed = [r for r in at if not r["hit"]]
        attribution[name] = {"misses": len(at_missed),
            "missed_outside_same_count_learned_probability": sum(not r["same_count_learned_probability_hit"] for r in at_missed),
            "missed_inside_same_count_learned_probability": sum(r["same_count_learned_probability_hit"] for r in at_missed),
            "missed_below_expected_cost": sum(r.get("missed_below_expected_cost", False) for r in at_missed) if name in POLICIES else None}
    return {"finish": stage_scores, "conditional_payout": payout, "miss_counts": attribution}


def split_days(rows, parts):
    days = sorted({f["date"] for f, _ in rows})
    blocks = [[r for r in rows if r[0]["date"] in set(chunk)]
              for chunk in np.array_split(days, parts)]
    assert all(blocks)
    return blocks


def span(rows):
    dates = [f["date"] for f, _ in rows]
    return {"races": len(rows), "start": min(dates), "end": max(dates)}


def check_forward(train, test):
    assert span(train)["end"] < span(test)["start"]
    assert not {f["rid"] for f, _ in train} & {f["rid"] for f, _ in test}


def stage_fit(train, test):
    check_forward(train, test)
    start = time.monotonic()
    finish, detail = finish_fit(train)
    payout, cash = payout_fit(train)
    pred = predict([f for f, _ in test], finish, payout)
    result = {"train": span(train), "predict": span(test), "finish_fits": detail,
              "payout_fit": cash, "seconds": round(time.monotonic() - start, 2)}
    print("FORWARD STAGE FIT", json.dumps(result), flush=True)
    return pred, finish, payout, result


def better_on_both_development(periods):
    eligible = [name for name in POLICIES if name != "upstream" and all(
        period[name]["net_delta_yen"] > 0 and period[name]["delta_without_best_gain_day_yen"] >= 0
        for period in periods)]
    return max(eligible, key=lambda n: min(p[n]["net_delta_yen"] for p in periods)) if eligible else "upstream"


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                                      default=json_scalar))


def study():
    OUT.mkdir(exist_ok=True)
    seed, dev1, dev2, evaluation, manifest, _ = joblib.load("ablation_prepared/folds.joblib")
    assert list(map(len, (seed, dev1, dev2, evaluation))) == [106, 125, 325, 324]
    train_blocks = [[(make_features(r), target(r)) for r in fold] for fold in (seed, dev1, dev2)]
    raw_holdout = evaluation
    del seed, dev1, dev2, evaluation
    seed, warm, development = train_blocks
    past, oof, fits = seed.copy(), [], []
    for block in split_days(warm, 2):
        pred, _, _, report = stage_fit(past, block)
        oof.extend((f, t, pg) for (f, t), pg in zip(block, pred, strict=True))
        past.extend(block)
        fits.append(report)
    dev_report, comparisons = [], []
    for block in split_days(development, 2):
        pred, _, _, report = stage_fit(past, block)
        check_forward([(f, t) for f, t, _ in oof], block)
        model, info = selection_fit(oof)
        print("FORWARD SELECTION FIT", json.dumps(info), flush=True)
        results, traces = evaluate(block, pred, model)
        diffs = {k: paired(v, results["upstream"], block) for k, v in results.items()}
        comparisons.append(diffs)
        dev_report.append({"period": span(block), "stage_fit": report, "selection_fit": info,
                           "metrics": {k: metrics(v) for k, v in results.items()},
                           "paired_vs_upstream": diffs, "attribution": diagnostic_summary(traces)})
        oof.extend((f, t, pg) for (f, t), pg in zip(block, pred, strict=True))
        past.extend(block)
    chosen = better_on_both_development(comparisons)
    dump("development.json", {"warmup_fits": fits, "periods": dev_report, "frozen_policy": chosen})
    print("FROZEN BEFORE EVALUATION", chosen, flush=True)

    # Historical evaluation labels are first accessed after the policy is frozen.
    # Dollar outcomes and finish labels are isolated from all forecast functions.
    holdout_features = [make_features(r) for r in raw_holdout]
    holdout = list(zip(holdout_features, map(target, raw_holdout), strict=True))
    pred, finish, payout, report = stage_fit(past, holdout)
    check_forward([(f, t) for f, t, _ in oof], holdout)
    select_model, info = selection_fit(oof)
    print("FINAL SELECTION FIT", json.dumps(info), flush=True)
    saved = {
        "v18_196": mapped_baseline(holdout, "v18/holdout_policy196.json"),
        "v20": mapped_baseline(holdout, "v20/refit_v18_head_context_rows.json"),
    }
    assert sum(r["count"] for r in saved["v18_196"]) == 2583 and sum(r["hit"] for r in saved["v18_196"]) == 41
    assert sum(r["count"] for r in saved["v20"]) == 2085 and sum(r["hit"] for r in saved["v20"]) == 40
    result, traces = evaluate(holdout, pred, select_model, saved)
    reference = {**saved, "upstream": result["upstream"]}
    wide = {}
    for name, rows in {**result, **saved}.items():
        sub = [r for r in rows if r["count"] >= 16]
        wide[name] = metrics(sub) if sub else {"races": 0}
    summary = {"manifest": manifest, "period": span(holdout), "historical_holdout_reused": True,
               "frozen_policy": chosen, "stage_fit": report, "selection_fit": info,
               "metrics": {k: metrics(v) for k, v in {**result, **saved}.items()},
               "paired": {k: {name: paired(v, base, holdout, True) for name, base in reference.items()}
                          for k, v in result.items()},
               "wide_16_plus_diagnostic": wide, "attribution": diagnostic_summary(traces)}
    dump("summary.json", summary)
    dump("race_traces.json", traces)
    joblib.dump({"finish": finish, "payout": payout, "selection": select_model,
                 "frozen_policy": chosen, "historical_research_only": True},
                OUT / "stage_models.joblib", compress=3)
    print("COMPLETED", json.dumps({"metrics": summary["metrics"], "policy": chosen}), flush=True)


def self_test():
    tickets = list(itertools.permutations(range(1, 5), 3))
    n = len(tickets)
    prob = normalize(np.arange(1, n + 1))
    row = {"rid": "test", "date": "2026-01-01", "group": "test", "cs": tickets,
           "n": n, "X": np.tile(np.arange(RAW_WIDTH), (n, 1)), "p5": prob,
           "frozen_p": prob, "gbase": np.ones(n), "direct": prob,
           "line": np.zeros(n, int), "winner": n - 1, "payout": 100.}
    f = make_features(row)
    assert "winner" not in f and "payout" not in f
    model, report = finish_fit([(f, target(row))] * 20)
    assert len(report) == len(STAGES)
    p = finish_predict(f, model)
    assert np.isclose(p.sum(), 1)
    realized_path(f, p, n - 1)
    ids, forced = selection(np.arange(n) / 2)
    assert len(ids) > 2 and not forced
    ids, forced = selection(np.zeros(n))
    assert list(ids) == [0, 1] and forced == 2
    x = outcome(f, n - 1, 100., ids)
    y = outcome(f, n - 1, 100., [0, n - 1])
    assert paired([y], [x], [(f, target(row))])["net_delta_yen"] == 10000
    assert json.loads(json.dumps({"hits": np.int64(2)}, default=json_scalar)) == {"hits": 2}
    print("STAGE TESTS PASSED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test() if args.self_test else study()
