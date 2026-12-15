"""Paired scene bootstrap for horizon contrasts at a common 3.2-second target."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .raw_train import write_csv
from .raw_uncertainty import cdf, inputs


def weighted_ap(labels, scores, groups, counts):
    """Tie-aware AP per draw, with integer weights representing repeated scenes."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    y, p, g = (np.asarray(a)[order] for a in (labels, scores, groups))
    ends = np.r_[p[:-1] != p[1:], True]
    result = []
    for block in np.array_split(counts, max(1, len(counts) // 100)):
        w = block[:, g]
        tp = (w * y).cumsum(axis=1)[:, ends]
        n = w.cumsum(axis=1)[:, ends]
        precision = np.divide(tp, n, out=np.zeros_like(tp, dtype=float), where=n > 0)
        if np.any(tp[:, -1] == 0):
            raise ValueError("draw contains no positives")
        result.extend((precision * np.diff(tp, prepend=0, axis=1)).sum(axis=1) / tp[:, -1])
    return np.asarray(result)


def bootstrap(fit, annotations, counts, catalog=None, *, include_observed=False):
    config, cohort, times, excluded, rows, threshold = inputs(fit, annotations, catalog)
    start = 140 if catalog is None else 170
    if excluded or sorted({r["scene_id"] for r in cohort.values()}) != list(range(start, start + 30)):
        raise ValueError("expected common 30-scene cohort")
    first, y, p, g = {}, [], [], []
    observed_y, observed_p, observed_g = [], [], []
    for r in rows:
        e, f, value = r["episode_id"], int(r["cutoff_frame"]), float(r["score"])
        onset = cohort[e]["onset_frame"]
        if onset is None or f < onset:
            y.append(int(onset is not None and onset <= f + 64))
            p.append(value)
            g.append(cohort[e]["scene_id"] - start)
            if r["valid"] == "True":
                observed_y.append(int(r["label"]))
                observed_p.append(value)
                observed_g.append(g[-1])
        if value >= threshold:
            first[e] = min(first.get(e, f), f)
    metrics = ("timely", "timely_ge_08", "gaussian_credit", "gaussian_ge_08",
               "empirical_credit", "empirical_ge_08")
    totals = np.zeros((30, 3 + len(metrics)))
    for e, r in cohort.items():
        t = totals[r["scene_id"] - start]
        if times[e] is None:
            t[1:3] += (1, e in first)
            continue
        t[0] += 1
        if e not in first:
            continue
        f = first[e]
        for i, (values, empirical) in enumerate((([r["onset"]], True), (times[e], False), (times[e], True))):
            upper = cdf(values, (f + 64) / 20, empirical)
            t[3 + 2 * i] += upper - cdf(values, f / 20, empirical)
            t[4 + 2 * i] += upper - cdf(values, math.nextafter((f + 16) / 20, -math.inf), empirical)
    failures, successes, alarms, *credits = (counts @ totals).T
    result = dict(pre_ap=weighted_ap(y, p, g, counts), success_alarms=alarms / successes)
    result.update({k: x / failures for k, x in zip(metrics, credits, strict=True)})
    if include_observed:
        result["native_observed_pre_ap"] = weighted_ap(observed_y, observed_p, observed_g, counts)
    return (config["arm"], config["seed"], config["horizon_frames"]), result


def contrasts(runs):
    pairs = defaultdict(list)
    for (arm, seed, h), metrics in sorted(runs.items()):
        if h == 64:
            continue
        ref = runs[arm, seed, 64]
        for metric, values in metrics.items():
            pairs[arm, h, metric].append((seed, values - ref[metric]))
    for (arm, h, metric), entries in pairs.items():
        groups = [[entry] for entry in entries]
        if len(entries) > 1:
            groups.append(entries)
        for group in groups:
            values = np.mean([x for _, x in group], axis=0)
            low, high = np.quantile(values[1:], [.025, .975])
            yield dict(arm=arm, train_seconds=h / 20, reference_seconds=3.2, metric=metric,
                       seeds="+".join(str(s) for s, _ in group), delta=values[0], low=low, high=high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fits", nargs="+", type=Path)
    parser.add_argument("--test-catalog", type=Path)
    args = parser.parse_args()
    draws = np.random.default_rng(2026).multinomial(30, np.full(30, 1 / 30), size=2000)
    counts = np.vstack((np.ones(30, dtype=int), draws))
    runs = {}
    for fit in args.fits:
        key, metrics = bootstrap(fit, args.annotations, counts, args.test_catalog)
        if key in runs:
            raise ValueError(f"duplicate fit {key}")
        runs[key] = metrics
    write_csv(args.output, list(contrasts(runs)))


if __name__ == "__main__":
    main()
