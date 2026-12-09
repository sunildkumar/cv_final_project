"""Paired scene bootstrap for horizon contrasts at a common 3.2-second target."""

import argparse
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


def bootstrap(fit, annotations, counts):
    config, cohort, times, excluded, rows, threshold = inputs(fit, annotations)
    if excluded or sorted({r["scene_id"] for r in cohort.values()}) != list(range(140, 170)):
        raise ValueError("expected common 30-scene validation cohort")
    first, y, p, g = {}, [], [], []
    for r in rows:
        e, f, value = r["episode_id"], int(r["cutoff_frame"]), float(r["score"])
        onset = cohort[e]["onset_frame"]
        if onset is None or f < onset:
            y.append(int(onset is not None and onset <= f + 64))
            p.append(value)
            g.append(cohort[e]["scene_id"] - 140)
        if value >= threshold:
            first[e] = min(first.get(e, f), f)
    # Columns are failures, timely, Gaussian credit, successes and alarms.
    totals = np.zeros((30, 5))
    for e, r in cohort.items():
        t = totals[r["scene_id"] - 140]
        if times[e] is None:
            t[3:] += (1, e in first)
        else:
            t[0] += 1
            if e in first:
                f = first[e]
                t[1] += f < r["onset_frame"] <= f + 64
                t[2] += cdf(times[e], (f + 64) / 20) - cdf(times[e], f / 20)
    failures, timely, credit, successes, alarms = (counts @ totals).T
    return (config["arm"], config["seed"], config["horizon_frames"]), dict(
        pre_ap=weighted_ap(y, p, g, counts), timely=timely / failures,
        gaussian_credit=credit / failures, success_alarms=alarms / successes)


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
    args = parser.parse_args()
    draws = np.random.default_rng(2026).multinomial(30, np.full(30, 1 / 30), size=2000)
    counts = np.vstack((np.ones(30, dtype=int), draws))
    runs = {}
    for fit in args.fits:
        key, metrics = bootstrap(fit, args.annotations, counts)
        if key in runs:
            raise ValueError(f"duplicate fit {key}")
        runs[key] = metrics
    write_csv(args.output, list(contrasts(runs)))


if __name__ == "__main__":
    main()
