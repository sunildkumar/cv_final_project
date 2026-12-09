"""Reconstruct validation metrics without importing training or scoring code."""

import argparse, csv, json, math, statistics as st
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
for key in ("manifest", "five", "curves", "compact", "raw_root", "raw_csv"):
    p.add_argument(key, type=Path)
a = p.parse_args()


def val(path):
    return (
        r for r in map(json.loads, path.read_text().splitlines()) if r["split"] == "val"
    )


times = {
    r["episode_id"]: [x for x in r["seconds"] if x is not None] for r in val(a.five)
}
end = {
    r["episode_id"]: r["frames"] - 1
    for r in val(a.manifest)
    if r["first_success_frame"] is not None or r["episode_id"] in times
}
keys = [(e, t) for e, n in end.items() for t in range(15, n, 16)]
assert (len(times), len(end), len(keys)) == (101, 145, 3907)


def same(x, y):
    if not math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=0):
        raise ValueError((x, y))


def ap(points):
    groups = {}
    for score, y in points:
        groups.setdefault(score, []).append(y)
    pos = n = 0
    total = 0.0
    for score in sorted(groups, reverse=True):
        ys = groups[score]
        pos += sum(ys)
        n += len(ys)
        total += sum(ys) * pos / n
    return total / pos


def reference(e, t, emp):
    if e not in times:
        return (0.0, 0.0, 0.0)
    xs = times[e]
    lo, mid, hi = t / 20, (t + 16) / 20, (t + 64) / 20
    if emp or len(set(xs)) == 1:
        return tuple(
            st.mean(fn(x) for x in xs)
            for fn in (
                lambda x: x <= hi,
                lambda x: lo < x <= hi,
                lambda x: mid <= x <= hi,
            )
        )
    d = st.NormalDist.from_samples(xs)
    return d.cdf(hi), d.cdf(hi) - d.cdf(lo), d.cdf(hi) - d.cdf(mid)


refs = {(e, t, b): reference(e, t, b) for e, t in keys for b in (False, True)}
for raw, path in ((False, a.compact), (True, a.raw_csv)):
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        if raw:
            pred = {
                (x["episode_id"], int(x["cutoff_frame"])): float(x["score"])
                for x in csv.DictReader(
                    (a.raw_root / r["fit"] / "predictions.csv").open()
                )
            }
        else:
            z = np.load(a.curves / f"{r['tag']}-140-{r['seed']}" / "validation.npy")
            pred = dict(zip(keys, map(float, z), strict=True))
        assert set(pred) == set(keys)
        observed = [k for k in keys if k[1] + 64 <= end[k[0]]]
        support = observed if r["support"] == "observed" else keys
        if not raw:
            same(
                ap(
                    (pred[e, t], e in times and times[e][0] <= (t + 64) / 20)
                    for e, t in support
                    if e not in times or times[e][0] > t / 20
                ),
                r[("" if support is observed else "active_") + "pre_ap"],
            )
        assert len(support) == int(r["windows"])
        emp = r["distribution"] == "empirical"
        q = [refs[e, t, emp][0] for e, t in support]
        scores = [pred[k] if raw else 1 / (1 + math.exp(-pred[k])) for k in support]
        mse = st.mean((x - y) ** 2 for x, y in zip(q, scores))
        same(mse, r["soft_mse" if raw else "mse"])
        if raw:
            same(
                st.mean(x * (1 - y) ** 2 + (1 - x) * y * y for x, y in zip(q, scores)),
                r["expected_binary_brier"],
            )
        for matched in [True] if raw else [False, True]:
            cal = keys if raw else support if matched else observed
            peaks = sorted(
                max(pred[k] for k in cal if k[0] == e) for e in end if e not in times
            )
            cut = peaks[-3]
            first = {}
            for e, t in support:
                if pred[e, t] > cut:
                    first.setdefault(e, t)
            prefix = "" if raw or not matched else "matched_"
            same(len(set(first) - set(times)), r[prefix + "false_alarms"])
            for i, key in enumerate(
                ["timely_credit", "timely_ge_08_credit"]
                if raw
                else [prefix + "warning"],
                1,
            ):
                same(
                    sum(refs[e, t, emp][i] for e, t in first.items() if e in times)
                    / len(times),
                    r[key],
                )
    print("verified", len(rows), path)

# Draw 2 is the previously frozen validation repeat, including its nulls.
paired = {r["episode_id"]: r["seconds"][:2] for r in val(a.five)}
smoothing = list(csv.DictReader(a.compact.with_name("moderate-smoothing.csv").open()))
for r in smoothing:
    z = np.load(a.curves / f"{r['tag']}-140-{r['seed']}" / "validation.npy")
    for name in ("full", "original", "repeat"):
        for active in (False, True):
            points = []
            for (e, t), score in zip(keys, z, strict=True):
                if not active and t + 64 > end[e]:
                    continue
                if e in paired:
                    if name != "full" and paired[e][1] is None:
                        continue
                    onset = paired[e][int(name == "repeat")]
                    if t / 20 >= onset:
                        continue
                    points.append((score, (t + 64) / 20 >= onset))
                else:
                    points.append((score, False))
            same(ap(points), r[name + ("_active" if active else "") + "_pre_ap"])
print("verified", len(smoothing), "smoothing comparisons")
