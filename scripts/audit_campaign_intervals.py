"""Recheck the full released campaign on the shared BS filesystem."""

import csv, json
from pathlib import Path
import numpy as np
from audit_scaling_intervals import cohort, draws

h = Path.home()
root = h / "cv-task3-token-training/outputs"
data = cohort(
    h / "cv-task3-tokens/outputs/production/manifest.jsonl",
    h / "cv-task3-moderate/outputs/annotations/labels.jsonl",
    h / "cv-moderate-extra/outputs/annotations/five-test-v1.jsonl",
)
counts = np.vstack(
    [np.ones(30, int), np.random.default_rng(2026).multinomial(30, [1 / 30] * 30, 2000)]
)
runs = {}
pairs = {
    "pooled_plus50": ("extra50/pooled", "base/pooled"),
    "pooled_plus140": ("extra140/pooled", "base/pooled"),
    "narrow": ("narrow/pooled", "base/pooled"),
    "raw_plus50": ("extra50/raw", "base/raw"),
    "raw_plus140": ("extra140/raw", "bs1match/raw"),
    "weight10": ("lambda10/aux", "bs1match/raw"),
    "weight100": ("lambda100/aux", "bs1match/raw"),
    "aux_vs_raw": ("base/aux", "base/raw"),
    "raw_vs_pooled": ("base/raw", "base/pooled"),
    "shallow": ("shallow/raw", "base/raw"),
    "short_raw": ("h32/raw", "base/raw"),
    "short_aux": ("h32/aux", "base/aux"),
    "short_aux_vs_raw": ("h32/aux", "h32/raw"),
}
for p in (root / "seals").glob("*.json"):
    for d, r in json.load(open(p)).items():
        d = Path(d)
        k = d.parent.name.split("-")[0]
        if k.startswith("seed") or k == "production":
            k = "base"
        key = k + "/" + d.name
        if not any(key in pair for pair in pairs.values()):
            continue
        runs[key, int(r["protocol"]["seed"])] = draws(
            d, r["deployment_threshold"], *data[:3], counts
        )
        runs[key, int(r["protocol"]["seed"])]["native_observed_pre_ap"] = draws(
            d, r["deployment_threshold"], *data[:3], counts, native=True
        )["pre_ap"]
n = 0
for row in csv.DictReader(open("/tmp/test-final-intervals.csv")):
    a, b = pairs[row["contrast"]]
    k = row["metric"]
    diff = np.mean(
        [runs[a, int(s)][k] - runs[b, int(s)][k] for s in row["seeds"].split("+")],
        axis=0,
    )
    np.testing.assert_allclose(
        [diff[0], *np.quantile(diff[1:], [0.025, 0.975])],
        [float(row[j]) for j in ["delta", "low", "high"]],
        atol=1e-10,
        err_msg=str(row),
    )
    n += 1
if n != 223:
    raise ValueError(f"Expected 223 rows, found {n}")
print("Verified", n)
