"""Independent paired scene resampling for the three pooled scaling contrasts."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from audit_pooled_holdout import cohort, credit, digest, SEAL as BASE
from audit_scaling_holdout import SEAL


def draws(d, t, m, onsets, repeats, counts, *, native=False):
    first = {}
    pairs = []
    with (d.with_name(d.name + "-test") / "predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            e = row["episode_id"]
            f = int(row["cutoff_frame"])
            p = float(row["score"])
            o = onsets[e]
            if p >= t:
                first[e] = min(first.get(e, f), f)
            if native and row["valid"] != "True":
                continue
            if o is None or f / 20 < o:
                pairs.append(
                    (
                        p,
                        int(row["label"]) if native else int(o is not None and o <= (f + 64) / 20),
                        int(m[e]["scene_id"]) - 170,
                    )
                )
    score, y, s = np.asarray(sorted(pairs, reverse=True)).T
    end = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]
    aps = []
    for chunk in np.array_split(counts, 40):
        w = chunk[:, s.astype(int)]
        n = w.cumsum(1)[:, end]
        tp = (w * y).cumsum(1)[:, end]
        precision = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        aps.extend((precision * np.diff(tp, axis=1, prepend=0)).sum(1) / tp[:, -1])
    out = {"pre_ap": np.array(aps)}

    if native:
        return out

    def rate(key, es, fn):
        weights = counts[:, [int(m[e]["scene_id"]) - 170 for e in es]]
        out[key] = (weights @ np.array([fn(e) for e in es])) / weights.sum(1)

    rate(
        "success_alarms",
        [e for e, o in onsets.items() if o is None],
        lambda e: e in first,
    )
    for mode in ["hard", "gaussian", "empirical"]:
        es = [e for e in repeats if mode == "hard" or repeats[e]]
        for lead in (0, 16):
            name = ("timely" if mode == "hard" else mode) + (
                "_ge_08" if lead else "" if mode == "hard" else "_credit"
            )
            rate(
                name,
                es,
                lambda e: credit(
                    [onsets[e]] if mode == "hard" else repeats[e],
                    first.get(e),
                    64,
                    lead,
                    mode == "gaussian",
                ),
            )
    return out


def audit(root, manifest, labels, five, table):
    data = cohort(manifest, labels, five)[:3]
    counts = np.vstack(
        [
            np.ones(30, int),
            np.random.default_rng(2026).multinomial(30, [1 / 30] * 30, 2000),
        ]
    )
    models = {}
    for file, expected in [("pooled-horizons", BASE), ("scaling-narrow", SEAL)]:
        path = root / "seals" / f"{file}.json"
        if digest(path) != expected:
            raise ValueError("catalog mismatch")
        for name, r in json.loads(path.read_text()).items():
            d = Path(name)
            p = r["protocol"]
            if d.name != "pooled" or p["horizon_frames"] != 64:
                continue
            variant = d.parent.name.split("-")[0]
            family = {
                "extra50": "pooled_plus50",
                "extra140": "pooled_plus140",
                "narrow": "narrow",
            }.get(variant, "base")
            models[family, p["seed"]] = draws(
                d, r["deployment_threshold"], *data, counts
            )
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        key = row["metric"]
        diff = np.mean(
            [
                models[row["contrast"], int(s)][key] - models["base", int(s)][key]
                for s in row["seeds"].split("+")
            ],
            axis=0,
        )
        np.testing.assert_allclose(
            [diff[0], *np.quantile(diff[1:], [0.025, 0.975])],
            [float(row[k]) for k in ("delta", "low", "high")],
            atol=1e-10,
        )
    print("Verified", len(rows), "paired scaling intervals")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "labels", "five", "table"):
        p.add_argument(key, type=Path)
    audit(**vars(p.parse_args()))
