"""Independent distributional audit for frozen compact controls and matched training."""

import argparse, csv, json, math, statistics
from pathlib import Path

import numpy as np
import torch

from .scene_curves import arrays, digest, fit, load, metrics, permitted, require


def cdf(seconds, t, empirical=False):
    if seconds is None:
        return 0.0
    xs = [x for x in seconds if x is not None]
    require(bool(xs), "no timestamp")
    if empirical or min(xs) == max(xs):
        return sum(x <= t for x in xs) / len(xs)
    return 0.5 * math.erfc(
        (statistics.mean(xs) - t) / (math.sqrt(2) * statistics.stdev(xs))
    )


def targets(data, labels, offset, empirical=False):
    ids, t, _, _, _, _, good = data
    return np.array(
        [
            cdf(None if g else labels[e], (int(frame) + offset) / 20, empirical)
            for e, frame, g in zip(ids, t, good)
        ]
    )


def evaluate(data, labels, z, threshold):
    ids, t, _, _, valid, _, good = data
    scores = torch.sigmoid(z.double()).numpy()
    alarms = z.numpy().astype(float) >= threshold
    for empirical in (False, True):
        future = targets(data, labels, 64, empirical)
        credit = future - targets(data, labels, 0, empirical)
        for support, mask in (
            ("observed", valid),
            ("active", np.ones(len(valid), bool)),
        ):
            first = []
            for e in sorted(set(ids[~good])):
                hit = np.flatnonzero(mask & alarms & (ids == e))
                first.append(float(credit[hit[np.argmin(t[hit])]]) if len(hit) else 0.0)
            yield dict(
                distribution="empirical" if empirical else "gaussian",
                support=support,
                windows=int(mask.sum()),
                failures=len(first),
                successes=len(set(ids[good])),
                false_alarms=len(set(ids[good & alarms & mask])),
                mse=float(np.mean((scores[mask] - future[mask]) ** 2)),
                warning=float(np.mean(first)),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "labels", "output", "five"):
        p.add_argument(key, type=Path)
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    original = {
        r["episode_id"]: r for r in permitted(a.labels) if r["onset"] is not None
    }
    labels = {}
    for r in permitted(a.five):
        e = r["episode_id"]
        old = original[e]
        require(
            e not in labels
            and r["split"] == old["split"]
            and r["video_sha256"] == old["video_sha256"]
            and len(r["seconds"]) == 5
            and r["seconds"][0] == old["onset"],
            e,
        )
        labels[e] = r["seconds"]
    required = {e for e, r in original.items() if a.fit or r["split"] == "val"}
    require(required <= labels.keys(), "incomplete distribution coverage")
    rows = load(a.manifest, a.labels)
    val = arrays([r for r in rows if 140 <= r[0] < 170])
    tags = ["linear", "mlp", "mlp-robust", "mlp-sd"]
    if a.fit:
        train_labels = {
            e: v for e, v in labels.items() if original[e]["split"] == "train"
        }
        cfg = dict(scale_method="trajectory", five_sha256=digest(a.five))
        for seed in (2026, 2027, 2028):
            fit(
                rows,
                val,
                "mlp",
                seed,
                140,
                a,
                (
                    cfg,
                    lambda train: torch.tensor(
                        targets(train, train_labels, 64), dtype=torch.float32
                    ),
                ),
            )
        tags.append("mlp-trajectory")
    report = []
    for tag in tags:
        for seed in (2026, 2027, 2028):
            d = a.output / f"{tag}-140-{seed}"
            best = json.loads((d / "best.json").read_text())
            cfg = best["config"]
            require(
                cfg["manifest_sha256"] == digest(a.manifest)
                and cfg["labels_sha256"] == digest(a.labels),
                "base changed",
            )
            if tag == "mlp-trajectory":
                require(cfg["five_sha256"] == digest(a.five), "labels changed")
            z = torch.from_numpy(np.load(d / "validation.npy"))
            full = metrics(val, z, True)
            require(
                abs(full["pre_ap"] - best["val_pre_ap"]) < 1e-8
                and full["threshold"] == best["val_threshold"],
                "score or threshold mismatch",
            )
            all_valid = (*val[:4], np.ones_like(val[4]), *val[5:])
            active_threshold = metrics(all_valid, z, True)["threshold"]
            active = {
                r["distribution"]: r
                for r in evaluate(val, labels, z, active_threshold)
                if r["support"] == "active"
            }
            for result in evaluate(val, labels, z, full["threshold"]):
                matched = (
                    active[result["distribution"]]
                    if result["support"] == "active"
                    else result
                )
                require(matched["false_alarms"] <= 2, "alarm budget")
                require(
                    result["false_alarms"]
                    == best[
                        "val_"
                        + ("active_" if result["support"] == "active" else "")
                        + "false"
                    ],
                    "alarm mismatch",
                )
                report.append(
                    dict(
                        tag=tag,
                        seed=seed,
                        url=best["url"],
                        pre_ap=full["pre_ap"],
                        active_pre_ap=full["active_pre_ap"],
                        frozen_threshold=full["threshold"],
                        matched_threshold=active_threshold
                        if result["support"] == "active"
                        else full["threshold"],
                        matched_warning=matched["warning"],
                        matched_false_alarms=matched["false_alarms"],
                        **result,
                    )
                )
    with (a.output / ("uncertainty.csv" if a.fit else "uncertainty-frozen.csv")).open(
        "w"
    ) as f:
        w = csv.DictWriter(f, report[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(report)


if __name__ == "__main__":
    main()
