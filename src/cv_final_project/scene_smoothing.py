"""Matched training-only onset smoothing and frozen validation sensitivity."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .scene_curves import arrays, digest, fit, load, metrics, permitted, require


def scales(delta):
    d = np.asarray(delta, dtype=float)
    result = dict(
        robust=np.median(abs(d)) / (0.67448975 * np.sqrt(2)),
        sd=d.std(ddof=1) / np.sqrt(2),
    )
    require(all(np.isfinite(v) and v > 0 for v in result.values()), "bad scales")
    return result


def targets(data, times, sigma):
    ids, t, _, y, _, _, good = data
    onset = np.array([np.inf if g else times[e] for e, g in zip(ids, good)])
    require(np.array_equal(t + 64 >= onset, y), "hard target disagreement")
    return torch.special.ndtr(torch.from_numpy((t + 64 - onset) / (20 * sigma))).float()


def rescore(data, z, times):
    ids, t, x, _, valid, _, good = data
    keep = np.array([g or times.get(e) is not None for e, g in zip(ids, good)])
    onset = np.array([np.inf if g else times[e] for e, g in zip(ids[keep], good[keep])])
    return metrics(
        (
            ids[keep],
            t[keep],
            x[keep],
            t[keep] + 64 >= onset,
            valid[keep],
            t[keep] < onset,
            good[keep],
        ),
        z[keep],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "labels", "output", "pairs", "repeat"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    ann = {r["episode_id"]: r for r in permitted(a.labels)}
    pairs = list(map(json.loads, a.pairs.read_text().splitlines()))
    require(
        len(pairs) == 40
        and len({ann[r["episode_id"]]["scene_id"] for r in pairs}) == 40,
        "pair count",
    )
    for r in pairs:
        old = ann[r["episode_id"]]
        require(
            old["split"] == "train"
            and old["onset"] == r["original"]
            and old["video_sha256"] == r["video_sha256"],
            "pair mismatch",
        )
    sigmas = scales([r["repeat"] - r["original"] for r in pairs])
    print(sigmas, flush=True)
    rows = load(a.manifest, a.labels)
    val = arrays([r for r in rows if 140 <= r[0] < 170])
    times = {e: r["onset_frame"] for e, r in ann.items() if r["split"] == "train"}
    for seed in (2026, 2027, 2028):
        for method, sigma in sigmas.items():
            cfg = dict(
                scale_method=method,
                sigma_seconds=float(sigma),
                pairs_sha256=digest(a.pairs),
            )
            fit(
                rows,
                val,
                "mlp",
                seed,
                140,
                a,
                (cfg, lambda train: targets(train, times, sigma)),
            )
    repeat = {}
    for r in permitted(a.repeat):
        e = r["episode_id"]
        require(
            r["split"] == ann[e]["split"] == "val"
            and ann[e]["video_sha256"] == r["video_sha256"],
            e,
        )
        repeat[e] = r["onset_frame"]
    common = {e: v for e, v in repeat.items() if v is not None}
    require(len(repeat) == 101 and len(common) == 97, "validation repeat coverage")
    original = {e: ann[e]["onset_frame"] for e in common}
    report = []
    for tag in ("mlp", "mlp-robust", "mlp-sd"):
        for seed in (2026, 2027, 2028):
            d = a.output / f"{tag}-140-{seed}"
            best = json.loads((d / "best.json").read_text())
            cfg = best["config"]
            require(
                cfg["manifest_sha256"] == digest(a.manifest)
                and cfg["labels_sha256"] == digest(a.labels),
                "base changed",
            )
            z = torch.from_numpy(np.load(d / "validation.npy"))
            full = metrics(val, z)
            require(abs(full["pre_ap"] - best["val_pre_ap"]) < 1e-8, "score mismatch")
            report.append(
                dict(
                    tag=tag,
                    seed=seed,
                    url=best["url"],
                    full=full,
                    original=rescore(val, z, original),
                    repeat=rescore(val, z, common),
                    repeat_sha256=digest(a.repeat),
                )
            )
    (a.output / "smoothing.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
