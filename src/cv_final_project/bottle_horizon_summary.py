"""Paired scene bootstrap for fixed horizon-ablation probabilities."""

import json
from pathlib import Path

import numpy as np

from .bottle_horizons import HORIZONS, SEEDS
from .bottle_stream import Target, stream_classification_metrics

ARMS = ("current", "oracle", "forecast")
SUBTYPES = ("unrecovered_miss", "tip", "off_target_drop", "unstable_placement")
MEMBERSHIP = ("row", "current_row", "future", "end", "episode", "scene", "target",
              "first_terminal", "terminal_frame")
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 2026


def _macro_f1(confusion):
    denominator = confusion.sum(-1) + confusion.sum(-2)
    correct = confusion.diagonal(axis1=-2, axis2=-1)
    return (2 * correct / np.maximum(1, denominator)).mean(-1)


def _interval(samples):
    finite = samples[np.isfinite(samples)]
    return {
        "ci95": np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None,
        "defined_draws": int(len(finite)),
    }


def _validate(membership, probabilities):
    count = len(membership["row"])
    if not count or any(membership[key].shape != (count,) for key in MEMBERSHIP):
        raise ValueError("invalid validation membership")
    if len(np.unique(membership["row"])) != count:
        raise ValueError("duplicate validation label row")
    if not np.isin(membership["target"], tuple(Target)).all():
        raise ValueError("invalid validation target")
    failures = membership["target"] == Target.FAIL
    if not np.isin(membership["first_terminal"][failures], SUBTYPES).all():
        raise ValueError("invalid first terminal failure subtype")
    for arm in ARMS:
        values = probabilities[arm]
        if (
            values.shape != (count, len(Target)) or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()
            or not np.allclose(values.sum(1), 1, rtol=0, atol=1e-6)
        ):
            raise ValueError(f"invalid {arm} probabilities")


def summarize_predictions(membership, seed_probabilities, *, draws=BOOTSTRAP_DRAWS):
    """Average equally over seeds after scoring the same sampled scenes."""
    if not seed_probabilities or draws < 1:
        raise ValueError("scene bootstrap requires at least one fit and one draw")
    for probabilities in seed_probabilities.values():
        _validate(membership, probabilities)
    target = membership["target"]
    scenes, scene_ids = np.unique(membership["scene"], return_inverse=True)
    sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(scenes), size=(draws, len(scenes)),
    )
    methods, bootstraps = {}, {}
    predictions = {
        arm: {seed: values[arm].argmax(1) for seed, values in seed_probabilities.items()}
        for arm in ARMS
    }
    for arm, fitted in predictions.items():
        per_seed = {}
        resamples = []
        for seed, pred in fitted.items():
            confusion = np.zeros((len(scenes), len(Target), len(Target)), dtype=np.int64)
            np.add.at(confusion, (scene_ids, target, pred), 1)
            per_seed[str(seed)] = stream_classification_metrics(target, pred)
            resamples.append(_macro_f1(confusion[sampled].sum(1)))
        values = [metrics["macro_f1"] for metrics in per_seed.values()]
        bootstraps[arm] = np.asarray(resamples).mean(0)
        methods[arm] = {
            "per_seed": per_seed,
            "mean_macro_f1": float(np.mean(values)),
            "sample_sd_macro_f1": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            **_interval(bootstraps[arm]),
        }
    contrasts = (("oracle", "current"), ("forecast", "current"), ("forecast", "oracle"))
    comparisons = {
        f"{first}_minus_{second}": {
            "mean": methods[first]["mean_macro_f1"] - methods[second]["mean_macro_f1"],
            **_interval(bootstraps[first] - bootstraps[second]),
        }
        for first, second in contrasts
    }

    subtypes = {}
    for subtype in SUBTYPES:
        selected = (target == Target.FAIL) & (membership["first_terminal"] == subtype)
        support = np.bincount(scene_ids[selected], minlength=len(scenes))
        sampled_support = support[sampled].sum(1)
        recall, resampled_recall = {}, {}
        for arm, fitted in predictions.items():
            detections = {
                str(seed): np.bincount(scene_ids[selected & (pred == Target.FAIL)], minlength=len(scenes))
                for seed, pred in fitted.items()
            }
            mean_hits = np.mean(list(detections.values()), axis=0)
            resamples = np.full(draws, np.nan)
            np.divide(mean_hits[sampled].sum(1), sampled_support, out=resamples, where=sampled_support > 0)
            resampled_recall[arm] = resamples
            recall[arm] = {
                "detected_by_seed": {seed: int(hits.sum()) for seed, hits in detections.items()},
                "mean_recall": float(mean_hits.sum() / support.sum()) if support.any() else None,
                **_interval(resamples),
            }
        subtypes[subtype] = {
            "windows": int(support.sum()),
            "episodes": int(np.unique(membership["episode"][selected]).size),
            "scenes": int(np.count_nonzero(support)),
            "recall": recall,
            "paired_changes": {
                f"{first}_minus_{second}": {
                    "mean": recall[first]["mean_recall"] - recall[second]["mean_recall"]
                    if support.any() else None,
                    **_interval(resampled_recall[first] - resampled_recall[second]),
                }
                for first, second in contrasts
            },
        }
    return {
        "windows": len(target), "scenes": len(scenes),
        "class_counts": np.bincount(target, minlength=len(Target)).tolist(),
        "methods": methods, "paired_macro_f1": comparisons, "failure_subtypes": subtypes,
    }


def summarize(root: Path):
    results = {}
    for horizon in HORIZONS:
        reference, coverage = None, None
        fits, evidence = {}, {}
        for seed in SEEDS:
            path = root / f"h{horizon}-seed{seed}"
            config = json.loads((path / "config.json").read_text())
            if (config["horizon_frames"], config["seed"]) != (horizon, seed):
                raise ValueError(f"run settings differ from directory name for {path}")
            with np.load(path / "validation.npz") as data:
                membership = {key: data[key] for key in MEMBERSHIP}
                fits[seed] = {arm: data[arm] for arm in ARMS}
            this_coverage = json.loads((path / "coverage.json").read_text())
            if reference is None:
                reference, coverage = membership, this_coverage
            if this_coverage != coverage or any(
                not np.array_equal(reference[key], membership[key]) for key in MEMBERSHIP
            ):
                raise ValueError(f"mismatched paired membership at {path}")
            run = json.loads((path / "results.json").read_text())
            evidence[str(seed)] = {
                "url": run["url"], "git": config["git"], "gpu": config["gpu"],
                "copy_mse": run["copy_mse"], "predictor": run["predictor"]["metrics"],
                "two_second_replay": run.get("two_second_replay"),
            }
            for arm in ARMS:
                f1 = stream_classification_metrics(membership["target"], fits[seed][arm].argmax(1))["macro_f1"]
                np.testing.assert_allclose(f1, run[arm]["validation"]["macro_f1"], atol=1e-12, rtol=0)
        results[str(horizon)] = dict(summarize_predictions(reference, fits), coverage=coverage, evidence=evidence)
    return {
        "seeds": list(SEEDS),
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "level": 0.95},
        "horizons": results,
    }
