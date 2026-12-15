"""Replay validation metrics and paired scene contrasts for H2 and H3."""

import argparse
import json
from pathlib import Path

import numpy as np

from .bottle_horizon_summary import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, _interval, _macro_f1
from .bottle_scale_followups import ARMS, CONDITIONS, MEMBERSHIP, SEEDS
from .bottle_stream import Target, stream_classification_metrics

CONTRASTS = {
    "H2_expanded_minus_legacy_duplicate": {"expanded/duplicate": 1, "legacy/duplicate": -1},
    "H2_expanded_minus_legacy_forecast": {"expanded/forecast": 1, "legacy/forecast": -1},
    "H2_expanded_minus_legacy_oracle": {"expanded/oracle": 1, "legacy/oracle": -1},
    "H2_legacy_forecast_minus_duplicate": {"legacy/forecast": 1, "legacy/duplicate": -1},
    "H2_expanded_forecast_minus_duplicate": {"expanded/forecast": 1, "expanded/duplicate": -1},
    "H3_large_forecast_minus_reference": {"large/forecast": 1, "expanded/forecast": -1},
    "H3_large_forecast_minus_duplicate": {"large/forecast": 1, "large/duplicate": -1},
    "H3_large_forecast_minus_direct": {"large/forecast": 1, "large/direct": -1},
    "H3_change_in_forecast_gain": {
        "large/forecast": 1, "large/duplicate": -1, "expanded/forecast": -1, "expanded/duplicate": 1,
    },
}


def _metric_series(target, scene, predictions):
    scenes, ids = np.unique(scene, return_inverse=True)
    multiplicities = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(scenes), np.full(len(scenes), 1 / len(scenes)), size=BOOTSTRAP_DRAWS,
    )
    weights = np.vstack((np.ones(len(scenes), dtype=np.int64), multiplicities))
    by_arm = {}
    for arm, fits in predictions.items():
        scores = []
        for decisions in fits.values():
            confusion = np.zeros((len(scenes), len(Target), len(Target)), dtype=np.int64)
            np.add.at(confusion, (ids, target, decisions), 1)
            scores.append(_macro_f1(np.einsum("bs,stp->btp", weights, confusion)))
        by_arm[arm] = np.stack(scores)
    return by_arm


def summarize(root):
    reference, release = None, None
    predictions, evidence, training_membership = {}, {}, {}
    for condition in CONDITIONS:
        for seed in SEEDS:
            path = root / f"{condition}-seed{seed}"
            config = json.loads((path / "config.json").read_text())
            if (config["condition"], config["seed"], config["qualify"]) != (condition, seed, False):
                raise ValueError(f"unexpected run config at {path}")
            if release is None:
                release = config["input_hashes"]
            if release != config["input_hashes"]:
                raise ValueError(f"mismatched input release at {path}")
            cohort = "legacy" if condition == "legacy" else "expanded"
            trained_scenes = config["training_scenes"]
            if training_membership.setdefault(cohort, trained_scenes) != trained_scenes:
                raise ValueError(f"training membership differs at {path}")
            result = json.loads((path / "results.json").read_text())
            evidence[f"{condition}/{seed}"] = {
                "result": result, "git": config["git"], "gpu": config["gpu"],
                "training_scenes": config["training_scenes"],
            }
            with np.load(path / "validation.npz", allow_pickle=False) as archive:
                membership = {key: archive[key] for key in MEMBERSHIP}
                if reference is None:
                    reference = membership
                if any(not np.array_equal(reference[key], membership[key]) for key in MEMBERSHIP):
                    raise ValueError(f"validation row alignment differs at {path}")
                n = len(membership["row"])
                if len(np.unique(membership["row"])) != n or any(x.shape != (n,) for x in membership.values()):
                    raise ValueError(f"invalid validation membership at {path}")
                for arm in ARMS[condition]:
                    values = archive[arm]
                    if (
                        values.shape != (n, len(Target)) or not np.isfinite(values).all()
                        or np.any((values < 0) | (values > 1))
                        or not np.allclose(values.sum(1), 1, atol=1e-6, rtol=0)
                    ):
                        raise ValueError(f"invalid {arm} probabilities at {path}")
                    decisions = values.argmax(axis=1)
                    metrics = stream_classification_metrics(membership["target"], decisions)
                    np.testing.assert_allclose(metrics["macro_f1"], result[arm]["validation"]["macro_f1"], atol=1e-12, rtol=0)
                    predictions.setdefault(f"{condition}/{arm}", {})[str(seed)] = decisions
    if not set(training_membership["legacy"]).issubset(training_membership["expanded"]):
        raise ValueError("legacy training membership is not a subset of expanded training")
    target = reference["target"]
    cohorts = {
        "all": np.ones(len(target), dtype=bool),
        "legacy": reference["legacy"],
        "added": ~reference["legacy"],
    }
    cohort_metrics = {}
    for subset, included in cohorts.items():
        scores = {}
        for arm, fits in predictions.items():
            per_seed = {seed: stream_classification_metrics(target[included], decided[included])
                        for seed, decided in fits.items()}
            points = [value["macro_f1"] for value in per_seed.values()]
            scores[arm] = {
                "per_seed": per_seed, "mean_f1": float(np.mean(points)),
                "sample_sd_f1": float(np.std(points, ddof=1)),
            }
        cohort_metrics[subset] = {
            "windows": int(included.sum()), "scenes": int(np.unique(reference["scene"][included]).size),
            "class_counts": np.bincount(target[included], minlength=len(Target)).tolist(), "scores": scores,
        }
    series = _metric_series(target, reference["scene"], predictions)
    intervals = {}
    for key, contrast in CONTRASTS.items():
        change = sum(series[arm] * coefficient for arm, coefficient in contrast.items())
        intervals[key] = {
            "per_seed": dict(zip(SEEDS, change[:, 0].tolist(), strict=True)),
            "mean": float(change[:, 0].mean()), **_interval(change[:, 1:].mean(0)),
        }
    return {
        "release": release, "cohorts": cohort_metrics, "paired_macro_f1": intervals,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "level": 0.95},
        "runs": evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
