"""Replay validation metrics and paired scene contrasts for H2 and H3."""

import argparse
import json
from pathlib import Path

import numpy as np

from .bottle_horizon_summary import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, _interval, _macro_f1
from .bottle_scale_followups import CONDITIONS, DATA_FILES, SEEDS, replay_scores, verify_epochs
from .bottle_physical import digest
from .stream_tune_data import _verify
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


def _receipt_fields(path):
    pairs = [line.split("=", 1) for line in path.read_text().splitlines()]
    if any(len(pair) != 2 for pair in pairs) or len(dict(pairs)) != len(pairs):
        raise ValueError(f"invalid worker receipt at {path}")
    return dict(pairs)


def _verify_receipt(root, tag, mode, config):
    path = root / "receipts" / f"{tag}-{mode}"
    expected = {
        "source": config["git"], "uuid": config["visible_devices"], "mode": mode,
        **{f"{key}_sha256": config["input_hashes"][key] for key in DATA_FILES},
    }
    if mode == "fit":
        expected["proof"] = config["qualification_sha256"]
    if config["condition"] == "large":
        expected["h2_proof_sha256"] = config["h2_proof_sha256"]
    started = _receipt_fields(path / "start")
    if any(started.get(key) != value for key, value in expected.items()):
        raise ValueError(f"worker receipt identity differs at {path}")
    if _receipt_fields(path / "finish").get("exit") != "0":
        raise ValueError(f"worker did not exit successfully at {path}")
    return {"start_sha256": digest(path / "start"), "finish_sha256": digest(path / "finish")}


def summarize(root, source, *, h2=False):
    reference, release = None, None
    predictions, evidence, training_membership = {}, {}, {}
    training_hashes = {}
    accepted_h2 = None
    conditions = CONDITIONS[:2] if h2 else CONDITIONS
    for condition in conditions:
        for seed in SEEDS:
            tag = f"{condition}-seed{seed}"
            path = root / tag
            config = json.loads((path / "config.json").read_text())
            if (config["condition"], config["seed"], config["qualify"], config["git"]) != (
                condition, seed, False, source,
            ):
                raise ValueError(f"unexpected run config at {path}")
            if release is None:
                release = config["input_hashes"]
            if release != config["input_hashes"]:
                raise ValueError(f"mismatched input release at {path}")
            cohort = "legacy" if condition == "legacy" else "expanded"
            trained_scenes = config["training_scenes"]
            if training_membership.setdefault(cohort, trained_scenes) != trained_scenes:
                raise ValueError(f"training membership differs at {path}")
            training_digest = config["training_rows_sha256"]
            if training_hashes.setdefault(cohort, training_digest) != training_digest:
                raise ValueError(f"training row IDs differ at {path}")
            if condition == "large":
                h2_hash = config["h2_proof_sha256"]
                if accepted_h2 is None:
                    verify_h2_proof(root / "h2-proof.json", h2_hash, config)
                    accepted_h2 = h2_hash
                if h2_hash != accepted_h2:
                    raise ValueError("H3 runs did not use the same H2 proof")
            result = json.loads((path / "results.json").read_text())
            verify_epochs(path, config, result)
            membership, fit_predictions = replay_scores(path, config, result, reference)
            if reference is None:
                reference = membership

            qualification = root / f"{tag}-qualification"
            qualified = json.loads((qualification / "config.json").read_text())
            expected = {**config, "qualify": True}
            del expected["qualification_sha256"]
            if qualified != expected:
                raise ValueError(f"qualification settings differ at {qualification}")
            proof = qualification / "qualified.json"
            _verify(proof, config["qualification_sha256"])
            qualification_result = json.loads(proof.read_text())
            verify_epochs(qualification, qualified, qualification_result)
            replay_scores(qualification, qualified, qualification_result, membership)
            evidence[f"{condition}/{seed}"] = {
                "result": result, "git": config["git"], "gpu": config["gpu"],
                "training_scenes": config["training_scenes"],
                "training_rows_sha256": training_digest,
                "coverage": json.loads((path / "coverage.json").read_text()),
                "qualification_sha256": config["qualification_sha256"],
                "fit_receipt": _verify_receipt(root, tag, "fit", config),
                "qualification_receipt": _verify_receipt(root, tag, "qualify", qualified),
            }
            for arm, decisions in fit_predictions.items():
                predictions.setdefault(f"{condition}/{arm}", {})[str(seed)] = decisions
    legacy_rows = np.load(root / f"legacy-seed{SEEDS[0]}" / "training-rows.npy", allow_pickle=False)
    expanded_rows = np.load(root / f"expanded-seed{SEEDS[0]}" / "training-rows.npy", allow_pickle=False)
    if not np.isin(legacy_rows, expanded_rows).all():
        raise ValueError("legacy training rows are not a subset of expanded training")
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
        if h2 and key.startswith("H3_"):
            continue
        change = sum(series[arm] * coefficient for arm, coefficient in contrast.items())
        intervals[key] = {
            "per_seed": dict(zip(SEEDS, change[:, 0].tolist(), strict=True)),
            "mean": float(change[:, 0].mean()), **_interval(change[:, 1:].mean(0)),
        }
    return {
        "stage": "H2" if h2 else "H2+H3", "source": source, "release": release,
        "validation_membership_sha256": config["validation_membership_sha256"],
        "training_rows_sha256": training_hashes, "cohorts": cohort_metrics, "paired_macro_f1": intervals,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "level": 0.95},
        "runs": evidence,
    }


def verify_h2_proof(path, sha256, config):
    """Replay all six H2 archives and require the same release and expanded cohort."""
    _verify(path, sha256)
    recorded = json.loads(path.read_text())
    if (
        recorded["stage"] != "H2" or recorded["source"] != config["git"]
        or recorded["release"] != config["input_hashes"]
        or recorded["training_rows_sha256"]["expanded"] != config["training_rows_sha256"]
        or recorded["validation_membership_sha256"] != config["validation_membership_sha256"]
    ):
        raise ValueError("H2 proof does not match H3 source, release and membership")
    if recorded != json.loads(json.dumps(summarize(path.parent, config["git"], h2=True))):
        raise ValueError("H2 proof differs from replay of the completed H2 fits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", required=True, help="Expected immutable fit source revision")
    parser.add_argument("--h2", action="store_true", help="Replay H2 only and produce the proof for H3")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.source, h2=args.h2), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
