"""Summarize paired validation results of the three bottle-stream replication seeds."""

import argparse
import json
from pathlib import Path

import numpy as np


SEEDS = (2026, 2027, 2028)
VALIDATION_WINDOWS = 1429
MEMBERSHIP = ("row", "scene", "target")
CLASS_ORDER = ("continue", "fail", "complete")
FAIL = CLASS_ORDER.index("fail")
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 2026


def _macro_f1(confusion):
    support = confusion.sum(axis=-1)
    predicted = confusion.sum(axis=-2)
    correct = confusion.diagonal(axis1=-2, axis2=-1)
    return (2 * correct / np.maximum(1, support + predicted)).mean(axis=-1)


def _scores(confusion):
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = confusion.diagonal()
    recall = correct / np.maximum(1, support)
    precision = correct / np.maximum(1, predicted)
    return {
        "macro_f1": float(_macro_f1(confusion)),
        "failure_recall": float(recall[FAIL]),
        "failure_precision": float(precision[FAIL]),
        "balanced_accuracy": float(recall[support > 0].mean()),
    }


def _load_validation(directory):
    with np.load(directory / "validation.npz", allow_pickle=False) as payload:
        arrays = {key: payload[key] for key in (*MEMBERSHIP, "fresh")}
    for key, values in arrays.items():
        if values.shape != (VALIDATION_WINDOWS,):
            raise ValueError(f"{directory}: {key} must contain {VALIDATION_WINDOWS} windows")
    row = arrays["row"]
    if row.dtype.kind not in "iu" or (row < 0).any() or len(np.unique(row)) != len(row):
        raise ValueError(f"{directory}: row must contain unique nonnegative integer indices")
    scene = arrays["scene"]
    if scene.dtype.kind not in "iuUS":
        raise ValueError(f"{directory}: scene must contain integer or text identifiers")
    for key in ("target", "fresh"):
        values = arrays[key]
        if values.dtype.kind not in "iu" or (values < 0).any() or (values >= len(CLASS_ORDER)).any():
            raise ValueError(f"{directory}: {key} must contain valid integer classes")
    return arrays


def _verify_scores(directory, observed):
    validation = json.loads((directory / "results.json").read_text())["fresh"]["validation"]
    if "class_order" in validation and tuple(validation["class_order"]) != CLASS_ORDER:
        raise ValueError(f"{directory}: logged class order does not match expected order")
    logged = {
        "macro_f1": validation["macro_f1"],
        "failure_recall": validation["recall"][FAIL],
        "failure_precision": validation["precision"][FAIL],
        "balanced_accuracy": validation["balanced_accuracy"],
    }
    for metric, recomputed in observed.items():
        if not np.isclose(recomputed, logged[metric], rtol=0, atol=1e-12):
            raise ValueError(
                f"{directory}: {metric} mismatch (logged {logged[metric]}, recomputed {recomputed})"
            )


def summarize(root, *, contrasts=(("transformer", "direct"), ("transformer", "current"))):
    method_names = tuple(dict.fromkeys(method for contrast in contrasts for method in contrast))
    reference = _load_validation(root / f"{method_names[0]}-{SEEDS[0]}")
    scenes, scene_indices = np.unique(reference["scene"], return_inverse=True)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(scenes), size=(BOOTSTRAP_DRAWS, len(scenes)),
    )
    methods = {}
    bootstrap_scores = {}
    for method in method_names:
        per_seed = {}
        resampled = []
        for seed in SEEDS:
            directory = root / f"{method}-{seed}"
            run = reference if (method, seed) == (method_names[0], SEEDS[0]) else _load_validation(directory)
            for key in MEMBERSHIP:
                if not np.array_equal(run[key], reference[key]):
                    raise ValueError(f"{directory}: paired validation membership mismatch in {key}")
            confusion = np.zeros((len(scenes), len(CLASS_ORDER), len(CLASS_ORDER)), dtype=np.int64)
            np.add.at(confusion, (scene_indices, run["target"], run["fresh"]), 1)
            scores = _scores(confusion.sum(axis=0))
            _verify_scores(directory, scores)
            per_seed[str(seed)] = scores
            resampled.append(_macro_f1(confusion[draws].sum(axis=1)))

        metric_values = {
            metric: [per_seed[str(seed)][metric] for seed in SEEDS]
            for metric in per_seed[str(SEEDS[0])]
        }
        methods[method] = {
            "per_seed": per_seed,
            "mean": {metric: float(np.mean(values)) for metric, values in metric_values.items()},
            "sample_sd": {metric: float(np.std(values, ddof=1)) for metric, values in metric_values.items()},
        }
        bootstrap_scores[method] = np.stack(resampled)

    comparisons = {}
    for treatment, control in contrasts:
        treatment_scores = methods[treatment]["per_seed"]
        changes = {
            str(seed): treatment_scores[str(seed)]["macro_f1"]
            - methods[control]["per_seed"][str(seed)]["macro_f1"]
            for seed in SEEDS
        }
        # The same scene draw applies to every arm and seed before averaging seed differences.
        bootstrap_changes = (bootstrap_scores[treatment] - bootstrap_scores[control]).mean(axis=0)
        comparisons[f"{treatment}_vs_{control}"] = {
            "per_seed": changes,
            "mean": float(np.mean(list(changes.values()))),
            "sample_sd": float(np.std(list(changes.values()), ddof=1)),
            "ci95": np.percentile(bootstrap_changes, [2.5, 97.5]).tolist(),
        }

    return {
        "seeds": list(SEEDS),
        "validation_windows": VALIDATION_WINDOWS,
        "validation_scenes": len(scenes),
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "confidence_level": 0.95},
        "methods": methods,
        "paired_macro_f1_changes": comparisons,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Directory containing method-seed outputs")
    cli.add_argument(
        "--contrast", nargs=2, metavar=("TREATMENT", "CONTROL"), action="append",
        help="Paired method names. May be specified multiple times.",
    )
    args = cli.parse_args()
    try:
        summary = summarize(args.root, contrasts=args.contrast) if args.contrast else summarize(args.root)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        cli.error(str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
