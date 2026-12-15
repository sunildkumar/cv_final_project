"""Fit development-only bottle placement classifiers, then score the fixed test split."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .video.bottle_oracle_cache import (
    FPS, LEADS, SPLIT_SEED, _sha256, git_revision, load_cache, write_json,
)

ARMS = ("current", "oracle", "future")
L2_GRID = (0.01, 0.1, 1.0)
UPDATES = 150
LEARNING_RATE = 0.03
DRAW_COUNT = 2000
BOOTSTRAP_SEED = 2026


def arm_features(x, name, lead_index):
    current, future = x[:, 0, lead_index], x[:, 1, lead_index]
    pair = {"current": (current, current), "oracle": (current, future), "future": (future, future)}
    return np.concatenate(pair[name], axis=1).astype(np.float64)


def bce(y, logits):
    return np.logaddexp(0, logits) - y * logits


def proportions(labels, predictions):
    positive = labels == 1
    negative = ~positive
    return float(predictions[positive].mean()), float((~predictions[negative]).mean())


def average_precision(labels, scores):
    """Noninterpolated average precision, including ties at one threshold."""
    order = np.argsort(-scores, kind="stable")
    y, scores = labels[order], scores[order]
    endpoints = np.r_[np.flatnonzero(np.diff(scores)), len(order) - 1]
    true_positives = np.cumsum(y)[endpoints]
    return float(np.dot(np.diff(np.r_[0, true_positives]), true_positives / (endpoints + 1))
                 / true_positives[-1])


def scores(labels, logits, threshold):
    sensitivity, specificity = proportions(labels, logits >= threshold)
    return {
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "average_precision": average_precision(labels, logits),
        "sensitivity": sensitivity,
        "specificity": specificity,
    }


def validation_threshold(y, logits):
    candidates = np.unique(np.r_[0, logits, np.nextafter(logits.max(), np.inf)])
    return float(max(
        candidates,
        key=lambda t: (sum(proportions(y, logits >= t)), -abs(t), t),
    ))


def train_candidate(x_train, y_train, x_val, y_val, l2, *, updates=UPDATES):
    """Full-batch Adam on weighted logistic risk with explicit validation selection."""
    class_balance = np.where(y_train, 0.5 / y_train.mean(), 0.5 / (1 - y_train.mean()))
    weights = np.zeros(x_train.shape[1] + 1)
    momentum, second = np.zeros_like(weights), np.zeros_like(weights)
    history = []
    best = None
    for step in range(updates + 1):
        train_logits = x_train @ weights[:-1] + weights[-1]
        val_logits = x_val @ weights[:-1] + weights[-1]
        train_bce = float(bce(y_train, train_logits).mean())
        train_objective = float(
            np.mean(class_balance * bce(y_train, train_logits))
            + l2 / 2 * (weights[:-1] @ weights[:-1])
        )
        val_bce = float(bce(y_val, val_logits).mean())
        if not np.isfinite([train_bce, train_objective, val_bce]).all():
            raise ValueError("nonfinite logistic loss")
        history.append({"train_bce": train_bce, "objective": train_objective, "validation_bce": val_bce})
        if best is None or val_bce < history[best[0]]["validation_bce"]:
            best = (step, weights.copy())
        if step == updates:
            break
        residual = (np.exp(-np.logaddexp(0, -train_logits)) - y_train) * class_balance
        gradient = np.r_[x_train.T @ residual / len(x_train) + l2 * weights[:-1], residual.mean()]
        momentum = 0.9 * momentum + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient ** 2
        corrected_first = momentum / (1 - 0.9 ** (step + 1))
        corrected_second = second / (1 - 0.999 ** (step + 1))
        weights -= LEARNING_RATE * corrected_first / (np.sqrt(corrected_second) + 1e-8)
    return best, history


def _tracked_run(mode, stage, variant, config, output):
    if mode == "disabled":
        return nullcontext()
    import wandb

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return wandb.init(
        entity="cv-final-project", project="libero-bottle-oracle", mode=mode,
        name=f"{stage}-vjepa2-libero-goal2-{variant}-seed{SPLIT_SEED}-{stamp}",
        config=config, dir=str(output),
    )


def _data_summary(rows):
    if {r["label"] for r in rows} != {True, False}:
        raise ValueError("metrics require both classes in each split")
    return {
        "attempts": len(rows),
        "scenes": len({r["group_id"] for r in rows}),
        "positive": sum(r["label"] for r in rows),
        "negative": sum(not r["label"] for r in rows),
        "positive_prevalence": sum(r["label"] for r in rows) / len(rows),
    }


def fit(plan, cache, output, mode):
    rows, x, cache_info = load_cache(plan, cache, "development")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    y = np.asarray([r["label"] for r in rows], dtype=np.int8)
    train = np.asarray([r["split"] == "train" for r in rows])
    validation = ~train
    identity = {
        "git_revision": git_revision(),
        "plan_sha256": cache_info["plan_sha256"],
        "cache_revision": cache_info["revision"],
        "development_payload_sha256": cache_info["payload_sha256"],
    }
    train_summary = _data_summary([r for r in rows if r["split"] == "train"])
    validation_summary = _data_summary([r for r in rows if r["split"] == "validation"])
    fit_settings = {
        "split_seed": SPLIT_SEED, "l2_grid": L2_GRID, "updates": UPDATES,
        "learning_rate": LEARNING_RATE, "optimizer": "full-batch Adam beta1=.9 beta2=.999 eps=1e-8",
        "loss": "class-balanced BCE plus L2", "selection": "minimum validation BCE",
        "parameters": 2 * x.shape[-1] + 1,
    }
    arms = []
    for arm in ARMS:
        for li, lead in enumerate(LEADS):
            combined = arm_features(x, arm, li)
            mean = combined[train].mean(axis=0)
            scale = np.maximum(combined[train].std(axis=0), 1e-6)
            normalized = (combined - mean) / scale
            train_x, val_x = normalized[train], normalized[validation]
            rank = int(np.linalg.matrix_rank(train_x))
            config = dict(identity, **fit_settings, arm=arm, lead_frames=lead, train_feature_rank=rank)
            with _tracked_run(mode, "fit", f"{arm}-lead{lead:02d}f", config, output) as run:
                histories, candidates = {}, []
                for l2 in L2_GRID:
                    (step, weights), history = train_candidate(train_x, y[train], val_x, y[validation], l2)
                    candidates.append((history[step]["validation_bce"], -l2, step, weights))
                    histories[l2] = history
                val_bce, neg_l2, step, weights = min(candidates, key=lambda item: item[:3])
                validation_logits = val_x @ weights[:-1] + weights[-1]
                threshold = validation_threshold(y[validation], validation_logits)
                selection = {
                    "arm": arm, "lead_frames": lead, "selected_l2": -neg_l2, "selected_step": step,
                    "threshold_logit": threshold, "validation_bce": val_bce,
                    "validation": scores(y[validation], validation_logits, threshold),
                    "train_feature_rank": rank, "trainable_parameters": len(weights),
                }
                if run is not None:
                    for i in range(UPDATES + 1):
                        run.log({
                            f"l2_{l2:g}/{metric}": val
                            for l2, history in histories.items() for metric, val in history[i].items()
                        }, step=i)
                    for key, value in selection.items():
                        run.summary[key] = value
                    selection["wandb_url"] = run.url
                filename = f"{arm}-lead{lead:02d}f"
                bundle = output / f"{filename}.npz"
                np.savez_compressed(bundle, mean=mean, scale=scale, weights=weights)
                write_json(output / f"{filename}-curves.json", histories)
                arms.append(dict(selection, checkpoint=bundle.name, checkpoint_sha256=_sha256(bundle)))
            print(f"fit {arm} {lead / FPS:.1f}s: L2={-neg_l2:g} step={step} val BA="
                  f"{selection['validation']['balanced_accuracy']:.3f}", flush=True)
    write_json(output / "selection.json", {
        **identity, "fit_settings": fit_settings, "arms": arms,
        "train": train_summary,
        "validation": validation_summary,
    })


def group_bootstrap(labels, group_rows, draws, arm_logits, thresholds):
    """Reuse paired scene draws for all arms and leads."""
    draws_count, groups_count = draws.shape
    if groups_count != len(group_rows):
        raise ValueError("draw shape mismatch")
    curves = np.full((draws_count, *arm_logits.shape[:2], 2), np.nan)
    for i, draw in enumerate(draws):
        members = np.concatenate([group_rows[group] for group in draw])
        y = labels[members]
        if y.min() == y.max():
            continue
        for a, logits_by_lead in enumerate(arm_logits):
            for j, logits in enumerate(logits_by_lead):
                result = scores(y, logits[members], thresholds[a, j])
                curves[i, a, j] = result["balanced_accuracy"], result["average_precision"]
    return curves


def ci(values):
    valid = values[np.isfinite(values)]
    if not len(valid):
        raise ValueError("bootstrap generated no usable samples")
    return np.quantile(valid, (0.025, 0.975)).tolist()


def test(plan, development_cache, test_cache, selection_path, output, mode):
    selection_path, output = Path(selection_path), Path(output)
    selection = json.loads(selection_path.read_text())
    if selection["plan_sha256"] != _sha256(Path(plan)):
        raise ValueError("selection plan mismatch")
    development = json.loads((Path(development_cache) / "cache.json").read_text())
    if (development["role"] != "development" or development["plan_sha256"] != selection["plan_sha256"]
            or development["payload_sha256"] != selection["development_payload_sha256"]):
        raise ValueError("selection development cache mismatch")
    rows, x, test_info = load_cache(plan, test_cache, "test")
    if test_info["revision"] != selection["cache_revision"] or test_info["runtime"] != development["runtime"]:
        raise ValueError("development and test encoders must use identical source and runtime")
    development_clips = {clip for r in development["receipts"] for clip in r["clip_sha256"]}
    if any(clip in development_clips for r in test_info["receipts"] for clip in r["clip_sha256"]):
        raise ValueError("exact decoded clip repeated across the development/test boundary")
    arms = {(row["arm"], row["lead_frames"]): row for row in selection["arms"]}
    if (len(arms) != len(selection["arms"])
            or set(arms) != {(arm, lead) for arm in ARMS for lead in LEADS}):
        raise ValueError("selection does not cover all arms and leads")
    y = np.asarray([r["label"] for r in rows], dtype=np.int8)
    groups = np.asarray([r["group_id"] for r in rows])
    group_order = sorted(set(groups))
    group_rows = [np.flatnonzero(groups == group) for group in group_order]
    logits = np.empty((len(ARMS), len(LEADS), len(rows)))
    thresholds = np.empty(logits.shape[:2])
    absolute = []
    for a, arm in enumerate(ARMS):
        for j, lead in enumerate(LEADS):
            item = arms[arm, lead]
            checkpoint = selection_path.parent / item["checkpoint"]
            if _sha256(checkpoint) != item["checkpoint_sha256"]:
                raise ValueError("checkpoint payload digest mismatch")
            with np.load(checkpoint, allow_pickle=False) as state:
                features = (arm_features(x, arm, j) - state["mean"]) / state["scale"]
                logits[a, j] = features @ state["weights"][:-1] + state["weights"][-1]
            thresholds[a, j] = item["threshold_logit"]
            absolute.append({
                "arm": arm, "lead_frames": lead, "lead_s": lead / FPS,
                **scores(y, logits[a, j], thresholds[a, j]),
            })
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(group_rows), size=(DRAW_COUNT, len(group_rows))
    )
    curves = group_bootstrap(y, group_rows, draws, logits, thresholds)
    current, oracle = ARMS.index("current"), ARMS.index("oracle")
    metrics = ("balanced_accuracy", "average_precision")
    for row in absolute:
        a, j = ARMS.index(row["arm"]), LEADS.index(row["lead_frames"])
        row["ci95"] = {metric: ci(curves[:, a, j, k]) for k, metric in enumerate(metrics)}
    gain = []
    for j, lead in enumerate(LEADS):
        left, right = absolute[current * len(LEADS) + j], absolute[oracle * len(LEADS) + j]
        gain.append({
            "lead_frames": lead, "lead_s": lead / FPS,
            **{metric: {
                "gain": right[metric] - left[metric],
                "ci95": ci(curves[:, oracle, j, k] - curves[:, current, j, k]),
            } for k, metric in enumerate(metrics)},
        })
    output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "git_revision": git_revision(), "plan_sha256": test_info["plan_sha256"],
        "test_payload_sha256": test_info["payload_sha256"],
        "selection_sha256": _sha256(selection_path),
        "test": _data_summary(rows), "absolute": absolute, "oracle_minus_current": gain,
        "bootstrap": {
            "seed": BOOTSTRAP_SEED, "draws": DRAW_COUNT, "groups": group_order,
            "usable": int(np.isfinite(curves[:, 0, 0, 0]).sum()),
        },
    }
    np.savez_compressed(
        output / "predictions-and-bootstrap.npz", labels=y, logits=logits,
        thresholds=thresholds, draws=draws, curves=curves, groups=groups,
        episode_ids=np.asarray([row["episode_id"] for row in rows]),
    )
    with _tracked_run(mode, "test", "oracle-matched", {
        **{
            key: val for key, val in evidence.items()
            if key not in ("absolute", "oracle_minus_current", "bootstrap")
        },
        "split_seed": SPLIT_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": DRAW_COUNT,
    }, output) as run:
        if run is not None:
            for j, lead in enumerate(LEADS):
                run.log({
                    "lead_seconds": lead / FPS,
                    **{f"{row['arm']}/{metric}": row[metric]
                       for row in absolute if row["lead_frames"] == lead for metric in metrics},
                    **{f"gain/{metric}": gain[j][metric]["gain"] for metric in metrics},
                }, step=j)
            evidence["wandb_url"] = run.url
    write_json(output / "results.json", evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "test"):
        command = commands.add_parser(name)
        command.add_argument("plan", type=Path)
        command.add_argument("development_cache", type=Path)
        if name == "test":
            command.add_argument("test_cache", type=Path)
            command.add_argument("selection", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.plan, args.development_cache, args.output, args.wandb)
    else:
        test(args.plan, args.development_cache, args.test_cache, args.selection, args.output, args.wandb)


if __name__ == "__main__":
    main()
