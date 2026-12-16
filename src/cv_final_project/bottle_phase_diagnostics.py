"""Analyze a fixed two-second bottle cohort and its archived audit models."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_horizon_summary import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, SUBTYPES, _interval
from .bottle_horizons import EVENTS_SHA256, SEEDS, annotate_rows
from .bottle_physical import AUDIT_GIT, digest, read_json
from .bottle_stream import Target
from .bottle_stream_labels import build_labels
from .stream_tune import make_model, predict, save_json
from .stream_tune_data import (
    LABELS_SHA256, POOLED_INDEX_SHA256, _verify, load_data,
)

HORIZON = 40
CLOCK_BIN = 20
PSEUDOCOUNT = 30
METRICS = ("macro_f1", "balanced_accuracy", "failure_precision", "failure_recall")
CLASS_COUNTS = ([19985, 8766, 4292], [849, 352, 228])


def clock_fit(end, y):
    """Estimate the categorical distribution from training counts alone."""
    bins = np.unique(end // CLOCK_BIN)
    counts = np.zeros((len(bins), len(Target)), dtype=np.int64)
    np.add.at(counts, (np.searchsorted(bins, end // CLOCK_BIN), y), 1)
    total = counts.sum(0)
    if np.any(total == 0):
        raise ValueError("clock fit requires every training class")
    return bins, counts, total


def clock_predict(fit, end):
    bins, counts, total = fit
    index = np.searchsorted(bins, end // CLOCK_BIN).clip(max=len(bins) - 1)
    seen = bins[index] == end // CLOCK_BIN
    selected = np.where(seen[:, None], counts[index], 0)
    prior = total / total.sum()
    probabilities = (selected + PSEUDOCOUNT * prior) / (selected.sum(1, keepdims=True) + PSEUDOCOUNT)
    # Multiply by the common denominator to compare count/prior ratios exactly.
    score = selected * np.array([total[1] * total[2], total[0] * total[2], total[0] * total[1]])
    order = np.argsort(-total, kind="stable")
    decisions = order[score[:, order].argmax(1)]
    return probabilities, decisions, seen


def support(meta, selected):
    return {
        "windows": int(selected.sum()),
        "episodes": int(len(np.unique(meta["episode"][selected]))),
        "scenes": int(len(np.unique(meta["scene"][selected]))),
    }


def window_means(selected, values, scene, draws):
    n = draws.shape[1]
    counts = np.bincount(scene[selected], minlength=n)
    count = counts[draws].sum(1)
    sums = np.stack([np.bincount(scene[selected], weights=row[selected], minlength=n) for row in values])
    sampled_sums = sums[:, draws].sum(2)
    samples = np.divide(sampled_sums, count, out=np.full(sampled_sums.shape, np.nan), where=count > 0)
    points = sums.sum(1) / selected.sum() if selected.any() else np.full(len(values), np.nan)
    return points, samples


def estimates(points, samples, names):
    return {name: {"mean": float(point) if np.isfinite(point) else None, **_interval(draws)}
            for name, point, draws in zip(names, points, samples, strict=True)}


def reconstruction(meta, mlp, persistence, scene, draws):
    valid = np.isin(meta["target"], [Target.FAIL, Target.COMPLETE])
    lead = meta["terminal_frame"] - meta["end"]
    if np.any(valid & ((lead < 1) | (lead > HORIZON))):
        raise ValueError("event row has invalid preterminal lead time")
    lead_bin = (lead - 1) // 10
    elapsed_bin = meta["end"] // HORIZON
    names = ("mlp", "persistence", "mlp_minus_persistence")
    values = np.stack([mlp.mean(0), persistence, mlp.mean(0) - persistence])

    def group(selected):
        return dict(support(meta, selected),
                    **estimates(*window_means(selected, values, scene, draws), names),
                    mlp_by_seed=mlp[:, selected].mean(1).tolist() if selected.any() else None)

    matched = {}
    for mode, keys in (("lead", lead_bin[:, None]), ("lead_elapsed", np.column_stack((lead_bin, elapsed_bin)))):
        minimum = (1, 1) if mode == "lead" else (5, 2)
        cells = []
        retained = np.zeros_like(valid)
        points, samples, weights = [], [], []
        for key in np.unique(keys[valid], axis=0):
            cell = valid & (keys == key).all(1)
            fail = cell & (meta["target"] == Target.FAIL)
            complete = cell & (meta["target"] == Target.COMPLETE)
            fail_group, complete_group = group(fail), group(complete)
            included = all(row["windows"] >= minimum[0] and row["scenes"] >= minimum[1]
                           for row in (fail_group, complete_group))
            cells.append(dict(bin=key.tolist(), included=included, fail=fail_group, complete=complete_group))
            if included:
                fail_point, fail_samples = window_means(fail, values, scene, draws)
                complete_point, complete_samples = window_means(complete, values, scene, draws)
                retained |= cell
                weights.append(int(cell.sum()))
                points.append(fail_point - complete_point)
                samples.append(fail_samples - complete_samples)
        contrast = estimates(np.average(points, axis=0, weights=weights),
                             np.average(samples, axis=0, weights=weights), names) if weights else None
        matched[mode] = dict(cells=cells, contrast=contrast,
                             retained={target.name.lower(): support(meta, retained & (meta["target"] == target))
                                       for target in (Target.FAIL, Target.COMPLETE)})
    return dict(
        matched=matched,
        by_class={target.name.lower(): group(meta["target"] == target) for target in Target},
        subtypes={subtype: group((meta["target"] == Target.FAIL) & (meta["first_terminal"] == subtype))
                  for subtype in SUBTYPES},
    )


def classifier_scores(confusion):
    true = confusion.sum(-1)
    predicted = confusion.sum(-2)
    correct = confusion.diagonal(axis1=-2, axis2=-1)
    f1 = (2 * correct / np.maximum(1, true + predicted)).mean(-1)
    recall = np.divide(correct, true, out=np.full_like(true, np.nan, dtype=float), where=true > 0)
    precision_fail = correct[..., Target.FAIL] / np.maximum(predicted[..., Target.FAIL], 1)
    return np.stack((f1, recall.mean(-1), precision_fail, recall[..., Target.FAIL]))


def classification(y, predictions, scene, draws):
    result, boot, points = {}, {}, {}
    for arm, matrix in predictions.items():
        seed_scores, seed_samples, confusion = [], [], []
        for decisions in matrix:
            counts = np.zeros((draws.shape[1], len(Target), len(Target)), dtype=np.int64)
            np.add.at(counts, (scene, y, decisions), 1)
            total = counts.sum(0)
            confusion.append(total.tolist())
            seed_scores.append(classifier_scores(total))
            seed_samples.append(classifier_scores(counts[draws].sum(1)))
        points[arm] = np.mean(seed_scores, axis=0)
        boot[arm] = np.mean(seed_samples, axis=0)
        result[arm] = dict(metrics=estimates(points[arm], boot[arm], METRICS),
                           per_fit=[dict(zip(METRICS, values.tolist(), strict=True)) for values in seed_scores],
                           confusion=confusion)
    for a, b in (("elapsed", "constant"), ("current", "elapsed")):
        result[f"{a}_minus_{b}"] = estimates(points[a] - points[b], boot[a] - boot[b], METRICS)
    return result


def read_cohort(pilot, pooled, events_path):
    raw = load_data(pilot, pooled, torch.device("cpu"), spatial=False)
    _verify(events_path, EVENTS_SHA256)
    index = read_json(pooled / "index.json")
    events = read_json(events_path)
    arrays, _ = build_labels(events, index, horizon_frames=HORIZON)
    with np.load(pilot / "labels.npz", allow_pickle=False) as archived:
        if set(arrays) != set(archived.files):
            raise ValueError("event rebuild and archived label fields differ")
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], archived[key], err_msg=f"rebuilt {key}")
    train = raw["train"].numpy()
    meta = annotate_rows(arrays, events, index, raw["row"].numpy())
    meta["train"] = train
    meta["episode_id"] = np.array([index["episodes"][row]["episode_id"] for row in meta["episode"]])
    for mask, expected in zip((train, ~train), CLASS_COUNTS, strict=True):
        np.testing.assert_array_equal(np.bincount(meta["target"][mask]), expected)
    return raw, meta, index["representations"]["global"]["sha256"]


def verify_audit_config(folder, method):
    config = read_json(folder / "config.json")
    expected = (AUDIT_GIT, method, LABELS_SHA256, POOLED_INDEX_SHA256, HORIZON)
    if tuple(config[key] for key in ("git", "method", "labels", "pooled", "horizon")) != expected:
        raise ValueError(f"incompatible fit audit for {method}")


def archived_current_and_replay(audit, raw, val):
    mlp_folder, current_folder = (audit / f"{method}-build" for method in ("mlp", "current"))
    verify_audit_config(mlp_folder, "mlp")
    verify_audit_config(current_folder, "current")
    norm_path = mlp_folder / "norm.pt"
    norm = torch.load(norm_path, map_location="cpu", weights_only=True)
    mask = ~raw["train"]
    x, target = [(raw[key][mask] - norm["mean"]) / norm["scale"] for key in ("x", "future")]
    copy = (x - target).square().mean(1).numpy()
    use = torch.ones(len(x), dtype=torch.bool, device=x.device)
    mlp, current = [], []
    evidence = {"norm_sha256": digest(norm_path), "seeds": {}}
    for seed in SEEDS:
        tag = f"s{seed}"
        for folder in (mlp_folder, current_folder):
            archive = folder / f"{tag}.npz"
            with np.load(archive, allow_pickle=False) as rows:
                for actual, archived in (("row", "row"), ("scene", "scene"), ("target", "y")):
                    np.testing.assert_array_equal(val[actual], rows[archived], err_msg=str(archive))
                if folder == current_folder:
                    current.append(rows["standard"])
        checkpoint_path = mlp_folder / f"{tag}-pred.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (checkpoint["cfg"]["seed"], checkpoint["tag"], checkpoint["epoch"]) != (seed, f"{tag}-pred", 15):
            raise ValueError(f"unexpected predictor checkpoint {checkpoint_path}")
        model = make_model("mlp", checkpoint["cfg"], x.device)
        model.load_state_dict(checkpoint["state"])
        model.eval().requires_grad_(False)
        predicted = predict(model, {"x": x, "grid": None}, use)
        error = (predicted - target).square().mean(1).numpy()
        mlp.append(error)
        reference = read_json(mlp_folder / f"{tag}.json")
        np.testing.assert_allclose([error.mean(), copy.mean()],
                                   [reference["forecast"]["mse"], reference["copy_mse"]],
                                   rtol=1e-5, atol=1e-6)
        current_reference = read_json(current_folder / f"{tag}.json")["standard"]["validation"]["macro_f1"]
        confusion = np.zeros((len(Target), len(Target)), dtype=np.int64)
        probabilities = current[-1]
        if (probabilities.shape != (len(x), len(Target)) or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1, atol=1e-6, rtol=0)):
            raise ValueError(f"invalid current probabilities for seed {seed}")
        np.add.at(confusion, (val["target"], probabilities.argmax(-1)), 1)
        np.testing.assert_allclose(classifier_scores(confusion)[0], current_reference, rtol=0, atol=1e-12)
        evidence["seeds"][str(seed)] = dict(
            model_sha256=digest(checkpoint_path), config=checkpoint["cfg"], epoch=checkpoint["epoch"],
            current_predictions_sha256=digest(current_folder / f"{tag}.npz"),
            mlp_predictions_sha256=digest(mlp_folder / f"{tag}.npz"),
            replay_mse=float(error.mean()), archive_mse=reference["forecast"]["mse"],
            archive_copy_mse=reference["copy_mse"],
        )
    return np.stack(current), np.stack(mlp), copy, evidence


def run(args):
    import wandb

    torch.set_float32_matmul_precision("highest")
    raw, metadata, global_digest = read_cohort(args.pilot, args.pooled, args.events)
    train = metadata["train"]
    val = {k: v[~train] for k, v in metadata.items()}
    current, mlp, copy, audit = archived_current_and_replay(args.audit, raw, val)
    y = metadata["target"]
    end = metadata["end"]
    fit = clock_fit(end[train], y[train])
    probabilities, decisions, seen = clock_predict(fit, end)
    prediction = {
        "current": current.argmax(2),
        "elapsed": decisions[None, ~train],
        "constant": np.full((1, len(copy)), fit[2].argmax()),
    }
    scenes, scene_indices = np.unique(val["scene"], return_inverse=True)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(scenes), size=(BOOTSTRAP_DRAWS, len(scenes)))
    errors = reconstruction(val, mlp, copy, scene_indices, draws)
    scores = classification(y[~train], prediction, scene_indices, draws)
    config = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), audit_git=AUDIT_GIT,
        device="cpu", torch=str(torch.__version__), numpy=np.__version__, seeds=SEEDS,
        horizon_frames=HORIZON, clock_bin_frames=CLOCK_BIN, prior_pseudocount=PSEUDOCOUNT,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
        fit="one categorical lookup, no tuning", decisions="class-prior adjusted ratios",
        inputs={k: str(getattr(args, k).resolve()) for k in ("pilot", "pooled", "events", "audit")},
        labels_sha256=LABELS_SHA256, index_sha256=POOLED_INDEX_SHA256, events_sha256=EVENTS_SHA256,
        global_sha256=global_digest, class_counts=CLASS_COUNTS,
        train_scenes=np.unique(metadata["scene"][train]).tolist(), validation_scenes=scenes.tolist(),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "config.json", config)
    np.savez_compressed(args.output / "rows.npz", **metadata, bootstrap_scene_ids=scenes, bootstrap_draws=draws,
                        clock_fit_bins=fit[0], clock_fit_counts=fit[1], clock_fit_total=fit[2],
                        elapsed_probabilities=probabilities, elapsed_decisions=decisions, clock_seen=seen,
                        current_probabilities=current, mlp_mse=mlp, persistence_mse=copy,
                        constant_decisions=prediction["constant"])
    bin_index = end // CLOCK_BIN
    class_support = {
        str(b): {"train": np.bincount(y[train & (bin_index == b)], minlength=len(Target)).tolist(),
                 "validation": np.bincount(y[~train & (bin_index == b)], minlength=len(Target)).tolist()}
        for b in np.unique(bin_index)
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"diagnostic-clock-bottle-h40-{stamp}"
    metrics = {}
    for split, mask in (("train", train), ("validation", ~train)):
        confusion = np.zeros((len(Target), len(Target)), dtype=np.int64)
        np.add.at(confusion, (y[mask], decisions[mask]), 1)
        for metric, value in zip(METRICS, classifier_scores(confusion), strict=True):
            metrics[f"{split}/{metric}"] = float(value)
        metrics[f"{split}/cross_entropy"] = float(-np.log(probabilities[mask, y[mask]]).mean())
    with wandb.init(entity="cv-final-project", project="libero-forecasting", name=name,
                    config=config, dir=str(args.output.resolve())) as tracking:
        tracking.log(metrics, step=1)
        save_json(args.output / "results.json", dict(
            audit=audit, mlp_mse_by_seed=mlp.mean(1).tolist(), persistence_mse=float(copy.mean()),
            reconstruction=errors, classification=scores, elapsed_class_support=class_support,
            unseen_val_windows=int((~seen & ~train).sum()), elapsed_fit_metrics=metrics, wandb=tracking.url,
        ))
        print(tracking.url, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("pilot", "pooled", "events", "audit", "output"):
        parser.add_argument(field, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
