"""Assess both frozen deterministic scales on one fresh, matched test role."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .bottle_diagnostics import HEADS, METHODS, diagnostics, frozen_scores, scene_class_means
from .bottle_direct import DirectTransformer, _epoch
from .bottle_dynamics import FAMILIES, _batches
from .bottle_dynamics_probe import _arm_features
from .bottle_finetune import StagedTransformer, _logits
from .bottle_oracle import BOOTSTRAP_SEED, DRAW_COUNT, _tracked_run, arm_features, bce, ci, group_bootstrap, scores
from .bottle_scale_data import check_matched, load_index, verified_json
from .bottle_scale_fit import CONTROL_ARMS, FORECAST_ARMS, forecast, load_linear
from .video.bottle_oracle_cache import FPS, LEADS, _sha256, git_revision, write_json

METRICS = ("balanced_accuracy", "average_precision")


def probabilities(logits):
    return np.exp(-np.logaddexp(0, -np.asarray(logits, dtype=np.float64)))


def oracle_probabilities(current, future, state):
    """Evaluate the combined frozen oracle over aligned observations and prior draws."""
    current, future = np.asarray(current, dtype=np.float64), np.asarray(future, dtype=np.float64)
    if (current.ndim != 2 or future.ndim not in (2, 3)
            or (future.shape[0], future.shape[-1]) != current.shape):
        raise ValueError("expected current [attempt, feature] and future [attempt, (draw), feature]")
    dim = current.shape[-1]
    mean, scale, weights = (np.asarray(state[k]) for k in ("mean", "scale", "weights"))
    if (mean.shape != (2 * dim,) or scale.shape != mean.shape or weights.shape != (2 * dim + 1,)
            or np.any(scale <= 0) or not all(np.isfinite(a).all() for a in (current, future, mean, scale, weights))):
        raise ValueError("invalid frozen oracle arrays")
    first = ((current - mean[:dim]) / scale[:dim]) @ weights[:dim] + weights[-1]
    # Keep memory independent of the number of draws times the feature width.
    direction = weights[dim:-1] / scale[dim:]
    future_logit = future @ direction - mean[dim:] @ direction
    return probabilities((first[:, None] if future.ndim == 3 else first) + future_logit)


def check_release(path, digest, *, index_shas, fit_shas, assessment_sha):
    """Reject partial freezes before an assessment path can be opened."""
    release = verified_json(path, digest)
    if (release["development_index_sha256"] != index_shas
            or release["deterministic_selection_sha256"] != fit_shas
            or release["assessment_index_sha256"] != assessment_sha
            or set(release["cvae_selection_sha256"]) != {"1x", "5x"}
            or any(len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)
                   for sha in release["cvae_selection_sha256"].values())):
        raise ValueError("release does not bind the assessment cache and both scales of both studies")
    return release


def _load_linear_artifact(artifact):
    directory = Path(artifact["path"])
    records = verified_json(directory / "selection.json", artifact["sha256"])["arms"]
    return {(row["arm"], row["lead_frames"]): (row, load_linear(directory, row)) for row in records}


def _classifier_logits(kind, artifact, anchors, lead, device, workers):
    directory = Path(artifact["path"])
    record = verified_json(directory / "selection.json", artifact["sha256"])
    checkpoint = directory / "classifier.pt"
    if record["lead_frames"] != lead or _sha256(checkpoint) != record["files_sha256"]["classifier.pt"]:
        raise ValueError("sealed classifier checkpoint differs")
    if kind == "staged" and not record["epoch"]:
        return None, record["threshold_logit"]
    model = (StagedTransformer if kind == "staged" else DirectTransformer)(record["dimension"]).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    _, values = _epoch(model, _batches(anchors.dataset("test", lead), device, workers), device)
    return values, record["threshold_logit"]


def _calibration(labels, logits):
    p = probabilities(logits)
    bins = np.minimum(np.floor(p * 10).astype(int), 9)
    return {
        "brier": float(np.square(p - labels).mean()),
        "log_loss": float(bce(labels, logits).mean()),
        "reliability": [
            {"bin": index, "n": int(mask.sum()), "mean_probability": float(p[mask].mean()),
             "fraction_positive": float(labels[mask].mean())}
            for index in range(10) if (mask := bins == index).any()
        ],
    }


def _compare(name, left, right, logits, thresholds, labels, curves, lookup):
    a, b = lookup[left], lookup[right]
    comparisons = []
    for j, lead in enumerate(LEADS):
        point = [scores(labels, logits[idx, j], thresholds[idx, j]) for idx in (a, b)]
        comparisons.append({
            "contrast": name, "reference": left, "method": right,
            "lead_frames": lead, "lead_s": lead / FPS,
            **{metric: {"delta": point[1][metric] - point[0][metric],
                        "ci95": ci(curves[:, b, j, k] - curves[:, a, j, k])}
               for k, metric in enumerate(METRICS)},
            **{metric: _calibration(labels, logits[b, j])[metric] - _calibration(labels, logits[a, j])[metric]
               for metric in ("brier", "log_loss")},
        })
    return comparisons


def summarize(anchors, logits_by_arm, thresholds_by_arm, contrasts):
    """Joint scene bootstrap for matched attempt predictions across a whole experiment."""
    names = list(logits_by_arm)
    if set(names) != set(thresholds_by_arm):
        raise ValueError("threshold and prediction arms differ")
    lookup = {name: i for i, name in enumerate(names)}
    groups = sorted(set(anchors.groups))
    rows = [np.flatnonzero(anchors.groups == group) for group in groups]
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(groups), size=(DRAW_COUNT, len(groups)))
    logits, thresholds = (np.stack([values[name] for name in names])
                          for values in (logits_by_arm, thresholds_by_arm))
    if (logits.shape != (len(names), len(LEADS), len(anchors.labels))
            or thresholds.shape != logits.shape[:2]
            or not np.isfinite(logits).all() or not np.isfinite(thresholds).all()):
        raise ValueError("nonfinite or misaligned outcome logits and thresholds")
    curves = group_bootstrap(anchors.labels, rows, draws, logits, thresholds)
    absolute = [{
        "arm": arm, "lead_frames": lead, "lead_s": lead / FPS,
        **scores(anchors.labels, logits[a, j], thresholds[a, j]),
        **_calibration(anchors.labels, logits[a, j]),
        "ci95": {metric: ci(curves[:, a, j, k]) for k, metric in enumerate(METRICS)},
    } for a, arm in enumerate(names) for j, lead in enumerate(LEADS)]
    paired = [item for name, left, right in contrasts for item in
              _compare(name, left, right, logits, thresholds, anchors.labels, curves, lookup)]
    results = {
        "test": anchors.summary()["test"], "absolute": absolute, "paired": paired,
        "bootstrap": {"groups": groups, "seed": BOOTSTRAP_SEED, "draws": DRAW_COUNT,
                      "usable": int(np.isfinite(curves[:, 0, 0, 0]).sum())},
    }
    arrays = {
        "episode_ids": anchors.episode_ids, "groups": anchors.groups, "labels": anchors.labels,
        "leads": LEADS, "arm_names": names, "logits": logits, "thresholds": thresholds,
        "draws": draws, "curves": curves,
    }
    return results, arrays, rows


def _scale_predictions(bundle, anchors, scale, device, workers):
    original = _load_linear_artifact(bundle["oracle"])
    linear = _load_linear_artifact(bundle["linear"])
    readouts = original.copy() if scale == "1x" else {}
    readouts.update(linear)
    pooled = np.stack((anchors.current, anchors.future), axis=1)
    predictions = {family: forecast(family, Path(item["path"]), anchors, device, workers, item["sha256"])
                   for family, item in bundle["dynamics"].items()}
    logits, thresholds = {}, {}
    for arm in (*CONTROL_ARMS, *FORECAST_ARMS, "direct", "staged"):
        values, cuts = [], []
        for j, lead in enumerate(LEADS):
            if arm in ("direct", "staged"):
                values_j, threshold = _classifier_logits(arm, bundle["classifiers"][arm][str(lead)],
                                                          anchors, lead, device, workers)
                if values_j is None:
                    values_j = logits["transformer-combined"][j]
                    if threshold != thresholds["transformer-combined"][j]:
                        raise ValueError("epoch-zero staged threshold is not the frozen probe threshold")
            else:
                record, state = readouts[arm, lead]
                features = (arm_features(pooled, arm, j) if arm in CONTROL_ARMS else
                            _arm_features(anchors.current, predictions[arm.split("-")[0]], arm, j))
                values_j, threshold = _logits(features, state), record["threshold_logit"]
            values.append(values_j)
            cuts.append(threshold)
        logits[arm], thresholds[arm] = np.asarray(values), np.asarray(cuts)

    projection = []
    for scope, readout in (("original", original), ("scale", readouts)):
        for head in HEADS:
            per_lead, cuts = [], []
            for j, lead in enumerate(LEADS):
                record, state = readout[head, lead]
                futures = np.stack((anchors.future, anchors.current, *(predictions[f] for f in FAMILIES)))[:, :, j]
                scores_j, contributions, direction = frozen_scores(anchors.current[:, j], futures, state, head)
                per_lead.append(scores_j)
                cuts.append(record["threshold_logit"])
                projection.append((scope, head, lead, futures, scores_j, contributions, direction, cuts[-1]))
            for i, method in enumerate(METHODS):
                arm = f"{scope}-{head}-{method}"
                logits[arm], thresholds[arm] = np.asarray(per_lead)[:, i], np.asarray(cuts)
    return logits, thresholds, predictions, projection


def score(args):
    index_shas = {"1x": args.small_index_sha, "5x": args.large_index_sha}
    fit_shas = {"1x": args.small_fit_sha, "5x": args.large_fit_sha}
    release = check_release(args.release, args.release_sha, index_shas=index_shas,
                            fit_shas=fit_shas, assessment_sha=args.test_index_sha)
    fit_paths = {"1x": args.small_fit, "5x": args.large_fit}
    bundles = {scale: verified_json(path, fit_shas[scale]) for scale, path in fit_paths.items()}
    for scale, n in (("1x", 140), ("5x", 700)):
        if (bundles[scale]["train_scenes"] != n
                or bundles[scale]["development_index_sha256"] != index_shas[scale]):
            raise ValueError("sealed fit scale or development cache differs")
    if bundles["1x"]["oracle"] != bundles["5x"]["oracle"]:
        raise ValueError("fixed original readout is not shared across scales")
    small = load_index(args.small_index, "development", index_shas["1x"])
    large = load_index(args.large_index, "development", index_shas["5x"])
    check_matched(small, large)
    test = load_index(args.test_index, "test", args.test_index_sha)
    check_matched(small, large, test)
    anchors = test.anchors()
    summaries = {scale: cache.anchors().summary() for scale, cache in (("1x", small), ("5x", large))}
    all_logits, all_thresholds, forecast_arrays, projections = {}, {}, {}, {}
    for scale, bundle in bundles.items():
        logits, thresholds, predictions, projection = _scale_predictions(
            bundle, anchors, scale, torch.device(args.device), args.workers,
        )
        all_logits.update({f"{scale}/{arm}": values for arm, values in logits.items()})
        all_thresholds.update({f"{scale}/{arm}": values for arm, values in thresholds.items()})
        forecast_arrays.update({f"{scale}_{family}": a for family, a in predictions.items()})
        projections[scale] = projection
    contrasts = [("5x_minus_1x", a, f"5x/{a.split('/', 1)[1]}")
                 for a in all_logits if a.startswith("1x/")]
    for scale in bundles:
        contrasts.extend(("method_minus_current", f"{scale}/current", f"{scale}/{arm}")
                         for arm in ("oracle", "mlp-combined", "transformer-combined", "direct", "staged"))
        for scope in ("original", "scale"):
            for head in HEADS:
                for baseline in ("actual", "identity"):
                    contrasts.extend((f"forecast_minus_{baseline}", f"{scale}/{scope}-{head}-{baseline}",
                                      f"{scale}/{scope}-{head}-{family}") for family in FAMILIES)
        contrasts.extend(
            (f"{method}_minus_{reference}", f"{scale}/{reference}", f"{scale}/{method}")
            for method, reference in (("direct", "transformer-combined"), ("staged", "transformer-combined"),
                                      ("staged", "direct"))
        )
    results, arrays, group_rows = summarize(anchors, all_logits, all_thresholds, contrasts)
    projection_rows = []
    for scale, projection in projections.items():
        for scope, head, lead, futures, logits, contributions, direction, threshold in projection:
            summary = diagnostics(anchors.labels, futures, logits, contributions, direction, threshold)
            class_means = scene_class_means(anchors.labels, group_rows, arrays["draws"], contributions)
            gap_draws = class_means[..., 0] - class_means[..., 1]
            forecast_arrays[f"{scale}_{scope}_{head}_lead{lead}_class_gap_draws"] = gap_draws
            forecast_arrays[f"{scale}_{scope}_{head}_lead{lead}_future_contributions"] = contributions
            for i, row in enumerate(summary):
                stable, unstable = row["class_stats"]["stable"], row["class_stats"]["unstable"]
                means = [stable["future_mean"], unstable["future_mean"]]
                row.update(scale=scale, readout=scope, head=head, lead_frames=lead,
                           future_gap=means[0] - means[1], future_gap_ci95=ci(gap_draws[i]),
                           gap_loss_vs_actual_ci95=ci(gap_draws[0] - gap_draws[i]))
                projection_rows.append(row)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "predictions-and-bootstrap.npz", **arrays)
    np.savez_compressed(args.output / "forecasts-and-projections.npz", **forecast_arrays,
                        episodes=anchors.episode_ids, current=anchors.current, actual=anchors.future)
    identity = {
        "git_revision": git_revision(), "release_sha256": args.release_sha,
        "development_index_sha256": index_shas, "deterministic_selection_sha256": fit_shas,
        "cvae_selection_sha256": release["cvae_selection_sha256"], "assessment_index_sha256": args.test_index_sha,
        "test_scene_register_count": len(test.scene_ids["test"]),
    }
    with _tracked_run(args.wandb, "test", "scale-deterministic", identity, args.output) as run:
        if run is not None:
            for j, lead in enumerate(LEADS):
                run.log({"lead_seconds": lead / FPS, **{
                    f"{row['arm']}/{metric}": row[metric] for row in results["absolute"]
                    if row["lead_frames"] == lead for metric in (*METRICS, "brier", "log_loss")
                }}, step=j)
            results["wandb_url"] = run.url
    write_json(args.output / "results.json", {**identity, **results, "development": summaries,
                                            "projections": projection_rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("small-index", "large-index", "small-fit", "large-fit", "test-index", "release"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    score(parser.parse_args())


if __name__ == "__main__":
    main()
