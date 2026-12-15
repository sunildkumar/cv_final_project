"""Evaluate released CVAE states against matched deterministic bottle forecasts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .bottle_diagnostics import scene_class_means
from .bottle_dynamics import Windows, _batches
from .bottle_oracle import _tracked_run, ci
from .bottle_scale_cvae import common_noise, distribution_metrics, load_selection, prior_batch
from .bottle_scale_data import Anchors, check_matched, load_index, verified_json
from .bottle_scale_score import METRICS, _load_linear_artifact, check_release, summarize
from .video.bottle_oracle_cache import LEADS, _sha256, git_revision, write_json

METHODS = ("transformer", "cvae-probability", "cvae-mean")
COVERAGE = (.5, .8, .9)


def oracle_slots(current, state):
    """Split the combined oracle logit into a fixed offset and a raw future direction."""
    dim = current.shape[-1]
    mean, scale, weights = (state[key].astype(np.float64) for key in ("mean", "scale", "weights"))
    if (mean.shape != (2 * dim,) or scale.shape != mean.shape or weights.shape != (2 * dim + 1,)
            or np.any(scale <= 0) or not all(np.isfinite(a).all() for a in (mean, scale, weights))):
        raise ValueError("invalid frozen oracle arrays")
    direction = weights[dim:-1] / scale[dim:]
    offset = (current - mean[:dim]) @ (weights[:dim] / scale[:dim]) + weights[-1]
    return offset - mean[dim:] @ direction, direction


def logit_of_mean_probability(logits):
    """Compute log(mean(sigmoid(x))) - log(mean(sigmoid(-x))) without clipping."""
    log_pos = -np.logaddexp(0, -logits)
    log_neg = -np.logaddexp(0, logits)
    return np.logaddexp.reduce(log_pos, axis=-1) - np.logaddexp.reduce(log_neg, axis=-1)


def projection_metrics(draws, actual):
    """Per-attempt CRPS, uncertainty/error and interval diagnostics in logit units."""
    n = draws.shape[-1]
    ordered = np.sort(draws, axis=-1)
    pair_half = (ordered * (2 * np.arange(n) - n + 1)).sum(axis=-1) / (n * (n - 1))
    residual = draws.mean(axis=-1) - actual
    metrics = {
        "crps": np.abs(draws - actual[..., None]).mean(axis=-1) - pair_half,
        "projection_mean_error": residual,
        "projection_mean_squared_error": residual**2,
        "projection_variance": draws.var(axis=-1, ddof=1),
    }
    for q in COVERAGE:
        low, high = np.quantile(draws, [(1 - q) / 2, (1 + q) / 2], axis=-1)
        k = int(100 * q)
        metrics[f"coverage_{k}"] = (low <= actual) & (actual <= high)
        metrics[f"width_{k}"] = high - low
    return metrics


def _sample_forecasts(model, anchors, states, deterministic, device, workers):
    """Project and score one batch at a time in canonical episode-major order."""
    generator = common_noise()
    shape = anchors.current.shape
    current = anchors.current.reshape(-1, shape[-1])
    actual = anchors.future.reshape(current.shape)
    comparison = deterministic.reshape(current.shape) if deterministic is not None else None
    offsets, directions = {}, {}
    for scope, heads in states.items():
        slots = [oracle_slots(anchors.current[:, j], state)
                 for j, state in enumerate(heads)]
        offsets[scope] = np.stack([slot[0] for slot in slots], axis=1).ravel()
        directions[scope] = np.stack([slot[1] for slot in slots])

    chunked, projected = {}, {scope: {} for scope in states}
    start = 0
    batches = _batches(Windows(anchors.windows, tokens=True), device, workers)
    with torch.inference_mode():
        for tokens, native_current, native_future in batches:
            stop = start + len(tokens)
            if (not np.array_equal(native_current.numpy(), current[start:stop])
                    or not np.array_equal(native_future.numpy(), actual[start:stop])):
                raise ValueError("anchor batch order or feature arrays differ")
            draws, center, prior_std = prior_batch(model, tokens, native_current, device, generator)
            values = distribution_metrics(draws, native_future.to(device), center)
            if comparison is not None:
                error = torch.from_numpy(comparison[start:stop]).to(device) - native_future.to(device)
                values.update(transformer_mse=error.square().mean(dim=-1),
                              transformer_energy=error.norm(dim=-1) / shape[-1]**.5)
            values["prior_std"] = prior_std.mean(dim=-1)
            for key, value in values.items():
                chunked.setdefault(key, []).append(value.cpu().numpy())
            draws = draws.cpu().numpy()
            leads = np.arange(start, stop) % len(LEADS)
            for scope in states:
                direction = directions[scope][leads]
                offset = offsets[scope][start:stop]
                draw_projection = np.einsum("bnd,bd->bn", draws, direction, dtype=np.float64)
                actual_projection = np.einsum("bd,bd->b", actual[start:stop], direction)
                center_projection = np.einsum("bd,bd->b", center.cpu().numpy(), direction)
                draw_logits = draw_projection + offset[:, None]
                metrics = projection_metrics(draw_projection, actual_projection)
                metrics.update(
                    logits_prob=logit_of_mean_probability(draw_logits),
                    logits_mean=draw_logits.mean(axis=-1),
                    actual=actual_projection, draw_projection=draw_projection,
                    center=center_projection, sample_mean=draw_projection.mean(axis=-1),
                )
                if comparison is not None:
                    deterministic_projection = np.einsum("bd,bd->b", comparison[start:stop], direction)
                    metrics.update(logits_det=offset + deterministic_projection,
                                   deterministic=deterministic_projection,
                                   transformer_crps=np.abs(deterministic_projection - actual_projection))
                for key, array in metrics.items():
                    projected[scope].setdefault(key, []).append(array)
            start = stop
    if start != shape[0] * shape[1]:
        raise ValueError("incomplete anchor predictions")
    metrics = {key: np.concatenate(chunks).reshape(shape[:2]) for key, chunks in chunked.items()}
    projections = {}
    for scope, arrays in projected.items():
        projections[scope] = {key: np.concatenate(chunks).reshape(*shape[:2], *chunks[0].shape[1:])
                              for key, chunks in arrays.items()}
    if not all(np.isfinite(a).all() for a in (*metrics.values(), *(
        array for scope in projections.values() for array in scope.values()
    ))):
        raise ValueError("nonfinite CVAE metrics or projections")
    return metrics, projections


def selected_validation_projection(model, anchors, oracle_directory, oracle_sha, device, workers):
    """Score the selected prior on original validation anchors with the fixed oracle."""
    mask = anchors.mask("validation")
    if any(row["split"] not in ("train", "validation") for row in anchors.rows):
        raise ValueError("validation projection requires development anchors")
    rows = [row for row, keep in zip(anchors.rows, mask, strict=True) if keep]
    windows = [window for window, keep in zip(anchors.windows, np.repeat(mask, len(LEADS)), strict=True) if keep]
    validation = Anchors(rows, windows, anchors.current[mask], anchors.future[mask])
    readouts = _load_linear_artifact({"path": str(oracle_directory), "sha256": oracle_sha})
    states = {"original": [readouts["oracle", lead][1] for lead in LEADS]}
    features, projected = _sample_forecasts(model, validation, states, None, device, workers)
    return {
        "episode_ids": validation.episode_ids.tolist(), "groups": validation.groups.tolist(),
        "validation": validation.summary()["validation"], "oracle_sha256": oracle_sha,
        "leads": [{"lead_frames": lead,
                   **{key: float(value[:, j].mean()) for key, value in features.items()},
                   **{key: float(value[:, j].mean()) for key, value in projected["original"].items()
                      if key.startswith(("coverage_", "width_", "projection_")) or key == "crps"}}
                  for j, lead in enumerate(LEADS)],
    }


def _assessment_inputs(args):
    scales = ("1x", "5x")
    index_shas = dict(zip(scales, (args.small_index_sha, args.large_index_sha), strict=True))
    fit_shas = dict(zip(scales, (args.small_fit_sha, args.large_fit_sha), strict=True))
    cvae_shas = dict(zip(scales, (args.small_cvae_sha, args.large_cvae_sha), strict=True))
    release = check_release(args.release, args.release_sha, index_shas=index_shas,
                            fit_shas=fit_shas, assessment_sha=args.test_index_sha)
    if release["cvae_selection_sha256"] != cvae_shas:
        raise ValueError("CVAE seals differ from the assessment release")
    bundles, models = {}, {}
    device = torch.device(args.device)
    for scale, scenes, fit, cvae in zip(scales, (140, 700), (args.small_fit, args.large_fit),
                                        (args.small_cvae, args.large_cvae), strict=True):
        bundle = verified_json(fit, fit_shas[scale])
        if bundle["train_scenes"] != scenes or bundle["development_index_sha256"] != index_shas[scale]:
            raise ValueError("deterministic fit does not match the development cache")
        models[scale], selection = load_selection(cvae, cvae_shas[scale], index_shas[scale], scenes, device)
        if selection["diagnostic_oracle_sha256"] != bundle["oracle"]["sha256"]:
            raise ValueError("CVAE validation used a different original oracle")
        bundles[scale] = bundle
    if bundles["1x"]["oracle"] != bundles["5x"]["oracle"]:
        raise ValueError("deterministic seals use different original oracle states")

    identity = {
        "git_revision": git_revision(), "release_sha256": args.release_sha,
        "development_index_sha256": index_shas, "deterministic_selection_sha256": fit_shas,
        "cvae_selection_sha256": cvae_shas, "assessment_index_sha256": args.test_index_sha,
    }
    baseline = verified_json(args.baseline / "results.json", args.baseline_sha)
    if any(baseline[key] != identity[key] for key in identity if key != "git_revision"):
        raise ValueError("baseline results do not bind the same release")
    before_test = [load_index(path, "development", index_shas[s])
                   for path, s in zip((args.small_index, args.large_index), scales, strict=True)]
    check_matched(*before_test)
    test = load_index(args.test_index, "test", args.test_index_sha)
    check_matched(*before_test, test)
    return models, bundles, test.anchors(), identity


def _baseline(anchors, argument):
    paths = {name: argument.baseline / name for name in
             ("predictions-and-bootstrap.npz", "forecasts-and-projections.npz")}
    for name, sha in zip(paths, (argument.baseline_predictions_sha, argument.baseline_forecasts_sha), strict=True):
        if _sha256(paths[name]) != sha:
            raise ValueError(f"baseline evidence digest differs: {name}")
    with np.load(paths["predictions-and-bootstrap.npz"], allow_pickle=False) as saved:
        predictions = {k: saved[k] for k in ("episode_ids", "groups", "labels", "leads",
                                             "arm_names", "logits", "thresholds", "draws")}
    with np.load(paths["forecasts-and-projections.npz"], allow_pickle=False) as saved:
        forecasts = {scale: saved[f"{scale}_transformer"] for scale in ("1x", "5x")}
        for key, expected in (("episodes", anchors.episode_ids), ("current", anchors.current),
                              ("actual", anchors.future)):
            np.testing.assert_array_equal(saved[key], expected, err_msg=f"baseline {key} differs")
    for key, expected in (("episode_ids", anchors.episode_ids), ("groups", anchors.groups),
                          ("labels", anchors.labels), ("leads", LEADS)):
        np.testing.assert_array_equal(predictions[key], expected, err_msg=f"baseline {key} differs")
    return predictions, forecasts


def _summary_rows(rows, arrays, results, features, projections, anchors):
    for scale, values in features.items():
        for j, lead in enumerate(LEADS):
            means = {key: float(value[:, j].mean()) for key, value in values.items()}
            means["variance_to_mean_mse_ratio"] = (
                means["sample_variance"] / means["mean_mse"] if means["mean_mse"] > 0 else None
            )
            results.setdefault("feature_distribution", []).append({"scale": scale, "lead_frames": lead, **means})
    for scale, scopes in projections.items():
        for scope, values in scopes.items():
            for j, lead in enumerate(LEADS):
                projected = np.stack([values[key][:, j] for key in ("actual", "sample_mean", "deterministic")])
                class_draws = scene_class_means(anchors.labels, rows, arrays["draws"], projected)
                gap_draws = class_draws[..., 0] - class_draws[..., 1]
                gaps = (projected[:, anchors.labels == 1].mean(axis=1)
                        - projected[:, anchors.labels == 0].mean(axis=1))
                means = {key: float(value[:, j].mean()) for key, value in values.items()
                         if key.startswith(("coverage_", "width_", "projection_"))
                         or key in ("crps", "transformer_crps")}
                residual_mse = means["projection_mean_squared_error"]
                means["variance_to_mean_squared_error_ratio"] = (
                    means["projection_variance"] / residual_mse if residual_mse > 0 else None
                )
                results.setdefault("decision_projection", []).append({
                    "scale": scale, "readout": scope, "lead_frames": lead, **means,
                    "draw_logit_sd_mean": float(values["draw_projection"][:, j].std(axis=-1, ddof=1).mean()),
                    "class_gap": {name: {"gap": float(gaps[i]), "ci95": ci(gap_draws[i])} for i, name in
                                  enumerate(("actual", "cvae-mean", "transformer"))},
                })
                arrays[f"{scale}_{scope}_lead{lead}_class_gap_draws"] = gap_draws


def score(args):
    models, bundles, anchors, identity = _assessment_inputs(args)
    shared, deterministic = _baseline(anchors, args)
    features, projections, logits, thresholds = {}, {}, {}, {}
    for scale, model in models.items():
        original = _load_linear_artifact(bundles[scale]["oracle"])
        scoped = {"original": original, "scale": original if scale == "1x" else
                  _load_linear_artifact(bundles[scale]["linear"])}
        states = {scope: [heads["oracle", lead][1] for lead in LEADS] for scope, heads in scoped.items()}
        features[scale], projections[scale] = _sample_forecasts(
            model, anchors, states, deterministic[scale], torch.device(args.device), args.workers,
        )
        for scope, heads in scoped.items():
            name = f"{scale}/{scope}-oracle"
            cut = np.asarray([heads["oracle", lead][0]["threshold_logit"] for lead in LEADS])
            i = list(shared["arm_names"]).index(f"{name}-transformer")
            sample = projections[scale][scope]
            np.testing.assert_allclose(sample["logits_det"].T, shared["logits"][i], atol=1e-10, rtol=1e-10)
            np.testing.assert_array_equal(cut, shared["thresholds"][i])
            for method, values in zip(METHODS, (shared["logits"][i], sample["logits_prob"].T,
                                                sample["logits_mean"].T), strict=True):
                arm = f"{name}-{method}"
                logits[arm], thresholds[arm] = values, cut

    contrasts = [("5x_minus_1x", a, f"5x/{a.split('/', 1)[1]}") for a in logits if a.startswith("1x/")]
    for scale in models:
        for scope in ("original", "scale"):
            prefix = f"{scale}/{scope}-oracle"
            contrasts.extend((name, f"{prefix}-{reference}", f"{prefix}-{method}")
                             for name, reference, method in (
                ("sample_probability_minus_transformer", "transformer", "cvae-probability"),
                ("sample_mean_minus_transformer", "transformer", "cvae-mean"),
                ("sample_probability_minus_sample_mean", "cvae-mean", "cvae-probability"),
            ))
    results, arrays, rows = summarize(anchors, logits, thresholds, contrasts)
    np.testing.assert_array_equal(arrays["draws"], shared["draws"], err_msg="scene bootstrap draws differ")
    _summary_rows(rows, arrays, results, features, projections, anchors)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    packed = {f"{scale}_{key}": value for scale, values in features.items() for key, value in values.items()}
    packed.update({f"{scale}_{scope}_{key}": value for scale, scopes in projections.items()
                   for scope, values in scopes.items() for key, value in values.items()})
    np.savez_compressed(output / "distribution.npz", episode_ids=anchors.episode_ids,
                        leads=LEADS, **packed)
    np.savez_compressed(output / "predictions-and-bootstrap.npz", **arrays)
    identity.update(baseline_results_sha256=args.baseline_sha,
                    baseline_predictions_sha256=args.baseline_predictions_sha,
                    baseline_forecasts_sha256=args.baseline_forecasts_sha)
    with _tracked_run(args.wandb, "test", "bottle-scale-cvae", identity, output) as run:
        if run is not None:
            for j, lead in enumerate(LEADS):
                run.log({"lead_frames": lead, **{f"{row['arm']}/{key}": row[key] for row in results["absolute"]
                                              if row["lead_frames"] == lead
                                              for key in (*METRICS, "brier", "log_loss")}}, step=j)
            results["wandb_url"] = run.url
    write_json(output / "results.json", {**identity, **results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("small-index", "large-index", "small-fit", "large-fit", "small-cvae", "large-cvae",
                 "test-index", "release", "baseline"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha", required=True)
    for name in ("baseline-predictions-sha", "baseline-forecasts-sha"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    score(parser.parse_args())


if __name__ == "__main__":
    main()
