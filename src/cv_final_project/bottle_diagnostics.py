"""Replay the frozen bottle oracle with substituted pooled future embeddings."""

import argparse
import json
from pathlib import Path

import numpy as np

from .bottle_oracle import (
    ARMS, BOOTSTRAP_SEED, DRAW_COUNT, ci, group_bootstrap, scores,
)
from .video.bottle_oracle_cache import FPS, LEADS, _sha256, git_revision, load_cache, write_json

METHODS = ("actual", "identity", "mlp", "transformer")
HEADS = ("oracle", "future")
METRICS = ("balanced_accuracy", "average_precision")
DIRECTION_EPS = 1e-12
ORACLE_PLAN_SHA256 = "409b9a47753531bc94b3946867924bb42f67eabc3d1e2db8468bae46c965ce7d"
ORACLE_PAYLOAD_SHA256 = "313a8372718394da5075f928bc3c0f449453d81510ae6b6e400ef07d8b74a85a"
ORACLE_SELECTION_SHA256 = "1464781106cc424ce33353324f0ccf8e00c651328209949913a67956c73057d5"
ORACLE_SCORES_SHA256 = "1bb1a191e211b1bb891b9e5a0a082d3b6987371d57de61d0020fa9fed980a38b"
DYNAMICS_SCORES_SHA256 = "ca0ae9b80d5d1e307ee7af3dc8fdb034d302ac4fe1864bb6fb28cc1edb267a34"


def _load_verified(path, expected):
    if _sha256(path) != expected:
        raise ValueError(f"frozen input digest differs: {path}")
    return path


def _load_frozen_npz(path, expected):
    with np.load(_load_verified(path, expected), allow_pickle=False) as bundle:
        return dict(bundle)


def frozen_scores(current, futures, state, head):
    """Score each replacement and isolate the slot(s) that varied."""
    current = np.asarray(current, dtype=np.float64)
    futures = np.asarray(futures, dtype=np.float64)
    dimension = current.shape[-1]
    mean, scale, weights = (state[key] for key in ("mean", "scale", "weights"))
    if (current.ndim != 2 or futures.ndim != 3 or futures.shape[1:] != current.shape
            or mean.shape != (2 * dimension,) or scale.shape != mean.shape
            or weights.shape != (mean.size + 1,) or np.any(scale <= 0)
            or not all(np.isfinite(x).all() for x in (current, futures, mean, scale, weights))):
        raise ValueError("invalid pooled feature or frozen scaler/weight arrays")
    if head not in HEADS:
        raise ValueError(f"unknown oracle head: {head}")
    raw_weights = weights[:-1] / scale
    direction = raw_weights[dimension:].copy()
    if head == "future":
        direction += raw_weights[:dimension]
    logits, contributions = [], []
    current_only = ((current - mean[:dimension]) / scale[:dimension]) @ weights[:dimension]
    for future in futures:
        first = current if head == "oracle" else future
        features = (np.concatenate((first, future), axis=1) - mean) / scale
        logits.append(features @ weights[:-1] + weights[-1])
        future_part = features[:, dimension:] @ weights[dimension:-1]
        if head == "future":
            future_part += features[:, :dimension] @ weights[:dimension]
        contributions.append(future_part)
    logits, contributions = np.asarray(logits), np.asarray(contributions)
    offset = current_only if head == "oracle" else 0
    np.testing.assert_allclose(
        logits, contributions + offset + weights[-1], rtol=1e-12, atol=1e-12,
        err_msg="future contribution failed to reconstruct the frozen joint logit",
    )
    return logits, contributions, direction


def _ratio(value, reference):
    return float(value / reference) if reference > 0 else None


def _mse(residual):
    return float(np.mean(residual ** 2))


def _trace_variance(values):
    return float(np.var(values, axis=0).sum())


def _error_summary(actual, replacement):
    error = replacement - actual
    actual_sd, replacement_sd = actual.std(), replacement.std()
    return {
        "pearson": float(np.corrcoef(actual, replacement)[0, 1])
        if actual_sd > 0 and replacement_sd > 0 else None,
        "rmse": float(np.sqrt(_mse(error))),
        "mean_signed_error": float(error.mean()),
        "error_sd": float(error.std()),
        "actual_sd": float(actual_sd),
        "replacement_sd": float(replacement_sd),
        "variance_ratio": _ratio(replacement_sd ** 2, actual_sd ** 2),
    }


def diagnostics(labels, futures, logits, contributions, direction, threshold):
    """Measure fixed score/feature changes per method at one lead and head."""
    futures = futures.astype(np.float64)
    actual = futures[0]
    norm = float(np.linalg.norm(direction))
    projection = futures @ (direction / norm) if norm > DIRECTION_EPS else None
    identity_global_mse = _mse(futures[1] - actual)
    identity_projected_mse = _mse(projection[1] - projection[0]) if projection is not None else None
    actual_variance = _trace_variance(actual)
    result = []
    for m, method in enumerate(METHODS):
        feature_mse = _mse(futures[m] - actual)
        projected_mse = _mse(projection[m] - projection[0]) if projection is not None else None
        projected_ratio = (_ratio(projected_mse, identity_projected_mse)
                           if projection is not None else None)
        global_ratio = _ratio(feature_mse, identity_global_mse)
        result.append({
            "method": method,
            "raw_direction_norm": norm,
            "joint_logit": _error_summary(logits[0], logits[m]),
            "future_contribution": _error_summary(contributions[0], contributions[m]),
            "global_feature_mse": feature_mse,
            "global_variance_ratio": _ratio(_trace_variance(futures[m]), actual_variance),
            "projected_feature_mse": projected_mse,
            "projected_mse_ratio_vs_identity": projected_ratio,
            "global_mse_ratio_vs_identity": global_ratio,
            "class_stats": {
                label: {
                    "n": int(mask.sum()),
                    "future_contribution": _error_summary(contributions[0, mask], contributions[m, mask]),
                    "joint_logit": _error_summary(logits[0, mask], logits[m, mask]),
                    "future_mean": float(contributions[m, mask].mean()),
                    "joint_mean": float(logits[m, mask].mean()),
                    "global_feature_mse": _mse((futures[m] - actual)[mask]),
                    "projected_feature_mse": _mse((projection[m] - projection[0])[mask])
                    if projection is not None else None,
                    "threshold_disagreements": int(np.count_nonzero(
                        (logits[0, mask] >= threshold) != (logits[m, mask] >= threshold)
                    )),
                }
                for label, mask in (("stable", labels == 1), ("unstable", labels == 0))
            },
        })
    return result


def scene_class_means(labels, group_rows, draws, values):
    """Return bootstrap means for stable then unstable, preserving attempt weights."""
    result = []
    for label in (1, 0):
        members = [group[labels[group] == label] for group in group_rows]
        counts = np.array([len(group) for group in members])[draws].sum(axis=1)
        sums = np.stack([values[..., group].sum(axis=-1) for group in members], axis=-1)
        totals = sums[..., draws].sum(axis=-1)
        means = np.full(totals.shape, np.nan)
        np.divide(totals, counts, out=means, where=counts != 0)
        result.append(means)
    return np.stack(result, axis=-1)


def run(oracle, dynamics, output):
    plan = _load_verified(oracle / "plan.json", ORACLE_PLAN_SHA256)
    rows, controls, receipt = load_cache(plan, oracle / "test" / "cache", "test")
    if receipt["payload_sha256"] != ORACLE_PAYLOAD_SHA256:
        raise ValueError("unexpected frozen feature payload")
    oracle_scores = _load_frozen_npz(
        oracle / "scored" / "predictions-and-bootstrap.npz", ORACLE_SCORES_SHA256,
    )
    forecast_scores = _load_frozen_npz(
        dynamics / "scored" / "predictions-and-bootstrap.npz", DYNAMICS_SCORES_SHA256,
    )
    ids = np.asarray([row["episode_id"] for row in rows])
    labels = np.asarray([row["label"] for row in rows], dtype=np.int8)
    groups = np.asarray([row["group_id"] for row in rows])
    for key, expected in (("episode_ids", ids), ("labels", labels), ("groups", groups)):
        if not all(np.array_equal(expected, bundle[key]) for bundle in (oracle_scores, forecast_scores)):
            raise ValueError(f"frozen score/cache {key} mismatch")
    for key in ("logits", "thresholds", "curves"):
        # #74 orders the original #73 controls first, along the arm axis.
        axis = int(key == "curves")
        control = np.take(forecast_scores[key], range(len(ARMS)), axis=axis)
        np.testing.assert_array_equal(oracle_scores[key], control)
    draws = oracle_scores["draws"]
    group_order = np.unique(groups)
    group_rows = [np.flatnonzero(groups == name) for name in group_order]
    expected_draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(group_rows), size=(DRAW_COUNT, len(group_rows)),
    )
    np.testing.assert_array_equal(draws, forecast_scores["draws"])
    np.testing.assert_array_equal(draws, expected_draws)

    fitted = oracle / "fitted-retry1"
    selection_path = _load_verified(fitted / "selection.json", ORACLE_SELECTION_SHA256)
    selection = json.loads(selection_path.read_text())
    arms = {(row["arm"], row["lead_frames"]): row for row in selection["arms"]}
    if len(selection["arms"]) != len(arms) or set(arms) != {(arm, lead) for arm in ARMS for lead in LEADS}:
        raise ValueError("selection does not cover the frozen arms/leads")
    # Use #73 pooled embeddings for both the current feature and actual-future
    # target. #74 provides the original GPU-scored forecast outputs.
    current, actual = controls[:, 0], controls[:, 1]
    futures = np.stack((actual, current, *forecast_scores["forecasts"]))
    expected_shape = (len(METHODS), len(rows), len(LEADS), controls.shape[-1])
    if futures.shape != expected_shape:
        raise ValueError(f"unexpected pooled feature shape: {futures.shape}")

    logits = np.empty((len(HEADS), len(METHODS), len(LEADS), len(rows)))
    contributions = np.empty_like(logits)
    directions = np.empty((len(HEADS), len(LEADS), current.shape[-1]))
    thresholds = np.empty((len(HEADS), len(LEADS)))
    details = []
    for h, head in enumerate(HEADS):
        for j, lead in enumerate(LEADS):
            item = arms[head, lead]
            state = _load_frozen_npz(fitted / item["checkpoint"], item["checkpoint_sha256"])
            logit, contribution, direction = frozen_scores(current[:, j], futures[:, :, j], state, head)
            threshold = item["threshold_logit"]
            source_arm = ARMS.index(head)
            np.testing.assert_array_equal(logit[0], oracle_scores["logits"][source_arm, j])
            np.testing.assert_array_equal(threshold, oracle_scores["thresholds"][source_arm, j])
            logits[h, :, j], contributions[h, :, j] = logit, contribution
            directions[h, j], thresholds[h, j] = direction, threshold
            details.extend({"head": head, "lead_frames": lead, "lead_s": lead / FPS, **row}
                           for row in diagnostics(labels, futures[:, :, j], logit, contribution, direction, threshold))

    all_curves = []
    class_means = scene_class_means(labels, group_rows, draws, contributions)
    gaps = class_means[..., 0] - class_means[..., 1]
    by_point = {(row["head"], row["method"], row["lead_frames"]): row for row in details}
    for h, head in enumerate(HEADS):
        curves = group_bootstrap(labels, group_rows, draws, logits[h],
                                 np.broadcast_to(thresholds[h], logits[h].shape[:2]))
        np.testing.assert_array_equal(curves[:, 0], oracle_scores["curves"][:, ARMS.index(head)])
        all_curves.append(curves)
        for m, method in enumerate(METHODS):
            for j, lead in enumerate(LEADS):
                point = scores(labels, logits[h, m, j], thresholds[h, j])
                row = by_point[head, method, lead]
                row["classification"] = point
                for k, outcome in enumerate(("stable", "unstable")):
                    row["class_stats"][outcome]["future_mean_ci95"] = ci(class_means[h, m, j, :, k])
                gap = row["class_stats"]["stable"]["future_mean"] - row["class_stats"]["unstable"]["future_mean"]
                actual_gap = float(contributions[h, 0, j, labels == 1].mean()
                                   - contributions[h, 0, j, labels == 0].mean())
                row["future_gap"] = {"value": float(gap), "ci95": ci(gaps[h, m, j])}
                row["future_gap_shrinkage"] = {
                    "value": float(actual_gap - gap), "ci95": ci(gaps[h, 0, j] - gaps[h, m, j]),
                }
                row["ci95"] = {metric: ci(curves[:, m, j, k]) for k, metric in enumerate(METRICS)}
                for ref in ("actual", "identity"):
                    r = METHODS.index(ref)
                    other = scores(labels, logits[h, r, j], thresholds[h, j])
                    row[f"delta_vs_{ref}"] = {
                        metric: {"value": point[metric] - other[metric],
                                 "ci95": ci(curves[:, m, j, k] - curves[:, r, j, k])}
                        for k, metric in enumerate(METRICS)
                    }

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "scores-and-bootstrap.npz", heads=HEADS, methods=METHODS,
                        leads_frames=LEADS, episode_ids=ids, labels=labels, groups=groups,
                        logits=logits, future_contributions=contributions, directions=directions,
                        thresholds=thresholds, draws=draws, curves=np.stack(all_curves),
                        future_class_means=class_means)
    write_json(output / "results.json", {
        "source_revision": git_revision(), "numpy": np.__version__,
        "oracle_plan_sha256": ORACLE_PLAN_SHA256,
        "oracle_test_payload_sha256": ORACLE_PAYLOAD_SHA256,
        "oracle_selection_sha256": ORACLE_SELECTION_SHA256,
        "oracle_predictions_sha256": ORACLE_SCORES_SHA256,
        "dynamics_predictions_sha256": DYNAMICS_SCORES_SHA256,
        "attempts": len(rows), "stable": int(labels.sum()), "unstable": int((labels == 0).sum()),
        "groups": group_order.tolist(), "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": len(draws), "bootstrap_usable": int(np.isfinite(all_curves[0][:, 0, 0, 0]).sum()),
        "oracle_replay": "array-exact logits, thresholds and bootstrap curves at every lead for both heads",
        "rows": details,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path, help="original #73 production run directory")
    parser.add_argument("dynamics", type=Path, help="original #74 production run directory")
    parser.add_argument("output", type=Path, help="new diagnostics output directory")
    args = parser.parse_args()
    run(args.oracle, args.dynamics, args.output)


if __name__ == "__main__":
    main()
