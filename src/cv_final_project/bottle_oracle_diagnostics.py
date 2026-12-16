"""Replay paired bottle oracles along actual-future interpolation paths."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_horizon_summary import MEMBERSHIP, _interval, _macro_f1
from .bottle_horizons import load_horizon
from .bottle_physical import AUDIT_GIT, PLAN_SHA256, digest, read_json
from .bottle_stream import Target, stream_classification_metrics
from .bottle_stream_labels import build_labels
from .bottle_weighted import LinearOracle
from .stream_tune import SEEDS, make_model, predict, save_json
from .stream_tune_data import LABELS_SHA256, POOLED_INDEX_SHA256, _verify
from .stream_tune_loop import class_weights, score

F2_GIT = "123f28d824445110ed026f430a32fe90b02b7b7a"
DRAWS = 2000
SEED = 2026
ALPHAS = np.arange(11) / 10
ARMS = ("forecast", "persistence")


def verify_metrics(actual, expected):
    for name, value in actual.items():
        np.testing.assert_allclose(value, expected[name], rtol=1e-5, atol=1e-6, err_msg=name)


def load_checkpoint(folder, name, kind, expected, device):
    path = folder / f"{name}.pt"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    for key in ("cfg", "epoch", "tag", "parameters"):
        if checkpoint[key] != expected[key]:
            raise ValueError(f"unexpected checkpoint {key}: {path}")
    model = make_model(kind, checkpoint["cfg"], device)
    model.load_state_dict(checkpoint["state"])
    return model.eval(), dict(sha256=digest(path), config=checkpoint["cfg"], epoch=checkpoint["epoch"],
                              parameters=checkpoint["parameters"])


def score_at(readout, x, z, target, weights):
    return score(readout, (x, z, target), weights)


def replay_fit_audit(folder, norm, x, future, target, weights, membership, seed):
    tag = f"s{seed}"
    with np.load(folder / f"{tag}.npz", allow_pickle=False) as archive:
        for old, new in (("row", "row"), ("scene", "scene"), ("y", "target")):
            np.testing.assert_array_equal(archive[old], membership[new])
    recorded = read_json(folder / f"{tag}.json")
    teacher, teacher_meta = load_checkpoint(
        folder, f"{tag}-teacher", "pair", recorded["teacher"], x.device)
    predictor, predictor_meta = load_checkpoint(
        folder, f"{tag}-pred", "mlp", recorded["predictor"], x.device)
    for meta in (teacher_meta, predictor_meta):
        if meta["config"]["seed"] != seed:
            raise ValueError("fit-audit checkpoint seed differs")
    architecture = [type(layer).__name__ for layer in teacher.head]
    if architecture != ["Linear", "GELU", "Dropout", "Linear"]:
        raise ValueError(f"unexpected frozen oracle architecture: {architecture}")
    if teacher.head[0].in_features != 2 * x.shape[-1] or teacher.head[-1].out_features != len(Target):
        raise ValueError("unexpected frozen oracle slot boundaries")
    targets = (future - norm["mean"]) / norm["scale"]
    current = (x - norm["mean"]) / norm["scale"]
    prediction = predict(predictor, {"x": current, "grid": None},
                         torch.ones(len(current), dtype=torch.bool, device=x.device))
    mse = (prediction - targets).square().mean().item()
    copy_mse = (current - targets).square().mean().item()
    verify_metrics(dict(mse=mse, copy_mse=copy_mse),
                   dict(mse=recorded["forecast"]["mse"], copy_mse=recorded["copy_mse"]))
    metrics, probs = score_at(teacher, current, targets, target, weights)
    verify_metrics(metrics, recorded["oracle"])
    return teacher, current, targets, prediction, probs.numpy(), dict(
        predictor=predictor_meta, teacher=teacher_meta, architecture=architecture,
        forecast_mse=mse, copy_mse=copy_mse, oracle=metrics,
    )


def replay_f2(folder, x, future, target, weights, membership, seed, global_hash):
    config = read_json(folder / "config.json")
    expected = dict(git=F2_GIT, horizon_frames=40, seed=seed, global_sha256=global_hash)
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError("F2 config does not bind expected source, seed or cache")
    norm_path = folder / "norm.pt"
    norm = torch.load(norm_path, map_location=x.device, weights_only=True)
    path = folder / "linear_oracle.pt"
    checkpoint = torch.load(path, map_location=x.device, weights_only=True)
    if checkpoint["epoch"] != config["profiles"]["oracle"]["epoch"]:
        raise ValueError("F2 oracle checkpoint epoch differs")
    model = LinearOracle(x.shape[-1], seed)
    model.load_state_dict(checkpoint["state"])
    current, actual = ((values - norm["mean"]) / norm["scale"] for values in (x, future))
    metrics, probs = score_at(model.eval(), current, actual, target, weights)
    verify_metrics(metrics, read_json(folder / "results.json")["linear_oracle"]["validation"])
    with np.load(folder / "validation.npz", allow_pickle=False) as archive:
        for key in MEMBERSHIP:
            np.testing.assert_array_equal(archive[key], membership[key])
        np.testing.assert_allclose(probs.numpy(), archive["linear_oracle"], rtol=1e-5, atol=1e-6)
    coefficients = model.head.weight.detach().double().numpy()[:, x.shape[-1]:]
    return norm["scale"].double().numpy(), coefficients, dict(
        checkpoint_sha256=digest(path), norm_sha256=digest(norm_path), metrics=metrics,
    )


def interpolate(start, actual, alpha):
    if alpha == 0:
        return start
    if alpha == 1:
        return actual
    return torch.lerp(start, actual, float(alpha))


def bootstrap_classification(target, probabilities, scene_ids, sampled):
    predictions = probabilities.argmax(1)
    confusion = np.zeros((sampled.shape[1], len(Target), len(Target)), dtype=np.int64)
    np.add.at(confusion, (scene_ids, target, predictions), 1)
    draws = confusion[sampled].sum(1)
    support = draws[:, Target.FAIL, :].sum(1)
    recall = np.divide(draws[:, Target.FAIL, Target.FAIL], support,
                       out=np.full(len(support), np.nan), where=support > 0)
    metrics = stream_classification_metrics(target, predictions)
    point = dict(macro_f1=metrics["macro_f1"], failure_recall=metrics["recall"][Target.FAIL])
    return point, {"macro_f1": _macro_f1(draws), "failure_recall": recall}


def interpolation_curves(readout, current, actual, forecast, endpoint, scale, target, weights,
                         scene_ids, sampled):
    curves, bootstrap, archive = {}, {}, {}
    for arm, start in zip(ARMS, (forecast, current), strict=True):
        curves[arm], bootstrap[arm], archive[arm] = [], [], []
        for alpha in ALPHAS:
            future = interpolate(start, actual, alpha)
            _, probs = score_at(readout, current, future, target, weights)
            if alpha == 1:
                np.testing.assert_array_equal(probs.numpy(), endpoint)
            point, draws = bootstrap_classification(target.numpy(), probs.numpy(), scene_ids, sampled)
            residual = (future - actual).double()
            curves[arm].append(dict(**point, mse=residual.square().mean().item(),
                                    raw_mse=(residual * scale).square().mean().item()))
            bootstrap[arm].append(draws)
            archive[arm].append(probs.numpy())
    return curves, bootstrap, archive


def centered_subspace(coefficients):
    centered = np.asarray(coefficients, dtype=np.float64)
    centered = centered - centered.mean(axis=0, keepdims=True)
    _, values, vt = np.linalg.svd(centered, full_matrices=False)
    cutoff = max(centered.shape) * np.finfo(np.float64).eps * values[0]
    basis = vt[values > cutoff].T.copy()
    if not 0 < basis.shape[1] < len(Target):
        raise ValueError("unexpected centered future-readout rank")
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(centered @ basis @ basis.T, centered, rtol=0, atol=1e-12)
    return centered, basis, values, cutoff


def energies(residual, centered, basis, permutations, scene_ids, sampled):
    rank = basis.shape[1]
    projected = residual @ basis
    in_plane = (projected ** 2).sum(1)
    full = (residual ** 2).sum(1)
    if not full.sum() > 0:
        raise ValueError("zero residual energy has undefined projection share")
    orthogonal = residual - projected @ basis.T
    np.testing.assert_allclose(orthogonal @ basis, 0, atol=1e-10, rtol=0)
    scatter = residual.T @ residual
    shares = []
    for indices in np.array_split(permutations, 40):
        rotated = basis[indices].transpose(1, 0, 2).reshape(len(basis), -1)
        shares.extend(((rotated * (scatter @ rotated)).sum(axis=0)
                       .reshape(len(indices), rank).sum(axis=1) / full.sum()).tolist())
    shares = np.asarray(shares)
    scene_plane = np.bincount(scene_ids, weights=in_plane)
    scene_full = np.bincount(scene_ids, weights=full)
    scene_counts = np.bincount(scene_ids)
    n_draw = scene_counts[sampled].sum(1)
    draws = dict(share=scene_plane[sampled].sum(1) / scene_full[sampled].sum(1),
                 projected_mse=scene_plane[sampled].sum(1) / (rank * n_draw),
                 total_mse=scene_full[sampled].sum(1) / (residual.shape[1] * n_draw))
    result = dict(share=float(in_plane.sum() / full.sum()),
                  projected_mse=float(in_plane.mean() / rank),
                  total_mse=float(full.mean() / residual.shape[1]),
                  logit_l2=float(np.linalg.norm(residual @ centered.T, axis=1).mean()),
                  permutation_median=float(np.median(shares)), permutation_interval=_interval(shares))
    return result, draws, shares


def summarize_curves(curves, draws):
    summary = []
    for index, alpha in enumerate(ALPHAS):
        row = {"alpha": float(alpha)}
        for arm in ARMS:
            seed_rows = [curve[arm][index] for curve in curves]
            point = {k: float(np.mean([x[k] for x in seed_rows])) for k in seed_rows[0]}
            uncertainty = {k: _interval(np.mean([d[arm][index][k] for d in draws], axis=0))
                           for k in ("macro_f1", "failure_recall")}
            row[arm] = dict(point=point, uncertainty=uncertainty)
        row["forecast_minus_persistence"] = {
            k: dict(point=row["forecast"]["point"][k] - row["persistence"]["point"][k],
                    **_interval(np.mean([d["forecast"][index][k] - d["persistence"][index][k]
                                        for d in draws], axis=0)))
            for k in ("macro_f1", "failure_recall")
        }
        summary.append(row)
    return summary


def summarize_residual(results, draws):
    summary = {arm: {k: float(np.mean([result[arm][k] for result in results]))
                     for k in ("share", "projected_mse", "total_mse", "logit_l2")}
               for arm in ARMS}
    summary["persistence_minus_forecast"] = {
        k: dict(point=summary["persistence"][k] - summary["forecast"][k],
                **_interval(np.mean([d["persistence"][k] - d["forecast"][k] for d in draws], axis=0)))
        for k in ("share", "projected_mse", "total_mse")
    }
    return summary


def run(args):
    device = torch.device("cpu")
    torch.set_float32_matmul_precision("highest")
    raw, membership, coverage, global_hash = load_horizon(args.pooled, args.events, 40, device)
    index = read_json(args.pooled / "index.json")
    if index["plan_sha256"] != PLAN_SHA256:
        raise ValueError("unexpected continuous v1 raw plan")
    labels, _ = build_labels(read_json(args.events), index, 40)
    labels_path = args.pilot / "labels.npz"
    _verify(labels_path, LABELS_SHA256)
    with np.load(labels_path, allow_pickle=False) as released:
        for key, values in labels.items():
            np.testing.assert_array_equal(values, released[key])
    train = raw["train"]
    x, future, target = (raw[k][~train] for k in ("x", "future", "y"))
    weights = class_weights(raw["y"][train])
    val_rows = membership["row"]
    for i, cached in enumerate(index["episodes"]):
        selected = val_rows[labels["episode"][val_rows] == i]
        if len(selected):
            ends = np.asarray(cached["ends"])
            origin = labels["current"][selected] - cached["row_start"]
            horizon = labels["future"][selected] - cached["row_start"]
            np.testing.assert_array_equal(ends[origin], labels["end"][selected])
            np.testing.assert_array_equal(ends[horizon], labels["end"][selected] + 40)
    scenes, scene_ids = np.unique(membership["scene"], return_inverse=True)
    sampled = np.random.default_rng(SEED).integers(len(scenes), size=(DRAWS, len(scenes)))
    rng = np.random.default_rng(SEED)
    permutations = np.stack([rng.permutation(x.shape[-1]) for _ in range(DRAWS)])
    config = read_json(args.audit / "config.json")
    expected = dict(git=AUDIT_GIT, method="mlp", labels=LABELS_SHA256, pooled=POOLED_INDEX_SHA256, horizon=40)
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError("incompatible fit-audit config")
    norm_path = args.audit / "norm.pt"
    norm = torch.load(norm_path, map_location=device, weights_only=True)
    result = dict(
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        fit_audit=AUDIT_GIT, f2=F2_GIT, global_sha256=global_hash, labels_sha256=LABELS_SHA256,
        index_sha256=POOLED_INDEX_SHA256, events_sha256=digest(args.events), norm_sha256=digest(norm_path),
        training_windows=int(train.sum()), validation_windows=len(target), validation_scenes=scenes.tolist(),
        validation_target_counts=np.bincount(target.numpy()).tolist(), matched_scenes=coverage["matched_scenes"],
        seed=SEED, draws=DRAWS, runs={},
    )
    curves, curve_draws, residuals, residual_draws = [], [], [], []
    arrays = dict(membership, scene_bootstrap=sampled, permutation_indices=permutations)
    for seed in SEEDS:
        print(f"Replaying fit audit and F2 for seed {seed}", flush=True)
        teacher, current, actual, forecast, endpoint, replay = replay_fit_audit(
            args.audit, norm, x, future, target, weights, membership, seed)
        f2_scale, coefficients, linear_replay = replay_f2(
            args.f2 / f"seed{seed}", x, future, target, weights, membership, seed, global_hash)
        curve, curve_bootstrap, probs = interpolation_curves(
            teacher, current, actual, forecast, endpoint, norm["scale"].double(),
            target, weights, scene_ids, sampled)
        for arm in ARMS:
            expected_mse = replay["forecast_mse" if arm == "forecast" else "copy_mse"]
            np.testing.assert_allclose(curve[arm][0]["mse"], expected_mse, rtol=1e-5)
            arrays[f"s{seed}_{arm}_probabilities"] = np.asarray(probs[arm])
        centered, basis, singular, cutoff = centered_subspace(coefficients)
        forecast_raw = (forecast.double() * norm["scale"].double() + norm["mean"].double()).numpy()
        geom, geometry_draws = {}, {}
        for arm, origin in zip(ARMS, (forecast_raw, x.double().numpy()), strict=True):
            error = (future.double().numpy() - origin) / f2_scale
            geom[arm], geometry_draws[arm], null = energies(
                error, centered, basis, permutations, scene_ids, sampled)
            arrays[f"s{seed}_{arm}_permutation_share"] = null
        arrays[f"s{seed}_basis"] = basis
        result["runs"][str(seed)] = dict(fit_audit=replay, f2=linear_replay, curve=curve, residual=geom,
                                       rank=basis.shape[1], singular_values=singular.tolist(),
                                       cutoff=float(cutoff), isotropic_share=basis.shape[1] / len(basis))
        curves.append(curve)
        curve_draws.append(curve_bootstrap)
        residuals.append(geom)
        residual_draws.append(geometry_draws)
    result.update(curves=summarize_curves(curves, curve_draws),
                  residual=summarize_residual(residuals, residual_draws))
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "results.json", result)
    np.savez_compressed(args.out / "evidence.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "pooled", "events", "audit", "f2", "out"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
