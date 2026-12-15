"""Select matched linear probes on development and score sealed test predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .bottle_dynamics import FAMILIES, Windows, _batches, _predict, build_model, load_role
from .bottle_oracle import (
    ARMS as CONTROL_ARMS, BOOTSTRAP_SEED, DRAW_COUNT, L2_GRID, UPDATES,
    _data_summary, _tracked_run, ci, group_bootstrap, scores, train_candidate, validation_threshold,
)
from .video.bottle_oracle_cache import FPS, LEADS, SPLIT_SEED, _sha256, git_revision, load_cache, write_json

ARMS = tuple(f"{family}-{pair}" for family in FAMILIES for pair in ("combined", "predicted"))
METRICS = ("balanced_accuracy", "average_precision")

ORACLE_PLAN_SHA256 = "409b9a47753531bc94b3946867924bb42f67eabc3d1e2db8468bae46c965ce7d"
ORACLE_PREDICTIONS_SHA256 = "1bb1a191e211b1bb891b9e5a0a082d3b6987371d57de61d0020fa9fed980a38b"
ORACLE_SELECTION_SHA256 = "1464781106cc424ce33353324f0ccf8e00c651328209949913a67956c73057d5"
ORACLE_PAYLOAD_SHA256 = {
    "development": "e83e5639505d42f63a79ebde9a8ce186ecda9ded2250d9bd3f90f4211f886903",
    "test": "313a8372718394da5075f928bc3c0f449453d81510ae6b6e400ef07d8b74a85a",
}


def _ordered_windows(episodes, oracle_rows, receipts):
    eligible = {episode.row["episode_id"]: episode for episode in episodes if episode.row["evaluation_indices"]}
    if set(eligible) != {row["episode_id"] for row in oracle_rows}:
        raise ValueError("cache and oracle evaluation episode sets differ")
    windows = []
    for row, receipt in zip(oracle_rows, receipts, strict=True):
        episode = eligible[row["episode_id"]]
        entry = episode.row
        indices = entry["evaluation_indices"]
        if (entry["label"], entry["group_id"], entry["split"]) != (
            row["label"], row["group_id"], row["split"]
        ) or len(indices) != len(LEADS):
            raise ValueError(f"cache metadata differs for {row['episode_id']}")
        bounds = np.asarray(row["ranges"])[:, :, 1]
        ends = [entry[name][i] for name in ("current_ends", "future_ends") for i in indices]
        clips = dict(zip(entry["clip_ends"], entry["clip_sha256"], strict=True))
        if (not np.array_equal(ends, bounds.flatten())
                or [clips[end] for end in ends] != receipt["clip_sha256"]):
            raise ValueError(f"decoded evaluation clips differ for {row['episode_id']}")
        windows.extend((episode, index) for index in indices)
    return windows


def _load_evaluation(cache, dynamics_plan, role, oracle):
    plan = oracle / "plan.json"
    if _sha256(plan) != ORACLE_PLAN_SHA256:
        raise ValueError("oracle plan digest differs")
    rows, controls, receipt = load_cache(plan, oracle / role / "cache", role)
    if receipt["payload_sha256"] != ORACLE_PAYLOAD_SHA256[role]:
        raise ValueError("oracle feature payload differs")
    episodes, identity = load_role(cache, dynamics_plan, role)
    if identity["oracle_plan_sha256"] != ORACLE_PLAN_SHA256:
        raise ValueError("dynamics and oracle plans differ")
    windows = _ordered_windows(episodes, rows, receipt["receipts"])
    return rows, controls, windows, identity


def _prediction(family, directory, windows, cache_identity, device, workers):
    selection_path = directory / "selection.json"
    selection = json.loads(selection_path.read_text())
    checkpoint = directory / "dynamics.pt"
    if (selection["family"] != family or _sha256(checkpoint) != selection["checkpoint_sha256"]
            or any(selection[key] != cache_identity[key] for key in (
                "oracle_plan_sha256", "collection_manifest_sha256", "encoder", "encoder_revision",
                "encoder_source_revision", "encoder_runtime",
            ))
            or (cache_identity["role"] == "development"
                and selection["identity_sha256"] != cache_identity["identity_sha256"])):
        raise ValueError("frozen dynamics state does not match cache plan or development identity")
    model = build_model(family, selection["dimension"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    prediction, current, target = [], [], []
    with torch.inference_mode():
        for tokens, obs, future in _batches(Windows(windows, family == "transformer"), device, workers):
            prediction.append(_predict(model, tokens, obs, device).cpu().numpy())
            current.append(obs.numpy())
            target.append(future.numpy())
    arrays = tuple(np.concatenate(items).reshape(-1, len(LEADS), selection["dimension"])
                   for items in (prediction, current, target))
    if not all(np.isfinite(values).all() for values in arrays):
        raise ValueError("nonfinite evaluation embeddings")
    return (*arrays, _sha256(selection_path))


def _regression_diagnostics(prediction, current, target, controls, rows):
    differences = np.stack((current - controls[:, 0], target - controls[:, 1]), axis=1)
    by_split = {}
    for split in sorted({row["split"] for row in rows}):
        members = np.asarray([row["split"] == split for row in rows])
        def regression(array):
            values = array[members].astype(np.float64)
            truth = target[members].astype(np.float64)
            mse = np.mean((values - truth) ** 2, axis=(0, 2))
            norm = np.linalg.norm(values, axis=-1) * np.linalg.norm(truth, axis=-1)
            cosine = np.mean((values * truth).sum(axis=-1) / np.maximum(norm, 1e-12), axis=0)
            return {"mse": mse.tolist(), "cosine": cosine.tolist()}
        by_split[split] = {
            "prediction": regression(prediction), "persistence": regression(current),
            "oracle_reencode_rmse": float(np.sqrt(np.mean(differences[members] ** 2))),
            "oracle_reencode_max_abs": float(np.max(np.abs(differences[members]))),
        }
    return by_split


def _arm_features(current, prediction, arm, index):
    pred = prediction[:, index]
    first = current[:, index] if arm.endswith("-combined") else pred
    return np.concatenate((first, pred), axis=1).astype(np.float64)


def _fit_arm(features, y, train, validation, arm, lead, output, mode, identity, *,
             updates=UPDATES, run_prefix=""):
    mean = features[train].mean(axis=0)
    scale = np.maximum(features[train].std(axis=0), 1e-6)
    normalized = (features - mean) / scale
    x_train, x_val = normalized[train], normalized[validation]
    rank = int(np.linalg.matrix_rank(x_train))
    config = {
        **identity, "arm": arm, "lead_frames": lead, "train_feature_rank": rank,
        "class_balanced_bce": True, "l2_grid": L2_GRID, "updates": updates, "lr": 0.03,
        "split_seed": SPLIT_SEED, "parameters": x_train.shape[1] + 1,
    }
    histories, candidates = {}, []
    with _tracked_run(mode, "fit", f"{run_prefix}{arm}-lead{lead:02d}f", config, output) as run:
        for l2 in L2_GRID:
            (step, weights), history = train_candidate(x_train, y[train], x_val, y[validation], l2, updates=updates)
            candidates.append((history[step]["validation_bce"], -l2, step, weights))
            histories[l2] = history
        val_bce, neg_l2, step, weights = min(candidates, key=lambda entry: entry[:3])
        logits = x_val @ weights[:-1] + weights[-1]
        threshold = validation_threshold(y[validation], logits)
        filename = f"{arm}-lead{lead:02d}f"
        checkpoint = output / f"{filename}.npz"
        np.savez_compressed(checkpoint, mean=mean, scale=scale, weights=weights)
        write_json(output / f"{filename}-curves.json", histories)
        item = {
            **config, "selected_l2": -neg_l2, "selected_step": step, "validation_bce": val_bce,
            "threshold_logit": threshold, "validation": scores(y[validation], logits, threshold),
            "checkpoint": checkpoint.name, "checkpoint_sha256": _sha256(checkpoint),
        }
        if run is not None:
            for i in range(updates + 1):
                run.log({f"l2_{l2:g}/{metric}": value for l2, history in histories.items()
                         for metric, value in history[i].items()}, step=i)
            run.summary["selected_step"] = step
            run.summary["selected_l2"] = -neg_l2
            run.summary["validation"] = item["validation"]
            item["wandb_url"] = run.url
    print(f"{arm} lead {lead / FPS:g} s, validation BA {item['validation']['balanced_accuracy']:.4f}",
          flush=True)
    return item


def fit(cache, plan, oracle, model_dirs, output, mode, device, workers):
    rows, controls, windows, identity = _load_evaluation(cache, plan, "development", oracle)
    output.mkdir(parents=True, exist_ok=False)
    y = np.asarray([row["label"] for row in rows], dtype=np.int8)
    train = np.asarray([row["split"] == "train" for row in rows])
    selections = []
    dynamics_digests, regression = {}, {}
    predictions = []
    for family, model_dir in zip(FAMILIES, model_dirs, strict=True):
        prediction, current, target, state_sha = _prediction(family, model_dir, windows, identity, device, workers)
        dynamics_digests[family] = state_sha
        regression[family] = _regression_diagnostics(prediction, current, target, controls, rows)
        predictions.append(prediction)
        arm_identity = {**identity, "git_revision": git_revision(), "dynamics_selection_sha256": state_sha}
        for arm in (name for name in ARMS if name.startswith(family)):
            for index, lead in enumerate(LEADS):
                x = _arm_features(controls[:, 0], prediction, arm, index)
                selections.append(_fit_arm(x, y, train, ~train, arm, lead, output, mode, arm_identity))
    frozen_predictions = output / "development-forecasts.npz"
    np.savez_compressed(frozen_predictions, forecasts=np.stack(predictions), current=current, target=target,
                        episode_ids=np.asarray([row["episode_id"] for row in rows]))
    write_json(output / "selection.json", {
        **identity, "git_revision": git_revision(), "dynamics_selection_sha256": dynamics_digests,
        "development_forecasts_sha256": _sha256(frozen_predictions), "oracle_plan_sha256": ORACLE_PLAN_SHA256,
        "oracle_development_payload_sha256": ORACLE_PAYLOAD_SHA256["development"],
        "oracle_selection_sha256": ORACLE_SELECTION_SHA256,
        "arms": selections, "regression": regression,
        "train": _data_summary([row for row in rows if row["split"] == "train"]),
        "validation": _data_summary([row for row in rows if row["split"] == "validation"]),
    })


def _selected_arms(selection_dir, selection_sha, model_dirs):
    path = selection_dir / "selection.json"
    if _sha256(path) != selection_sha:
        raise ValueError("probe selection does not match reviewed digest")
    selection = json.loads(path.read_text())
    if selection["oracle_selection_sha256"] != ORACLE_SELECTION_SHA256:
        raise ValueError("probe used a different oracle control reference")
    for family, model_dir in zip(FAMILIES, model_dirs, strict=True):
        if _sha256(model_dir / "selection.json") != selection["dynamics_selection_sha256"][family]:
            raise ValueError("dynamics checkpoint selection differs from probe seal")
        if _sha256(model_dir / "dynamics.pt") != json.loads((model_dir / "selection.json").read_text())["checkpoint_sha256"]:
            raise ValueError("dynamics checkpoint differs from probe seal")
    arms = {(row["arm"], row["lead_frames"]): row for row in selection["arms"]}
    if len(arms) != len(selection["arms"]) or set(arms) != {(arm, lead) for arm in ARMS for lead in LEADS}:
        raise ValueError("probe selection lacks complete arm/lead coverage")
    for row in arms.values():
        if _sha256(selection_dir / row["checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("probe checkpoint differs from probe seal")
    return selection, arms


def summarize(rows, logits, thresholds, draws):
    y = np.asarray([row["label"] for row in rows], dtype=np.int8)
    groups = np.asarray([row["group_id"] for row in rows])
    group_order = sorted(set(groups))
    group_rows = [np.flatnonzero(groups == name) for name in group_order]
    expected_draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(group_rows), size=(DRAW_COUNT, len(group_rows)),
    )
    if not np.array_equal(draws, expected_draws):
        raise ValueError("paired scene draws differ from oracle inference")
    curves = group_bootstrap(y, group_rows, draws, logits, thresholds)
    names = CONTROL_ARMS + ARMS
    point = {}
    absolute = []
    for a, name in enumerate(names):
        for j, lead in enumerate(LEADS):
            point[a, j] = scores(y, logits[a, j], thresholds[a, j])
            absolute.append({"arm": name, "lead_frames": lead, "lead_s": lead / FPS, **point[a, j],
                             "ci95": {metric: ci(curves[:, a, j, k]) for k, metric in enumerate(METRICS)}})
    differences = []
    for a, name in enumerate(names[1:], start=1):
        for j, lead in enumerate(LEADS):
            differences.append({
                "arm": name, "reference": names[0], "lead_frames": lead, "lead_s": lead / FPS,
                **{metric: {"gain": point[a, j][metric] - point[0, j][metric],
                            "ci95": ci(curves[:, a, j, k] - curves[:, 0, j, k])}
                   for k, metric in enumerate(METRICS)},
            })
    return absolute, differences, curves, group_order


def test(cache, plan, oracle, model_dirs, selection_dir, selection_sha, output, mode, device, workers):
    selection, arms = _selected_arms(selection_dir, selection_sha, model_dirs)
    rows, controls, windows, identity = _load_evaluation(cache, plan, "test", oracle)
    if any(selection[key] != identity[key] for key in (
        "oracle_plan_sha256", "collection_manifest_sha256", "encoder", "encoder_revision",
        "encoder_source_revision", "encoder_runtime",
    )):
        raise ValueError("test cache and development cache provenance differs")
    source = oracle / "scored" / "predictions-and-bootstrap.npz"
    if _sha256(source) != ORACLE_PREDICTIONS_SHA256:
        raise ValueError("test oracle score digest differs")
    ids = np.asarray([row["episode_id"] for row in rows])
    y = np.asarray([row["label"] for row in rows], dtype=np.int8)
    groups = np.asarray([row["group_id"] for row in rows])
    with np.load(source, allow_pickle=False) as saved:
        if not all(np.array_equal(val, saved[key]) for key, val in
                   (("episode_ids", ids), ("labels", y), ("groups", groups))):
            raise ValueError("test membership differs from scored oracle controls")
        control_logits, control_thresholds, draws, control_curves = (
            saved[name] for name in ("logits", "thresholds", "draws", "curves")
        )
    logit_parts, threshold_parts = [control_logits], [control_thresholds]
    regression, predictions = {}, []
    for family, model_dir in zip(FAMILIES, model_dirs, strict=True):
        pred, current, target, _ = _prediction(family, model_dir, windows, identity, device, workers)
        regression[family] = _regression_diagnostics(pred, current, target, controls, rows)["test"]
        predictions.append(pred)
        for arm in (name for name in ARMS if name.startswith(family)):
            by_lead, thresholds = [], []
            for j, lead in enumerate(LEADS):
                item = arms[arm, lead]
                with np.load(selection_dir / item["checkpoint"], allow_pickle=False) as state:
                    x = _arm_features(controls[:, 0], pred, arm, j)
                    x = (x - state["mean"]) / state["scale"]
                    by_lead.append(x @ state["weights"][:-1] + state["weights"][-1])
                thresholds.append(item["threshold_logit"])
            logit_parts.append(np.asarray([by_lead]))
            threshold_parts.append(np.asarray([thresholds]))
    logits, thresholds = np.concatenate(logit_parts), np.concatenate(threshold_parts)
    absolute, differences, curves, group_order = summarize(rows, logits, thresholds, draws)
    if not np.array_equal(curves[:, :len(CONTROL_ARMS)], control_curves, equal_nan=True):
        raise ValueError("recomputed control bootstrap differs from oracle")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "predictions-and-bootstrap.npz", episode_ids=ids, groups=groups,
                        labels=y, logits=logits, thresholds=thresholds, draws=draws, curves=curves,
                        forecasts=np.stack(predictions), current=current, target=target)
    evidence = {
        **identity, "git_revision": git_revision(), "probe_selection_sha256": selection_sha,
        "oracle_control_predictions_sha256": ORACLE_PREDICTIONS_SHA256, "test": _data_summary(rows),
        "regression": regression, "absolute": absolute, "differences": differences,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": DRAW_COUNT, "groups": group_order,
                      "usable": int(np.isfinite(curves[:, 0, 0, 0]).sum())},
    }
    with _tracked_run(mode, "test", "dynamics-matched", {
        **identity, "git_revision": git_revision(), "probe_selection_sha256": selection_sha,
        "oracle_control_predictions_sha256": ORACLE_PREDICTIONS_SHA256,
        "split_seed": SPLIT_SEED, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAW_COUNT,
        "test": evidence["test"],
    }, output) as run:
        if run is not None:
            for j, lead in enumerate(LEADS):
                run.log({
                    "lead_seconds": lead / FPS,
                    **{f"{row['arm']}/{metric}": row[metric]
                       for row in absolute if row["lead_frames"] == lead for metric in METRICS},
                    **{f"{name}/{method}_{metric}": result[method][metric][j]
                       for name, result in regression.items() for method in ("prediction", "persistence")
                       for metric in ("mse", "cosine")},
                }, step=j)
            evidence["wandb_url"] = run.url
    write_json(output / "results.json", evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "test"):
        command = commands.add_parser(name)
        command.add_argument("cache", type=Path)
        command.add_argument("dynamics_plan", type=Path)
        command.add_argument("oracle", type=Path)
        command.add_argument("mlp", type=Path)
        command.add_argument("transformer", type=Path)
        if name == "test":
            command.add_argument("probe_selection", type=Path)
            command.add_argument("selection_sha256")
        command.add_argument("output", type=Path)
        command.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    args = parser.parse_args()
    models = (args.mlp, args.transformer)
    tail = (args.output, args.wandb, torch.device(args.device), args.workers)
    if args.command == "fit":
        fit(args.cache, args.dynamics_plan, args.oracle, models, *tail)
    else:
        test(args.cache, args.dynamics_plan, args.oracle, models, args.probe_selection, args.selection_sha256, *tail)


if __name__ == "__main__":
    main()
