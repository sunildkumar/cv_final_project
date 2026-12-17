"""Replay archived validation heads on continuous bottle trajectories."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_horizon_summary import MEMBERSHIP
from .bottle_horizons import annotate_rows, EVENTS_SHA256
from .bottle_oracle_diagnostics import (centered_subspace, load_checkpoint, replay_f2,
                                        replay_fit_audit, score_at, verify_metrics)
from .bottle_paper_metrics import SceneSummary, landmark_table, measure, support, warning_replay
from .bottle_phase_diagnostics import clock_fit, clock_predict, verify_audit_config
from .bottle_physical import digest, read_json
from .bottle_stream_labels import _episode_map, _first_terminal, build_labels
from .stream_tune import SEEDS, predict, save_json
from .stream_tune_data import LABELS_SHA256, POOLED_INDEX_SHA256, _load_features, _verify
from .stream_tune_loop import class_weights, score


def cohort(args):
    for path, expected in ((args.pooled / "index.json", POOLED_INDEX_SHA256),
                           (args.pilot / "labels.npz", LABELS_SHA256),
                           (args.events, EVENTS_SHA256)):
        _verify(path, expected)
    events = read_json(args.events)
    index = read_json(args.pooled / "index.json")
    labels, coverage = build_labels(events, index)
    with np.load(args.pilot / "labels.npz", allow_pickle=False) as archive:
        for key, arr in labels.items():
            np.testing.assert_array_equal(arr, archive[key])
    train = labels["train"] & (labels["target"] >= 0) & (labels["future"] >= 0)
    val = np.flatnonzero(~labels["train"])
    meta = annotate_rows(labels, events, index, val)
    matched = (meta["target"] >= 0) & (meta["future"] >= 0)
    np.testing.assert_array_equal(np.bincount(labels["target"][train]), [19985, 8766, 4292])
    np.testing.assert_array_equal(np.bincount(meta["target"][matched]), [849, 352, 228])
    lookup = _episode_map(events)
    episodes = []
    for i, cached in enumerate(index["episodes"]):
        if cached["split"] != "validation":
            continue
        row = lookup[cached["episode_id"]]
        event, recovered = _first_terminal(row)
        rows = meta["episode"] == i
        ends = meta["end"][rows]
        episodes.append(dict(index=i, episode_id=row["episode_id"], scene_id=row["scene_id"],
                             subtype=event.subtype if event else "censored",
                             terminal_frame=event.frame if event else -1,
                             native_end=row["native_end_frame"], frames_total=row["frames_total"],
                             grasp=row["grasp_frame"], release=row["release_frame"],
                             recovered_misses=recovered, eligible_endpoints=int(rows.sum()),
                             first_endpoint=int(ends.min()) if len(ends) else None,
                             last_endpoint=int(ends.max()) if len(ends) else None))
        np.testing.assert_array_equal(np.asarray(cached["ends"])[
            meta["current_row"][rows] - cached["row_start"]], ends)
        exact = rows & matched
        np.testing.assert_array_equal(np.asarray(cached["ends"])[
            meta["future"][exact] - cached["row_start"]], meta["end"][exact] + 40)
    if len(episodes) != 150 or len({row["scene_id"] for row in episodes}) != 30:
        raise ValueError("unexpected validation membership")
    return labels, coverage, index, meta, train, matched, episodes


def standard_logits(folder, seed, kind, current, second, selected, target, weights, membership):
    tag = f"s{seed}"
    recorded = read_json(folder / f"{tag}.json")["standard"]
    model, checkpoint = load_checkpoint(folder, f"{tag}-standard", kind,
                                        recorded["fit"], current.device)
    with torch.no_grad():
        logits = torch.cat([model(current[i:i + 512], None if second is None
                                  else second[i:i + 512]) for i in range(0, len(current), 512)])
    metrics, probs = score(model, (current[selected], None if second is None else second[selected],
                                   target), weights)
    verify_metrics(metrics, recorded["validation"])
    with np.load(folder / f"{tag}.npz", allow_pickle=False) as archive:
        for old, new in (("row", "row"), ("scene", "scene"), ("y", "target")):
            np.testing.assert_array_equal(archive[old], membership[new])
        np.testing.assert_allclose(probs.numpy(), archive["standard"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(logits[selected].softmax(1).numpy(), probs.numpy(),
                               rtol=1e-5, atol=1e-6)
    return logits, dict(checkpoint, metrics=metrics)


def replay(args, index, meta, matched, train_y):
    device = torch.device("cpu")
    features = _load_features(args.pooled, index["representations"], "global")
    current = torch.from_numpy(features[meta["current_row"]])
    actual = torch.from_numpy(features[meta["future"][matched]])
    membership = {k: meta[k][matched] for k in MEMBERSHIP}
    target = torch.from_numpy(membership["target"])
    weights = class_weights(torch.from_numpy(train_y))
    mlp = args.audit / "mlp-build"
    direct = args.audit / "current-build"
    for name, folder in (("mlp", mlp), ("current", direct)):
        verify_audit_config(folder, name)
    normalizers = [torch.load(path / "norm.pt", map_location=device, weights_only=True)
                   for path in (mlp, direct)]
    mlp_norm, direct_norm = normalizers
    z, x = [(current - norm["mean"]) / norm["scale"] for norm in normalizers]
    arrays, check = {}, {}
    global_hash = index["representations"]["global"]["sha256"]
    oracle_config = read_json(args.oracle / "results.json")
    if oracle_config["global_sha256"] != global_hash:
        raise ValueError("oracle diagnostics cache differs")
    with np.load(args.oracle / "evidence.npz", allow_pickle=False) as archived:
        for key, value in membership.items():
            np.testing.assert_array_equal(archived[key], value)
        for seed in SEEDS:
            print(f"CPU replay seed {seed}", flush=True)
            tag = f"s{seed}"
            teacher, zm, actual_z, forecast_m, actual_prob, audit = replay_fit_audit(
                mlp, mlp_norm, current[matched], actual, target, weights, membership, seed)
            predictor, _ = load_checkpoint(mlp, f"{tag}-pred", "mlp",
                                            read_json(mlp / f"{tag}.json")["predictor"], device)
            prediction = predict(predictor, {"x": z, "grid": None}, torch.ones(len(z), dtype=torch.bool))
            torch.testing.assert_close(prediction[matched], forecast_m)
            out = {}
            for name, folder, kind, first, second in (
                ("current", direct, "current", x, None), ("forecast", mlp, "pair", z, prediction),
            ):
                logits, out[name] = standard_logits(folder, seed, kind, first, second,
                                                    matched, target, weights, membership)
                arrays.setdefault(f"{name}_logits", []).append(logits.numpy())
            fixed_metrics, fixed = score_at(teacher, zm, forecast_m, target, weights)
            oracle = archived[f"{tag}_forecast_probabilities"]
            np.testing.assert_allclose(fixed.numpy(), oracle[0], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(actual_prob, oracle[-1], rtol=1e-5, atol=1e-6)
            scale, coefficients, linear = replay_f2(args.f2 / f"seed{seed}", current[matched],
                                                   actual, target, weights, membership, seed, global_hash)
            _, basis, _, _ = centered_subspace(coefficients)
            forecast_raw = (forecast_m.double() * mlp_norm["scale"] + mlp_norm["mean"]).numpy()
            for name, residual, raw_residual in (
                ("forecast", actual_z - forecast_m, actual.double().numpy() - forecast_raw),
                ("persistence", actual_z - zm, (actual - current[matched]).double().numpy()),
            ):
                mse = residual.square().mean(1).numpy()
                projected = (((raw_residual / scale) @ basis) ** 2).mean(1)
                verify_metrics(dict(projected_mse=projected.mean()),
                               oracle_config["runs"][str(seed)]["residual"][name])
                arrays.setdefault(f"{name}_mse", []).append(mse)
                arrays.setdefault(f"{name}_projected", []).append(projected)
            arrays.setdefault("fixed_probabilities", []).append(fixed.numpy())
            arrays.setdefault("actual_probabilities", []).append(actual_prob)
            check[str(seed)] = dict(audit, **out, fixed=fixed_metrics, linear=linear)
    return {k: np.stack(v) for k, v in arrays.items()}, check


def error_analysis(meta, arrays, draws):
    y, scene = meta["target"], meta["scene"]
    names = ("forecast", "fixed", "actual")
    logits = [arrays["forecast_logits"], np.log(arrays["fixed_probabilities"]),
              np.log(arrays["actual_probabilities"])]
    correct = [score.argmax(2) == y for score in logits]
    mask = np.eye(3, dtype=bool)[y]
    margins = [score[:, np.arange(len(y)), y] - np.where(mask, -np.inf, score).max(2)
               for score in logits]
    lead = meta["terminal_frame"] - meta["end"]
    error_groups = {
        "all": np.ones(len(y), dtype=bool),
        **{f"class_{k}": y == k for k in range(3)},
        **{f"class_{k}_elapsed_{int(t)}": (y == k) & (meta["end"] // 40 == t)
           for k in range(3) for t in np.unique(meta["end"] // 40)},
        **{f"class_{k}_lead_{t}": (y == k) & (lead > 10*t) & (lead <= 10*(t+1))
           for k in (1, 2) for t in range(4)},
    }
    output = {}
    for axis in ("forecast_mse", "persistence_mse", "forecast_projected", "persistence_projected"):
        err = arrays[axis]
        bins = np.stack([np.searchsorted(np.quantile(values, [.25, .50, .75]), values)
                         for values in err])
        summaries = {}
        for group, eligible in error_groups.items():
            if not eligible.any():
                continue
            quartile, samples = [], []
            for index in range(4):
                selected = (bins == index) & eligible
                statistics = dict(zip(names, correct, strict=True))
                statistics.update({f"{n}_margin": v for n, v in zip(names, margins, strict=True)})
                statistics["fixed_rescue"] = correct[2] & ~correct[1]
                statistics["error"] = err
                sample = {k: np.stack([draws.means(v, scene, keep) for v, keep in zip(
                    values, selected, strict=True)]).mean(0) for k, values in statistics.items()}
                samples.append(sample)
                quartile.append(dict(seeds_support=[support(meta, keep) for keep in selected],
                                     **{k: measure(v) for k, v in sample.items()}))
            summaries[group] = dict(quartiles=quartile, q4_minus_q1={
                k: measure(samples[-1][k] - samples[0][k]) for k in samples[0]})
        output[axis] = dict(cutpoints=np.quantile(err, [.25, .50, .75], axis=1).T.tolist(),
                            strata=summaries)
    return output


def subtype_analysis(meta, episodes, decisions, primary, draws):
    y, scene, end = (meta[k] for k in ("target", "scene", "end"))
    exposure = {row["index"]: row for row in episodes}
    phase = np.array(["released" if exposure[e]["release"] is not None and end_i >= exposure[e]["release"]
                      else "grasped" if exposure[e]["grasp"] is not None and end_i >= exposure[e]["grasp"]
                      else "pre_grasp" for e, end_i in zip(meta["episode"], end, strict=True)])
    groups = {f"fail_{subtype}": (y == 1) & (meta["first_terminal"] == subtype)
              for subtype in ("unrecovered_miss", "tip", "off_target_drop", "unstable_placement")}
    groups["all_fail"] = y == 1
    groups.update({f"class_{k}_{p}": (y == k) & (phase == p)
                   for k in (0, 1, 2) for p in ("pre_grasp", "grasped", "released")})
    current, forecast, fixed, actual = (decisions[k] for k in ("current", "forecast", "fixed", "actual"))
    output = {}
    for label, selected in groups.items():
        measures = {}
        expected = y[selected][0] if selected.any() else -1
        for name, prediction in decisions.items():
            for assigned in range(3):
                measures[f"{name}_assigned_{assigned}"] = prediction == assigned
        measures.update(upgrade=(current != y) & (forecast == y), regress=(current == y) & (forecast != y),
                        fixed_rescue=(fixed != y) & (actual == y),
                        fixed_regress=(fixed == y) & (actual != y),
                        paired_fail_delta=(forecast == 1).astype(float) - (current == 1))
        output[label] = dict(support=support(meta, selected), true_class=int(expected),
            rates={k: measure(np.stack([draws.means(v, scene, selected) for v in matrix]).mean(0))
                   for k, matrix in measures.items()},
            seed_fail_calls={k: (prediction[:, selected] == 1).sum(1).tolist()
                             for k, prediction in decisions.items()})
    subjects = np.array([row["subtype"] for row in episodes])
    scene = np.array([row["scene_id"] for row in episodes])
    warning = {}
    for subtype in sorted(set(subjects) - {"stable_upright", "censored"}):
        selected = subjects == subtype
        warning[subtype] = dict(attempts=int(selected.sum()), scenes=len(np.unique(scene[selected])),
            rates={k: measure(draws.means(v, scene, selected)) for k, v in primary.items()},
            forecast_minus_current=measure(draws.means(primary["forecast"].astype(float) -
                                                      primary["current"], scene, selected)))
    return output, warning, phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "pooled", "events", "audit", "f2", "oracle", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    labels, coverage, index, meta, train, matched, episodes = cohort(args)
    arrays, checks = replay(args, index, meta, matched, labels["target"][train])
    fit = clock_fit(labels["end"][train], labels["target"][train])
    clock, decision, seen = clock_predict(fit, meta["end"])
    visual = {name: torch.from_numpy(arrays[f"{name}_logits"]).softmax(2).numpy()
              for name in ("current", "forecast")}
    scores = {name: probs[:, :, 1].mean(0) for name, probs in visual.items()}
    scores["clock"] = clock[:, 1]
    decisions = {name: probs.argmax(2) for name, probs in visual.items()}
    decisions["clock"] = decision[None]
    draws = SceneSummary(meta["scene"])
    warning, ledger, primary = warning_replay(meta, episodes, scores, draws)
    landmarks = landmark_table(meta, episodes, decisions, draws)
    val = {k: v[matched] for k, v in meta.items()}
    arrays_matched = dict(arrays, forecast_logits=arrays["forecast_logits"][:, matched])
    error = error_analysis(val, arrays_matched, draws)
    comparison = {name: decisions[name][:, matched] for name in ("current", "forecast")}
    for name in ("actual", "fixed"):
        comparison[name] = arrays[f"{name}_probabilities"].argmax(2)
    subtype, subtype_warning, phase = subtype_analysis(val, episodes, comparison, primary, draws)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    save_json(args.output / "run.json", dict(
        source=source, torch=str(torch.__version__), numpy=np.__version__, seeds=SEEDS,
        input_paths={k: str(v.resolve()) for k, v in vars(args).items() if k != "output"},
        hashes=dict(events=EVENTS_SHA256, pooled=POOLED_INDEX_SHA256, labels=LABELS_SHA256,
                    global_features=index["representations"]["global"]["sha256"],
                    oracle=digest(args.oracle / "evidence.npz")),
        coverage=coverage, validation_stream_rows=len(matched), matched_rows=int(matched.sum()),
        clock_fit=[value.tolist() for value in fit], checks=checks))
    save_json(args.output / "warnings.json", warning)
    save_json(args.output / "landmarks.json", landmarks)
    save_json(args.output / "errors.json", error)
    save_json(args.output / "subtype.json", dict(window=subtype, warning=subtype_warning))
    save_json(args.output / "episodes.json", episodes)
    with (args.output / "alerts.jsonl").open("w") as dest:
        for row in ledger:
            dest.write(json.dumps(row) + "\n")
    np.savez_compressed(args.output / "rows.npz", **meta, **arrays, matched=matched, matched_phase=phase,
                        **{f"{name}_probabilities": probs for name, probs in visual.items()},
                        clock_probabilities=clock, clock_decisions=decision, clock_seen=seen,
                        scene_ids=draws.scenes, scene_weights=draws.weights)


if __name__ == "__main__":
    main()
