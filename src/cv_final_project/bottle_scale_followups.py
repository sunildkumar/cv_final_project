"""Fit H2 and H3 bottle experiments on the accepted expanded development cache."""

import argparse
import hashlib
from io import BytesIO
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_physical import digest
from .bottle_stream import Target, stream_classification_metrics
from .bottle_stream_fit import _matched_rows
from .bottle_stream_labels import CLASSES, _first_terminal, build_labels
from .stream_tune import SEEDS, candidates, make_model, predict, save_json, subset
from .stream_tune_data import (
    LABELS_SHA256, POOLED_INDEX_SHA256, _copy_features, _load_features, _verify, standardize,
)
from .stream_tune_loop import class_weights, fit, score

CONDITIONS = ("legacy", "expanded", "large")
MEMBERSHIP = ("row", "scene", "episode_id", "end", "future_end", "target", "legacy")
ARMS = {
    "legacy": ("duplicate", "forecast", "oracle"),
    "expanded": ("duplicate", "forecast", "oracle"),
    "large": ("duplicate", "forecast", "direct"),
}
DATA_FILES = {
    "index": "pooled/index.json",
    "events": "alignment/events.json",
    "labels": "alignment/labels-h40.npz",
    "audit": "alignment/audit.json",
}


def profiles(condition, seed):
    predictor = candidates("mlp")[8]
    head = candidates("pair")[5]
    plans = {}
    if condition == "large":
        predictor.update(width=192, depth=3)
        head.update(width=256, depth=2)
        plans["direct"] = ("current", dict(head, width=416), 19)
    plans.update(predictor=("mlp", predictor, 15))
    for arm in ARMS[condition]:
        if arm != "direct":
            plans[arm] = ("pair", head, 19)
    return {
        arm: {"kind": kind, "cfg": dict(cfg, seed=seed), "epoch": epoch}
        for arm, (kind, cfg, epoch) in plans.items()
    }


def _read_json(path):
    return json.loads(path.read_text())


def _scene_sets(labels):
    return {split: np.unique(labels["scene"][labels["train"] == train])
            for split, train in (("train", True), ("validation", False))}


def _episode_ids(index):
    values = np.array([row["episode_id"] for row in index["episodes"]])
    if len(np.unique(values)) != len(values):
        raise ValueError("duplicate episode in pooled index")
    return values


def _legacy_rows(labels, selected, episode_ids):
    return sorted(zip(
        episode_ids[labels["episode"][selected]].tolist(),
        labels["end"][selected].tolist(),
        labels["target"][selected].tolist(),
        strict=True,
    ))


RELEASE_SCENE_COUNTS = ((700, 30), (3000, 300))


def verify_membership(index, labels, legacy_index, legacy_labels, *, expected=None):
    old, new = _scene_sets(legacy_labels), _scene_sets(labels)
    if expected is None:
        expected = RELEASE_SCENE_COUNTS
    if (tuple(map(len, old.values())), tuple(map(len, new.values()))) != expected:
        raise ValueError("unexpected development scene counts")
    if any(not np.isin(old[split], new[split]).all() for split in old):
        raise ValueError("expanded split does not preserve legacy membership")
    legacy = np.isin(labels["scene"], np.concatenate(list(old.values())))
    known = (labels["current"] >= 0) & (labels["future"] >= 0) & (labels["target"] >= 0)
    old_known = ((legacy_labels["current"] >= 0) & (legacy_labels["future"] >= 0)
                 & (legacy_labels["target"] >= 0))
    if _legacy_rows(labels, legacy & known, _episode_ids(index)) != _legacy_rows(
        legacy_labels, old_known, _episode_ids(legacy_index)
    ):
        raise ValueError("legacy matched labels disagree by episode ID, endpoint or target")
    if np.any(labels["future"][known] - labels["current"][known] != 4):
        raise ValueError("matched features do not have the exact four-stride offset")
    return legacy


def _cohort_availability(labels, legacy, window_outcome):
    coverage = {}
    has_future = labels["future"] >= 0
    for split, train in (("train", True), ("validation", False)):
        for cohort, old in (("legacy", True), ("added", False)):
            subset_mask = (labels["train"] == train) & (legacy == old)
            by_outcome = {}
            for outcome in np.unique(window_outcome[subset_mask]):
                selected = subset_mask & (window_outcome == outcome)
                by_label = {}
                for code, label in zip((0, 1, 2, -1), CLASSES, strict=True):
                    mask = selected & (labels["target"] == code)
                    by_label[label] = {
                        "available": int((mask & has_future).sum()),
                        "missing": int((mask & ~has_future).sum()),
                    }
                by_outcome[outcome] = by_label
            coverage[f"{split}_{cohort}"] = by_outcome
    return coverage


def load_data(args, device):
    paths = {key: args.release / name for key, name in DATA_FILES.items()}
    hashes = {key: getattr(args, f"{key}_sha256") for key in paths}
    for key, path in paths.items():
        _verify(path, hashes[key])
    index = _read_json(paths["index"])
    events = _read_json(paths["events"])
    audit = _read_json(paths["audit"])
    for key, field in (("index", "pooled_index_sha256"), ("events", "events_sha256"), ("labels", "labels_sha256")):
        if audit[field] != hashes[key]:
            raise ValueError(f"B-scale release audit does not bind {field}")
    if audit["plan_sha256"] != index["plan_sha256"]:
        raise ValueError("B-scale audit and index reference different plans")
    rebuilt, coverage = build_labels(events, index, horizon_frames=40)
    with np.load(paths["labels"], allow_pickle=False) as source:
        if set(source.files) != set(rebuilt):
            raise ValueError("expanded label fields differ from build_labels")
        for key in rebuilt:
            np.testing.assert_array_equal(source[key], rebuilt[key], err_msg=f"B-scale labels differ in {key}")
    legacy_index = args.legacy_pooled / "index.json"
    legacy_labels = args.legacy_pilot / "labels.npz"
    _verify(legacy_index, POOLED_INDEX_SHA256)
    _verify(legacy_labels, LABELS_SHA256)
    with np.load(legacy_labels, allow_pickle=False) as archive:
        old = dict(archive)
    for split, ids in _scene_sets(old).items():
        if sorted(audit["legacy_scene_ids"][split]) != [f"goal2-scene-{key:04d}" for key in ids]:
            raise ValueError(f"B-scale audit legacy scene IDs differ for {split}")
    legacy = verify_membership(index, rebuilt, _read_json(legacy_index), old)
    by_episode = {row["episode_id"]: _first_terminal(row)[0] for row in events["episodes"]}
    event_names = np.asarray([by_episode[key].subtype if by_episode[key] else "censored"
                              for key in _episode_ids(index)])
    window_outcome = event_names[rebuilt["episode"]]
    coverage["cohort_label_availability"] = _cohort_availability(rebuilt, legacy, window_outcome)

    features = _load_features(paths["index"].parent, index["representations"], "global")
    train, validation = _matched_rows(features, rebuilt)
    splits = {
        "train_legacy": train[legacy[train]],
        "train_expanded": train,
        "validation_legacy": validation[legacy[validation]],
        "validation_added": validation[~legacy[validation]],
        "validation_all": validation,
    }
    legacy_scenes = _scene_sets(old)
    expected = {
        split: np.asarray(sorted({int(episode["group_id"].rsplit("-", 1)[1])
                                  for episode in index["episodes"] if episode["split"] == split}))
        for split in ("train", "validation")
    }
    expected_scenes = {
        "train_legacy": legacy_scenes["train"],
        "train_expanded": expected["train"],
        "validation_legacy": legacy_scenes["validation"],
        "validation_added": np.setdiff1d(expected["validation"], legacy_scenes["validation"]),
        "validation_all": expected["validation"],
    }
    coverage["eval_subsets"] = {}
    for name, rows in splits.items():
        observed = np.unique(rebuilt["scene"][rows])
        promised = expected_scenes[name]
        missing = np.setdiff1d(promised, observed).tolist()
        extra = np.setdiff1d(observed, promised).tolist()
        if missing or extra:
            raise ValueError(f"{name} matched scene coverage gap: {missing=} {extra=}")
        counts = np.bincount(rebuilt["target"][rows], minlength=len(Target))
        if (counts == 0).any():
            raise ValueError(f"{name} must contain all three matched classes")
        coverage["eval_subsets"][name] = {
            "windows": len(rows), "target_counts": counts.tolist(),
            "scene_ids": observed.tolist(), "expected_scene_ids": promised.tolist(),
            "missing_scene_ids": missing, "unexpected_scene_ids": extra,
        }
    train = splits["train_legacy"] if args.condition == "legacy" else train
    selected = np.concatenate((train, validation))
    current, future = rebuilt["current"][selected], rebuilt["future"][selected]
    raw = {
        "x": _copy_features(features, current, device),
        "future": _copy_features(features, future, device),
        "grid": None, "training_rows": train,
        "y": torch.as_tensor(rebuilt["target"][selected], dtype=torch.long, device=device),
        "train": torch.as_tensor(rebuilt["train"][selected], dtype=torch.bool, device=device),
    }
    endpoints = rebuilt["end"][validation]
    membership = {
        "row": validation, "scene": rebuilt["scene"][validation],
        "episode_id": _episode_ids(index)[rebuilt["episode"][validation]],
        "end": endpoints, "future_end": endpoints + 40, "target": rebuilt["target"][validation],
        "legacy": legacy[validation],
    }
    input_hashes = {
        **hashes, "global": index["representations"]["global"]["sha256"],
        "legacy_index": POOLED_INDEX_SHA256, "legacy_labels": LABELS_SHA256,
    }
    return raw, membership, coverage, input_hashes


def membership_digest(membership):
    sha = hashlib.sha256()
    for key in MEMBERSHIP:
        values = np.ascontiguousarray(membership[key])
        sha.update(repr((key, values.dtype.str, values.shape)).encode())
        sha.update(values.tobytes())
    return sha.hexdigest()


def replay_scores(path, config, result, expected_membership=None):
    """Verify stored IDs and independently score all classifier probabilities."""
    archive_path = path / "validation.npz"
    _verify(archive_path, result["validation_sha256"])
    train_path = path / "training-rows.npy"
    _verify(train_path, result["training_rows_sha256"])
    rows = np.load(train_path, allow_pickle=False)
    if rows.dtype.kind not in "iu" or rows.ndim != 1 or len(rows) != config["training_windows"]:
        raise ValueError(f"invalid training row archive at {path}")
    if len(rows) == 0 or rows[0] < 0 or (np.diff(rows) <= 0).any():
        raise ValueError(f"training row IDs must be unique and ascending at {path}")
    if config["training_rows_sha256"] != result["training_rows_sha256"]:
        raise ValueError(f"training row digests disagree at {path}")
    counts = np.asarray(config["training_counts"])
    if counts.shape != (len(Target),) or (counts <= 0).any() or counts.sum() != len(rows):
        raise ValueError(f"invalid training class counts at {path}")
    weights = (len(rows) / (len(Target) * counts)).astype(np.float32)
    with np.load(archive_path, allow_pickle=False) as archive:
        membership = {key: archive[key] for key in MEMBERSHIP}
        n = len(membership["row"])
        if (
            not n or len(np.unique(membership["row"])) != n
            or any(value.shape != (n,) for value in membership.values())
            or not np.array_equal(np.unique(membership["scene"]), config["validation_scenes"])
            or np.any(membership["future_end"] - membership["end"] != config["horizon_frames"])
            or np.intersect1d(rows, membership["row"]).size
            or membership_digest(membership) != config["validation_membership_sha256"]
        ):
            raise ValueError(f"invalid validation membership at {path}")
        if expected_membership is not None:
            for key in MEMBERSHIP:
                np.testing.assert_array_equal(membership[key], expected_membership[key], err_msg=key)
        target = membership["target"]
        predictions = {}
        for arm in ARMS[config["condition"]]:
            prob = archive[arm]
            if (
                prob.shape != (n, len(Target)) or not np.isfinite(prob).all()
                or np.any((prob < 0) | (prob > 1))
                or not np.allclose(prob.sum(1), 1, atol=1e-6, rtol=0)
            ):
                raise ValueError(f"invalid {arm} probabilities at {path}")
            decisions = prob.argmax(axis=1)
            metrics = stream_classification_metrics(target, decisions)
            logged = result[arm]["validation"]
            expected = {
                "macro_f1": metrics["macro_f1"], "balanced_accuracy": metrics["balanced_accuracy"],
                "failure_precision": metrics["precision"][Target.FAIL],
                "failure_recall": metrics["recall"][Target.FAIL],
            }
            for key, value in expected.items():
                np.testing.assert_allclose(logged[key], value, atol=1e-12, rtol=0, err_msg=f"{path}/{arm}/{key}")
            sample_weights = weights[target].astype(np.float64)
            target_probability = prob[np.arange(n), target].astype(np.float64)
            if np.any(target_probability <= 0):
                raise ValueError(f"zero target probability prevents loss replay at {path}/{arm}")
            loss = np.average(-np.log(target_probability), weights=sample_weights)
            np.testing.assert_allclose(logged["loss"], loss, atol=1e-6, rtol=1e-5, err_msg=f"{path}/{arm}/loss")
            predictions[arm] = decisions
    return membership, predictions


def verify_epochs(path, config, result):
    """Check every curve, selected epoch and optimizer budget against the frozen plan."""
    expected_profiles = profiles(config["condition"], config["seed"])
    if config["profiles"] != expected_profiles or config["horizon_frames"] != 40:
        raise ValueError(f"archived fit does not match the frozen profiles at {path}")
    qualifying = config["qualify"]
    for arm, spec in expected_profiles.items():
        epochs = 1 if qualifying else spec["epoch"]
        batch = spec["cfg"]["batch"]
        updates = 1 if qualifying else (config["training_windows"] + batch - 1) // batch
        records = [_read_json_line(line) for line in (path / f"{arm}.jsonl").read_text().splitlines()]
        saved = result[arm]
        if (
            [row["epoch"] for row in records] != list(range(1, epochs + 1))
            or saved["epoch"] != epochs or saved["metrics"] != records[-1]
            or saved["optimizer_updates"] != epochs * updates
        ):
            raise ValueError(f"archived epochs, history or update count differ at {path}/{arm}")


def _read_json_line(line):
    record = json.loads(line)
    if any(not isinstance(value, (float, int)) or not np.isfinite(value) for value in record.values()):
        raise ValueError("archived training curve contained a nonfinite metric")
    return record


def _qualification_batch(data, batch_size):
    return tuple(value[:batch_size] if value is not None else None for value in data)


def fit_condition(raw, config, membership, output, log, *, qualify=False):
    device = raw["x"].device
    data = standardize(raw, raw["train"])
    train = data["train"]
    validation = ~train
    plans = config["profiles"]
    params = {}
    outcomes = {}
    probabilities = dict(membership)
    torch.save({"mean": data["mean"].cpu(), "scale": data["scale"].cpu()}, output / "norm.pt")

    def run_component(arm, second=None, predictor=False):
        spec = plans[arm]
        model = make_model(spec["kind"], spec["cfg"], device)
        params[arm] = sum(param.numel() for param in model.parameters())
        initial = [p.detach().clone() for p in model.parameters()] if qualify else None
        epochs = 1 if qualify else spec["epoch"]
        train_data = subset(data, train, second, predictor)
        if qualify:
            train_data = _qualification_batch(train_data, spec["cfg"]["batch"])
        val_data = subset(data, validation, second, predictor)
        with (output / f"{arm}.jsonl").open("x") as stream:
            def record(row):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                log({f"{config['condition']}/{arm}/{name}": value for name, value in row.items()})
            before = datetime.now(timezone.utc)
            epoch, history = fit(
                model, train_data, val_data, spec["cfg"], predictor=predictor,
                epochs=epochs, fixed=True, log=record,
            )
        if qualify and all(torch.equal(old, new) for old, new in zip(initial, model.parameters(), strict=True)):
            raise ValueError(f"{arm} did not update parameters")
        outcomes[arm] = {
            "epoch": epoch, "parameters": params[arm], "metrics": history[-1],
            "optimizer_updates": epochs * ((len(train_data[0]) - 1) // spec["cfg"]["batch"] + 1),
            "fit_wall_seconds": (datetime.now(timezone.utc) - before).total_seconds(),
        }
        if not qualify:
            torch.save({**outcomes[arm], "state": model.state_dict()}, output / f"{arm}.pt")
        return model.eval().requires_grad_(False)

    predictor = run_component("predictor", predictor=True)
    predicted = predict(predictor, data, torch.ones_like(train))
    error = predicted[validation] - data["future"][validation]
    copy_error = data["x"][validation] - data["future"][validation]
    outcomes["reconstruction"] = {
        label: {"standardized_mse": err.square().mean().item(),
                "raw_mse": (err * data["scale"]).square().mean().item()}
        for label, err in (("predictor", error), ("copy_current", copy_error))
    }
    weights = class_weights(data["y"][train])
    for role in ARMS[config["condition"]]:
        second = {"duplicate": data["x"], "forecast": predicted, "oracle": data["future"], "direct": None}[role]
        model = run_component(role, second)
        metrics, values = score(model, subset(data, validation, second), weights)
        outcomes[role]["validation"] = metrics
        probabilities[role] = values.cpu().numpy()
    np.savez_compressed(output / "validation.npz", **probabilities)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=CONDITIONS)
    for name in ("release", "legacy_pilot", "legacy_pooled", "output"):
        parser.add_argument(name, type=Path)
    for key in DATA_FILES:
        parser.add_argument(f"--{key}-sha256", required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--qualification-sha256")
    parser.add_argument("--h2-proof", type=Path)
    parser.add_argument("--h2-proof-sha256")
    args = parser.parse_args()
    if not args.qualify and (args.qualification is None or args.qualification_sha256 is None):
        parser.error("a verified --qualification directory and --qualification-sha256 are required for fitting")
    if args.condition == "large" and (args.h2_proof is None or args.h2_proof_sha256 is None):
        parser.error("H3 requires --h2-proof and --h2-proof-sha256 from successful H2 replay")
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        parser.error("the worker must admit exactly one visible GPU")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    raw, membership, coverage, hashes = load_data(args, device)
    config = {
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "device": str(device), "torch": str(torch.__version__), "seed": args.seed,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "inputs": {name: str(getattr(args, name).resolve()) for name in ("release", "legacy_pilot", "legacy_pooled")},
        "condition": args.condition, "qualify": args.qualify, "input_hashes": hashes,
        "training_scenes": coverage["eval_subsets"][f"train_{'legacy' if args.condition == 'legacy' else 'expanded'}"]["scene_ids"],
        "validation_scenes": coverage["eval_subsets"]["validation_all"]["scene_ids"],
        "horizon_frames": 40, "profiles": profiles(args.condition, args.seed), "selection": "fixed final epoch",
        "training_windows": len(raw["training_rows"]),
        "training_counts": coverage["eval_subsets"][f"train_{'legacy' if args.condition == 'legacy' else 'expanded'}"]["target_counts"],
        "validation_membership_sha256": membership_digest(membership),
    }
    train_archive = BytesIO()
    np.save(train_archive, raw["training_rows"].astype(np.int64))
    train_bytes = train_archive.getvalue()
    config["training_rows_sha256"] = hashlib.sha256(train_bytes).hexdigest()
    if args.condition == "large":
        from .bottle_scale_followups_summary import verify_h2_proof
        verify_h2_proof(args.h2_proof, args.h2_proof_sha256, config)
        config["h2_proof_sha256"] = args.h2_proof_sha256
    if not args.qualify:
        proof = args.qualification / "qualified.json"
        _verify(proof, args.qualification_sha256)
        qualified = _read_json(args.qualification / "config.json")
        expected = json.loads(json.dumps({**config, "qualify": True}))
        if qualified != expected:
            raise ValueError("qualification used different source, data, device or settings")
        qualified_result = _read_json(proof)
        verify_epochs(args.qualification, qualified, qualified_result)
        replay_scores(args.qualification, qualified, qualified_result, membership)
        config["qualification_sha256"] = args.qualification_sha256
    args.output.mkdir(parents=True)
    save_json(args.output / "config.json", config)
    save_json(args.output / "coverage.json", coverage)
    (args.output / "training-rows.npy").write_bytes(train_bytes)
    if args.qualify:
        result = fit_condition(raw, config, membership, args.output, lambda _: None, qualify=True)
        result["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        result["validation_sha256"] = digest(args.output / "validation.npz")
        result["training_rows_sha256"] = config["training_rows_sha256"]
        verify_epochs(args.output, config, result)
        replay_scores(args.output, config, result, membership)
        save_json(args.output / "qualified.json", result)
    else:
        import wandb

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        name = f"forecast-mlp-bottle-h40-scale-{args.condition}-seed{args.seed}-{stamp}"
        with wandb.init(entity="cv-final-project", project="libero-forecasting", name=name,
                        config=config, dir=str(args.output.resolve())) as run:
            print(run.url, flush=True)
            result = fit_condition(raw, config, membership, args.output, run.log)
            result["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            result["wandb_url"] = run.url
            result["validation_sha256"] = digest(args.output / "validation.npz")
            result["training_rows_sha256"] = config["training_rows_sha256"]
            verify_epochs(args.output, config, result)
            replay_scores(args.output, config, result, membership)
            run.log({
                f"{args.condition}/reconstruction/{arm}/{metric}": value
                for arm, metrics in result["reconstruction"].items() for metric, value in metrics.items()
            })
            save_json(args.output / "results.json", result)
    print("SUCCESS", flush=True)


if __name__ == "__main__":
    main()
