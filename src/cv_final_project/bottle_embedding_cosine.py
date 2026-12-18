"""Replay development-only fit-audit predictors for standardized cosine distance."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_oracle_diagnostics import load_checkpoint, verify_metrics
from .bottle_phase_diagnostics import verify_audit_config
from .bottle_physical import digest, read_json
from .stream_tune import SEEDS, predict, save_json
from .stream_tune_data import LABELS_SHA256, POOLED_INDEX_SHA256, _load_features, _verify


def metrics(prediction, target):
    if prediction.shape != target.shape or not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("invalid embedding arrays")
    prediction64, target64 = prediction.double(), target.double()
    norm = prediction64.norm(dim=1) * target64.norm(dim=1)
    if (norm == 0).any():
        raise ValueError("undefined cosine for a zero-norm window")
    distance = 1 - ((prediction64 * target64).sum(dim=1) / norm).clamp(-1, 1)
    return (prediction - target).square().mean().item(), distance.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pooled", "pilot", "audit", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    index_path, label_path = args.pooled / "index.json", args.pilot / "labels.npz"
    _verify(index_path, POOLED_INDEX_SHA256)
    _verify(label_path, LABELS_SHA256)
    representation = read_json(index_path)["representations"]
    with np.load(label_path, allow_pickle=False) as label_file:
        labels = dict(label_file)
    matched = ~labels["train"] & (labels["target"] >= 0) & (labels["future"] >= 0)
    rows = np.flatnonzero(matched)
    if len(rows) != 1429 or len(np.unique(labels["scene"][rows])) != 30:
        raise ValueError("unexpected fixed validation support")
    np.testing.assert_array_equal(np.bincount(labels["target"][rows]), [849, 352, 228])
    np.testing.assert_array_equal(labels["future"][rows], labels["current"][rows] + 4)
    features = _load_features(args.pooled, representation, "global")
    spatial = _load_features(args.pooled, representation, "4x4")
    raw_x = torch.from_numpy(features[labels["current"][rows]])
    raw_target = torch.from_numpy(features[labels["future"][rows]])
    raw_grid = torch.from_numpy(spatial[labels["current"][rows]]).reshape(len(rows), 16, 1024)
    arrays = {"row": rows, "scene": labels["scene"][rows], "target": labels["target"][rows]}
    evidence = {"source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "torch": torch.__version__, "numpy": np.__version__, "device": "cpu",
                "labels_sha256": LABELS_SHA256, "pooled_index_sha256": POOLED_INDEX_SHA256,
                "pooled_representations": representation, "windows": len(rows), "scenes": 30,
                "seeds": list(SEEDS), "arms": {}}
    persistence = None
    for method in ("mlp", "transformer"):
        folder = args.audit / f"{method}-build"
        verify_audit_config(folder, method)
        norm_path = folder / "norm.pt"
        norm = torch.load(norm_path, map_location=device, weights_only=True)
        x, target = [(value - norm["mean"]) / norm["scale"] for value in (raw_x, raw_target)]
        grid = (raw_grid - norm["grid_mean"]) / norm["grid_scale"] if method == "transformer" else None
        copy_mse, distance = metrics(x, target)
        if persistence is None:
            persistence = (copy_mse, distance)
            arrays["persistence"] = distance
        else:
            np.testing.assert_array_equal(distance, persistence[1])
            assert copy_mse == persistence[0]
        records, distances = [], []
        for seed in SEEDS:
            tag = f"s{seed}"
            archive_path = folder / f"{tag}.npz"
            with np.load(archive_path, allow_pickle=False) as archive:
                for old, new in (("row", "row"), ("scene", "scene"), ("y", "target")):
                    np.testing.assert_array_equal(archive[old], arrays[new])
            record_path = folder / f"{tag}.json"
            record = read_json(record_path)
            model, checkpoint = load_checkpoint(folder, f"{tag}-pred", method, record["predictor"], device)
            if checkpoint["config"]["seed"] != seed or checkpoint["epoch"] != 15:
                raise ValueError("unexpected selected predictor seed or epoch")
            forecast = predict(model, {"x": x, "grid": grid}, torch.ones(len(x), dtype=torch.bool))
            mse, distance = metrics(forecast, target)
            verify_metrics({"mse": mse, "copy_mse": copy_mse},
                           {"mse": record["forecast"]["mse"], "copy_mse": record["copy_mse"]})
            records.append({"seed": seed, "mse": mse, "cosine_distance": float(distance.mean()),
                            "archived_mse": record["forecast"]["mse"], "checkpoint": checkpoint,
                            "record_sha256": digest(record_path), "validation_sha256": digest(archive_path)})
            distances.append(distance)
        arrays[method] = np.stack(distances)
        evidence["arms"][method] = {"normalizer_sha256": digest(norm_path), "config_sha256": digest(folder / "config.json"),
                                     "seed_results": records,
                                     "mean_mse": float(np.mean([r["mse"] for r in records])),
                                     "mean_cosine_distance": float(np.mean([r["cosine_distance"] for r in records])),
                                     "seed_sd_cosine_distance": float(np.std([r["cosine_distance"] for r in records], ddof=1))}
    evidence["arms"]["persistence"] = {"mean_mse": persistence[0], "mean_cosine_distance": float(persistence[1].mean())}
    for arm, expected in (("persistence", 1.1333), ("mlp", .4145), ("transformer", .4212)):
        if round(evidence["arms"][arm]["mean_mse"], 4) != expected:
            raise ValueError(f"{arm} MSE differs from published fit audit")
    args.output.mkdir()
    np.savez(args.output / "rows.npz", **arrays)
    evidence["rows_sha256"] = digest(args.output / "rows.npz")
    save_json(args.output / "results.json", evidence)
    print(json.dumps({name: {k: v for k, v in arm.items() if k.startswith("mean_")} for name, arm in evidence["arms"].items()}, indent=2))


if __name__ == "__main__":
    main()
