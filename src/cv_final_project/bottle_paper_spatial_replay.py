"""Restore matched spatial normalization and replay development validation only."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn

from . import bottle_stream_fit as stream
from .bottle_paper_preflight import DevelopmentFiles, MATCHED, POOLED, ROOT, SEEDS, cohort, match_archive
from .bottle_stream_direct import _DirectClassifier, _evaluate as evaluate_direct
from .bottle_stream_predictors import GRID_SIZE, make_predictor
from .stream_tune_data import _load_features

PREFLIGHT = ROOT / "cv-bottle-paper-freeze.Tpz9tb/outputs/preflight-corrected.json"
PREFLIGHT_SHA = "f96eaa89f1dc6b59d4384efef9909c456b7c82367bf2d3415d67dc32c2bcdc20"


def restore_inputs(files, labels, train, val, index):
    outputs = {}
    stats = {}
    # These two files are the only feature payloads read. The pinned index
    # binds their exact names, dimensions and full byte hashes.
    for representation, filename in (("global", "global.npy"), ("4x4", "spatial_4x4.npy")):
        published = index["representations"][representation]
        path = ROOT / POOLED / filename
        if published["path"] != filename or any(current.is_symlink()
            for current in (path, path.parent, path.parent.parent, path.parent.parent.parent)):
            raise ValueError(f"unexpected development feature location: {filename}")
        data = _load_features(files.root / POOLED, index["representations"], representation)
        if data.shape != tuple(published["shape"]) or data.dtype != np.float32:
            raise ValueError(f"development feature dimensions changed: {filename}")
        mean, scale = stream._normalization(data, labels["current"][train])
        stats[representation] = (mean, scale)
        outputs[representation] = stream._standardize(data, labels["current"][val], mean, scale)
        if representation == "global":
            outputs["future"] = stream._standardize(data, labels["future"][val], mean, scale)
    grid = outputs["4x4"].reshape(len(outputs["global"]), GRID_SIZE, stream.FEATURE_DIM)
    return outputs["global"], grid, outputs["future"], stats


def bound_checkpoint(files, prior, relative):
    path = files.pin(relative, prior[str(relative)]["sha256"])
    return torch.load(path, map_location="cpu", weights_only=True)


def selected_models(files, prior, seed, norm):
    direct_folder = MATCHED / f"direct-{seed}"
    future_folder = MATCHED / f"transformer-{seed}"
    direct = _DirectClassifier(seed)
    checkpoint = bound_checkpoint(files, prior, direct_folder / "direct.pt")
    direct.load_state_dict(checkpoint["model_state_dict"])
    predictor = make_predictor("transformer")
    checkpoint = bound_checkpoint(files, prior, future_folder / "checkpoint.pt")
    predictor.load_state_dict(checkpoint["model_state_dict"])
    checkpoint = bound_checkpoint(files, prior, future_folder / "transfer_fresh.pt")
    for k, tensor in zip(("mean", "scale"), norm, strict=True):
        np.testing.assert_array_equal(checkpoint[k].numpy(), tensor, err_msg=k)
    head = nn.Sequential(
        nn.Linear(2 * stream.FEATURE_DIM, stream.HIDDEN_DIM, device="cpu"),
        nn.GELU(), nn.Dropout(stream.DROPOUT),
        nn.Linear(stream.HIDDEN_DIM, stream.CLASSES, device="cpu"),
    )
    head.load_state_dict(checkpoint["model_state_dict"])
    return direct.eval(), predictor.eval(), head.eval()


@torch.no_grad()
def replay(files, prior, meta, x, grid, future, norm, target, weights, validation_offset):
    methods = {"direct": {}, "forecast": {}}
    predictions = {}
    for seed in SEEDS:
        print(f"Replaying matched spatial seed {seed}", flush=True)
        direct_folder = MATCHED / f"direct-{seed}"
        future_folder = MATCHED / f"transformer-{seed}"
        direct, predictor, head = selected_models(files, prior, seed, norm)
        direct_score, direct_prob = evaluate_direct(direct, x, grid, target, weights)
        predicted = torch.cat([predictor.predict(x[rows], grid[rows].float())
                               for rows in stream._batches(torch.arange(len(x)))])
        forecast_score, forecast_prob = stream._evaluate(head, (x, predicted), target, weights)
        archived_features = np.load(ROOT / future_folder / "predicted.npy", mmap_mode="r")
        archived_features = archived_features[validation_offset:validation_offset + len(x)]
        error = float(np.abs(predicted.numpy() - archived_features).max())
        np.testing.assert_allclose(predicted.numpy(), archived_features, rtol=1e-5, atol=1e-5)
        forecast_score["prediction_archive_max_abs"] = error
        forecast_score["mse"] = float((predicted - future).square().mean())
        for arm, folder, metric, prob in (
            ("direct", direct_folder, direct_score, direct_prob),
            ("forecast", future_folder, forecast_score, forecast_prob),
        ):
            result_rel = folder / "results.json"
            published = files.read(result_rel, prior[str(result_rel)]["sha256"])
            archive_rel = folder / "validation.npz"
            with files.array(archive_rel, prior[str(archive_rel)]["sha256"]) as archive:
                match_archive(archive, meta)
                np.testing.assert_array_equal(prob.argmax(1), archive["fresh"])
            for key in ("macro_f1", "weighted_loss"):
                np.testing.assert_allclose(metric[key], published["fresh"]["validation"][key],
                                           rtol=1e-5, atol=1e-6)
            if arm == "forecast":
                np.testing.assert_allclose(metric["mse"], published["forecast"]["validation_mse"],
                                           rtol=1e-5, atol=1e-6)
            methods[arm][str(seed)] = metric
            predictions[f"{arm}_{seed}"] = prob
    return methods, predictions


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prior_bytes = PREFLIGHT.read_bytes()
    if hashlib.sha256(prior_bytes).hexdigest() != PREFLIGHT_SHA:
        raise ValueError("expected the approved development-only preflight receipt")
    prior = json.loads(prior_bytes)["files"]
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    files = DevelopmentFiles(ROOT)
    labels, train, val, _, meta, index, _ = cohort(files)
    x, grid, future, stats = restore_inputs(files, labels, train, val, index)
    target = torch.from_numpy(meta["target"])
    weights = torch.from_numpy((train.sum() / (3 * np.bincount(labels["target"][train]))).astype(np.float32))
    args.output.mkdir(parents=True, exist_ok=False)
    normalizer = args.output / "train-normalizers.npz"
    np.savez_compressed(normalizer, global_mean=stats["global"][0], global_scale=stats["global"][1],
                        grid_mean=stats["4x4"][0], grid_scale=stats["4x4"][1],
                        train_current_row=labels["current"][train])
    results, predictions = replay(files, prior, meta, x, grid, future, stats["global"], target,
                                  weights, int(train.sum()))
    with normalizer.open("rb") as stream_file:
        normalization_sha = hashlib.file_digest(stream_file, "sha256").hexdigest()
    np.savez_compressed(args.output / "validation-replay.npz", **meta, **predictions)
    result = dict(
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        scope="development cached features only; no release",
        preflight_sha256=PREFLIGHT_SHA, seeds=SEEDS, torch=str(torch.__version__), numpy=np.__version__,
        train_windows=int(train.sum()), validation_windows=len(target),
        validation_scenes=len(np.unique(meta["scene"])), selection="archived selected epochs",
        representation_hashes_verified={name: info["sha256"]
                                        for name, info in index["representations"].items()},
        normalizer_sha256=normalization_sha, results=results, files=files.verified)
    with (args.output / "results.json").open("x") as data:
        json.dump(result, data, allow_nan=False, indent=2)
        data.write("\n")


if __name__ == "__main__":
    main()
