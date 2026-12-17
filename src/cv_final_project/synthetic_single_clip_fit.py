"""Fit the prespecified SYN-R1 models and score their frozen checkpoints."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .motion_baselines import image_centroids
from .synthetic_single_clip import (
    AUX_WEIGHT, BATCH_SIZE, EPOCHS, PATIENCE, SEED, SPLITS, membership,
    prepare_split, publish, verified_manifest,
)

PIXEL_SCALE = 79.0
HEAD_LR = 0.001
BACKBONE_LR = 0.0001
WEIGHT_DECAY = 0.0001
VARIANTS = ("direct", "joint", "resnet18")


class Forecast(nn.Module):
    """The optional future head shares features but never receives future input."""

    def __init__(self, variant, backbone=None):
        super().__init__()
        self.backbone = backbone
        self.shared = nn.Sequential(nn.Linear(512 if backbone is not None else 1024, 512),
                                    nn.GELU(), nn.Linear(512, 256), nn.GELU())
        self.xy = nn.Linear(256, 2)
        self.future = nn.Linear(256, 1024) if variant == "joint" else None
        if backbone is not None:
            self.register_buffer("image_mean", torch.tensor([.485, .456, .406])[None, :, None, None])
            self.register_buffer("image_std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, inputs):
        if self.backbone is not None:
            inputs = (inputs.float() / 255 - self.image_mean) / self.image_std
            inputs = self.backbone(inputs)
        features = self.shared(inputs)
        return self.xy(features).sigmoid(), self.future(features) if self.future is not None else None


def build_model(variant, *, pretrained):
    if variant == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        backbone.fc = nn.Identity()
        return Forecast(variant, backbone)
    return Forecast(variant)


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_split(output, entry, split, *, auxiliary):
    path = output / entry["file"]
    if file_digest(path) != entry["sha256"] or entry["examples"] != SPLITS[split]:
        raise ValueError(f"Unexpected cache identity for {split}")
    with np.load(path, allow_pickle=False) as values:
        arrays = dict(values)
    n = entry["examples"]
    for key, shape in (("observed", (n, 1024)), ("image", (n, 3, 80, 80)),
                       ("pixel_xy", (n, 2)), ("future", (n, 1024) if auxiliary else (0,))):
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Unexpected {split} array {key}")
    return arrays


def gpu_tensors(arrays, variant):
    key = "image" if variant == "resnet18" else "observed"
    future = arrays["future"] if variant == "joint" and len(arrays["future"]) else None
    return (torch.as_tensor(arrays[key], device="cuda:0"),
            torch.as_tensor(arrays["pixel_xy"] / PIXEL_SCALE, device="cuda:0"),
            torch.as_tensor(future, device="cuda:0") if future is not None else None)


def epoch_pass(model, data, order, optimizer=None):
    """Aggregate metrics per example and return ordered normalized XY predictions."""
    inputs, xy, future = data
    model.train(optimizer is not None)
    totals = []
    predictions = []
    with torch.set_grad_enabled(optimizer is not None):
        for batch in order.split(BATCH_SIZE):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            prediction, aux_prediction = model(inputs[batch])
            coordinate_loss = F.mse_loss(prediction, xy[batch], reduction="none").mean(dim=1)
            pixel_error = torch.linalg.vector_norm(prediction - xy[batch], dim=1) * PIXEL_SCALE
            terms = [coordinate_loss, pixel_error]
            loss = coordinate_loss
            if future is not None:
                aux_loss = F.mse_loss(aux_prediction, future[batch], reduction="none").mean(dim=1)
                terms.append(aux_loss)
                loss = loss + AUX_WEIGHT * aux_loss
            if optimizer is not None:
                loss.mean().backward()
                optimizer.step()
            predictions.append(prediction.detach())
            totals.append(torch.stack([loss, *terms], dim=1).detach())
    averages = torch.cat(totals).mean(dim=0).cpu().tolist()
    if not np.isfinite(averages).all():
        raise ValueError("Nonfinite loss or error")
    metrics = dict(zip(("loss", "xy_mse", "error_px", "aux_mse"), averages))
    return metrics, torch.cat(predictions).cpu().numpy()


def fit_variant(variant, train, validation, output, config):
    import wandb

    torch.manual_seed(SEED)
    shuffle = torch.Generator().manual_seed(SEED)
    model = build_model(variant, pretrained=True).to("cuda:0")
    parameters = [
        {"params": [param for name, param in model.named_parameters() if not name.startswith("backbone.")],
         "lr": HEAD_LR},
    ]
    if model.backbone is not None:
        parameters.append({"params": model.backbone.parameters(), "lr": BACKBONE_LR})
    optimizer = torch.optim.AdamW(parameters, weight_decay=WEIGHT_DECAY)
    train = gpu_tensors(train, variant)
    validation = gpu_tensors(validation, variant)
    val_order = torch.arange(len(validation[0]), device="cuda:0")
    with wandb.init(entity="cv-final-project", project="synthetic-forecasting", mode="online",
                    dir=output, name=f"train-{variant}-synthetic-syn-r1-seed{SEED}-{output.name}",
                    config={**config, "variant": variant, "epoch_cap": EPOCHS[variant]}) as run:
        best = None
        history = []
        checkpoint = output / f"{variant}.pt"
        for epoch in range(1, EPOCHS[variant] + 1):
            order = torch.randperm(len(train[0]), generator=shuffle).to("cuda:0")
            training, _ = epoch_pass(model, train, order, optimizer)
            validation_metrics, _ = epoch_pass(model, validation, val_order)
            row = {"epoch": epoch, "train": training, "validation": validation_metrics}
            history.append(row)
            publish(output / f"{variant}-history.json", history)
            run.log({"epoch": epoch, **{f"train/{name}": value for name, value in training.items()},
                     **{f"validation/{name}": value for name, value in validation_metrics.items()}})
            print(f"{variant} epoch {epoch}: {validation_metrics}", flush=True)
            if best is None or validation_metrics["error_px"] < best["validation"]["error_px"]:
                best = row
                torch.save(model.state_dict(), checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)
            if epoch - best["epoch"] >= PATIENCE:
                break
        run.summary["selected_epoch"] = best["epoch"]
        run.summary["selected_validation_error_px"] = best["validation"]["error_px"]
        return {**best, "epochs_run": epoch, "checkpoint": checkpoint.name,
                "checkpoint_sha256": file_digest(checkpoint), "wandb_url": run.url}


def fit(output, checkpoint_digest):
    with (output / "fit-start.json").open("x") as handle:
        json.dump({"seed": SEED, "variants": VARIANTS}, handle)
    cache_path = output / "development-cache.json"
    development = json.loads(cache_path.read_text())
    train, val = (load_split(output, development["split_files"][split], split, auxiliary=True)
                  for split in ("train", "validation"))
    config = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "development_cache_sha256": file_digest(cache_path), "batch_size": BATCH_SIZE,
              "seed": SEED, "aux_weight": AUX_WEIGHT, "head_lr": HEAD_LR,
              "backbone_lr": BACKBONE_LR, "weight_decay": WEIGHT_DECAY, "patience": PATIENCE,
              "cache": development, "split_counts": SPLITS, "resnet18_imagenet_sha256": checkpoint_digest,
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
              "packages": {name: version(name) for name in ("torch", "torchvision", "wandb", "numpy")}}
    selections = {variant: fit_variant(variant, train, val, output, config) for variant in VARIANTS}
    publish(output / "selections.json", {"config": config, "selections": selections})


def bootstrap_paired(deltas, *, draws=10_000, seed=SEED):
    if deltas.ndim != 1 or len(deltas) < 2 or not np.isfinite(deltas).all():
        raise ValueError("Expected finite paired deltas for at least two trajectories")
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, draws, 256):
        indexes = rng.integers(len(deltas), size=(min(256, draws - start), len(deltas)))
        means.extend(deltas[indexes].mean(axis=1))
    return np.percentile(means, [2.5, 97.5]).tolist()


def persistence(images):
    return image_centroids(images[:, :1])


def score(source, legacy, output, selection_sha):
    seal = verified_manifest(output / "selections.json", selection_sha)
    selections = seal["selections"]
    if set(selections) != set(VARIANTS):
        raise ValueError("All three prespecified selections must be frozen")
    for variant, chosen in selections.items():
        history = json.loads((output / f"{variant}-history.json").read_text())
        best = min(history, key=lambda row: row["validation"]["error_px"])
        if any(chosen[key] != value for key, value in best.items()):
            raise ValueError("Frozen selection does not match the minimum validation error")
        if file_digest(output / chosen["checkpoint"]) != chosen["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint differs from the seal")
    with (output / "test-release.json").open("x") as handle:
        json.dump({"selections_sha256": selection_sha, "split": "test"}, handle)
    rows = membership(source, legacy)
    entry = prepare_split(source, legacy, output, rows, "test")
    data = load_split(output, entry, "test", auxiliary=False)
    xy = data["pixel_xy"]
    predictions = {"persistence": persistence(data["image"])}
    order = torch.arange(len(xy), device="cuda:0")
    for variant, chosen in selections.items():
        model = build_model(variant, pretrained=False).to("cuda:0")
        state = torch.load(output / chosen["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        _, normalized = epoch_pass(model, gpu_tensors(data, variant), order)
        predictions[variant] = normalized * PIXEL_SCALE
    errors = {variant: np.linalg.norm(pixels.astype(np.float64) - xy, axis=1)
              for variant, pixels in predictions.items()}
    deltas = errors["joint"] - errors["direct"]
    result = {"selections_sha256": selection_sha, "scope": "fixed single-seed test",
              "test_cache": entry, "test_mean_error_pixels": {
                  variant: values.mean() for variant, values in errors.items()},
              "joint_minus_direct_pixels": deltas.mean(),
              "joint_minus_direct_bootstrap_95_percent": bootstrap_paired(deltas)}
    with (output / "test-predictions.npz").open("xb") as handle:
        np.savez(handle, sample_id=data["sample_id"], trajectory_id=data["trajectory_id"],
                 target_xy=xy, **predictions)
    result["test_predictions_sha256"] = file_digest(output / "test-predictions.npz")
    publish(output / "results.json", result)
    plot_example(output, data["image"], xy, predictions)
    return result


def plot_example(output, images, targets, predictions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6), layout="constrained")
    for index, ax in enumerate(axes):
        ax.imshow(images[index, 0], cmap="gray", vmin=0, vmax=255)
        ax.scatter(*targets[index], c="white", marker="+", label="Frame 99 target", s=100)
        for variant, color, marker in (("persistence", "#E69F00", "x"),
                                       ("resnet18", "#56B4E9", "o"),
                                       ("direct", "#009E73", "s"),
                                       ("joint", "#CC79A7", "^")):
            style = {"color": color} if marker == "x" else {"facecolors": "none", "edgecolors": color}
            ax.scatter(*predictions[variant][index], marker=marker, label=variant, s=80, **style)
        ax.set(title=f"Test trajectory {index:06d}", xlabel="x (px)", ylabel="y (px)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, .5))
    fig.savefig(output / "test-examples.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--seal-sha256")
    parser.add_argument("--imagenet-sha256")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one leased CUDA GPU")
    if args.stage == "fit":
        if not args.imagenet_sha256:
            parser.error("fit requires the ImageNet checkpoint digest")
        fit(args.output, args.imagenet_sha256)
    else:
        if not all((args.source, args.legacy, args.seal_sha256)):
            parser.error("score requires source and legacy manifests and the selected checkpoint seal")
        print(json.dumps(score(args.source, args.legacy, args.output, args.seal_sha256), indent=2))


if __name__ == "__main__":
    main()
