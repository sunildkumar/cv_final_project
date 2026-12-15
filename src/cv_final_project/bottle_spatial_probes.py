"""Probe current LIBERO bottle telemetry from aligned frozen V-JEPA 2 embeddings."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED = 2026
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
HIDDEN_DIM = 64
BINS = 16
THREADS = 4
FEATURE_STD_FLOOR = 1e-6
ARMS = tuple((feature, head) for feature in ("pooled", "flattened", "attention")
             for head in ("linear", "mlp"))
CLASSES = ("grasped", "tipped", "supported")
TARGETS = ("object_pos", "gripper_pos", "gripper_opening", "object_rot")
METADATA = ("split", "group_id", "episode_id", "frame")
REGRESSION_SIZE = 16
PRIMARY_METRIC = "bottle_mean_euclidean_cm"


def load_cache(path):
    with np.load(path, allow_pickle=False) as source:
        keys = ("current", "bins", *METADATA, *TARGETS, *CLASSES)
        missing = set(keys) - set(source.files)
        if missing:
            raise ValueError(f"missing cache arrays: {sorted(missing)}")
        data = {key: source[key] for key in keys}

    current = data["current"]
    if current.ndim != 2 or current.shape[1] == 0:
        raise ValueError("current must have shape (rows, embedding_dim)")
    n, dimension = current.shape
    shapes = {
        "bins": (n, BINS, dimension),
        "object_pos": (n, 3),
        "gripper_pos": (n, 3),
        "gripper_opening": (n,),
        "object_rot": (n, 3, 3),
        **{key: (n,) for key in (*METADATA, *CLASSES)},
    }
    for key, shape in shapes.items():
        if data[key].shape != shape:
            raise ValueError(f"{key} must have shape {shape}")
    for key in ("current", "bins", *TARGETS):
        values = data[key]
        if values.dtype.kind != "f" or not np.isfinite(values).all():
            raise ValueError(f"{key} must contain finite floats")
    for key in CLASSES:
        if data[key].dtype.kind != "b":
            raise ValueError(f"{key} must contain booleans")
    for key in ("split", "group_id", "episode_id"):
        values = data[key]
        if values.dtype.kind != "U" or np.any(values == ""):
            raise ValueError(f"{key} must contain nonempty Unicode strings")
    if data["frame"].dtype.kind not in "iu" or np.any(data["frame"] < 0):
        raise ValueError("frame must contain nonnegative integers")
    if set(data["split"]) != {"train", "validation"}:
        raise ValueError("cache must contain train and validation rows only")
    train = data["split"] == "train"
    for key in ("group_id", "episode_id"):
        if np.intersect1d(data[key][train], data[key][~train]).size:
            raise ValueError(f"{key} overlaps train and validation")
    return data


def pack_targets(data):
    regression = np.column_stack((
        data["object_pos"], data["gripper_pos"], data["gripper_opening"],
        data["object_rot"].reshape(-1, 9),
    )).astype(np.float32)
    classes = np.column_stack([data[key] for key in CLASSES])
    return regression, classes


def project_rotation(matrix):
    """Return the nearest proper rotation in Frobenius norm."""
    left, _, right = np.linalg.svd(matrix)
    sign = np.linalg.det(left @ right)
    left[..., :, -1] *= np.where(sign < 0, -1, 1)[..., None]
    return left @ right


def decode_regression(values):
    return {
        "object_pos": values[:, :3],
        "gripper_pos": values[:, 3:6],
        "gripper_opening": values[:, 6],
        "object_rot": project_rotation(values[:, 7:].reshape(-1, 3, 3).astype(np.float64)),
    }


def scores(truth, prediction, classes, decisions, has_both_train_classes):
    object_error = prediction["object_pos"] - truth["object_pos"]
    gripper_error = prediction["gripper_pos"] - truth["gripper_pos"]
    rotation = prediction["object_rot"].astype(np.float64)
    # Normalize the precision of cached truth rotations before calculating angles.
    target_rotation = project_rotation(truth["object_rot"].astype(np.float64))
    cosine = (np.sum(rotation * target_rotation, axis=(-2, -1)) - 1) / 2
    degrees = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    output = {
        PRIMARY_METRIC: float(100 * np.linalg.norm(object_error, axis=1).mean()),
        "gripper_mean_euclidean_cm": float(100 * np.linalg.norm(gripper_error, axis=1).mean()),
        "relative_mean_euclidean_cm": float(
            100 * np.linalg.norm(object_error - gripper_error, axis=1).mean()
        ),
        "gripper_opening_mae_mm": float(
            1000 * np.abs(prediction["gripper_opening"] - truth["gripper_opening"]).mean()
        ),
        "bottle_rotation_mean_geodesic_deg": float(degrees.mean()),
    }
    for index, label in enumerate(CLASSES):
        positive = classes[:, index]
        score = None
        if has_both_train_classes[index] and positive.any() and not positive.all():
            predicted = decisions[:, index]
            score = float((predicted[positive].mean() + (~predicted[~positive]).mean()) / 2)
        output[f"{label}_balanced_accuracy"] = score
    return output


class SpatialProbe(nn.Module):
    def __init__(self, feature, head, embedding_dim):
        super().__init__()
        self.feature = feature
        self.attention = nn.Linear(embedding_dim, 1, bias=False) if feature == "attention" else None
        if self.attention is not None:
            self.bin_bias = nn.Parameter(torch.zeros(BINS))
        width = BINS * embedding_dim if feature == "flattened" else embedding_dim
        output_dim = REGRESSION_SIZE + len(CLASSES)
        if head == "linear":
            self.readout = nn.Linear(width, output_dim)
        else:
            self.readout = nn.Sequential(nn.Linear(width, HIDDEN_DIM), nn.GELU(),
                                         nn.Linear(HIDDEN_DIM, output_dim))

    def forward(self, features):
        if self.attention is not None:
            weights = (self.attention(features).squeeze(-1) + self.bin_bias).softmax(dim=1)
            features = torch.bmm(weights.unsqueeze(1), features).squeeze(1)
        elif self.feature == "flattened":
            features = features.flatten(1)
        prediction = self.readout(features)
        return prediction[:, :REGRESSION_SIZE], prediction[:, REGRESSION_SIZE:]


def class_weights(classes):
    counts = np.stack(((~classes).sum(axis=0), classes.sum(axis=0)))
    present = (counts > 0).sum(axis=0)
    weights = np.zeros(counts.shape, dtype=np.float32)
    np.divide(len(classes), present * counts, out=weights, where=counts > 0)
    return weights


def _loss(regression, logits, targets, classes, weights):
    regression_loss = F.mse_loss(regression, targets)
    bce = F.binary_cross_entropy_with_logits(logits, classes, reduction="none")
    samples = torch.where(classes.bool(), weights[1], weights[0])
    bce_loss = (bce * samples).mean()
    return regression_loss, bce_loss


def feature_stats(values, train):
    """Reduce training activations in batches without copying an entire split."""
    total = np.zeros(values.shape[1:], dtype=np.float64)
    squared = np.zeros_like(total)
    for start in range(0, len(train), BATCH_SIZE):
        batch = values[train[start:start + BATCH_SIZE]].astype(np.float64)
        total += batch.sum(axis=0)
        np.square(batch, out=batch)
        squared += batch.sum(axis=0)
    mean = total / len(train)
    variance = squared / len(train) - np.square(mean)
    scale = np.sqrt(np.maximum(variance, FEATURE_STD_FLOOR ** 2))
    return mean.astype(np.float32), scale.astype(np.float32)


def _features(values, rows, stats):
    batch = values[rows].astype(np.float32, copy=False)
    mean, scale = stats
    batch -= mean
    batch /= scale
    return torch.from_numpy(batch)


@torch.inference_mode()
def _evaluate(model, features, stats, rows, targets, labels, weights, mean, scale):
    model.eval()
    prediction = []
    probabilities = []
    totals = np.zeros(2)
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        regression, logits = model(_features(features, batch, stats))
        losses = _loss(regression, logits, targets[batch], labels[batch], weights)
        totals += len(batch) * np.asarray([float(loss) for loss in losses])
        prediction.append(regression.numpy() * scale + mean)
        probabilities.append(logits.sigmoid().numpy())
    mse, bce = (totals / len(rows)).tolist()
    return decode_regression(np.concatenate(prediction)), np.concatenate(probabilities), {
        "loss": mse + bce, "standardized_mse": mse, "class_weighted_bce": bce
    }


def _fit_arm(feature, head, data, splits, train, stats, mean, scale, targets, classes, weights,
             curve, epochs):
    # Reset the seed and minibatch order for every arm.
    torch.manual_seed(SEED)
    batches = np.random.default_rng(SEED)
    model = SpatialProbe(feature, head, data["current"].shape[1]).to("cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    values = data["current"] if feature == "pooled" else data["bins"]
    has_both = (weights.numpy() > 0).all(axis=0)
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = batches.permutation(train)
        for start in range(0, len(shuffled), BATCH_SIZE):
            batch = shuffled[start:start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            regression, logits = model(_features(values, batch, stats))
            sum(_loss(regression, logits, targets[batch], classes[batch], weights)).backward()
            optimizer.step()

        measures = {}
        for split, rows in splits.items():
            prediction, probabilities, losses = _evaluate(
                model, values, stats, rows, targets, classes, weights, mean, scale
            )
            measures[split] = {
                **losses,
                **scores({key: data[key][rows] for key in TARGETS}, prediction,
                         classes[rows].numpy().astype(bool), probabilities >= 0.5, has_both),
            }
            if epoch == epochs and split == "validation":
                final_prediction = {**prediction, "class_probability": probabilities}
        curve({"arm": f"{feature}-{head}", "epoch": epoch, **measures})
    return measures, final_prediction


def _tracked_run(mode, output, config):
    if mode == "disabled":
        return nullcontext()
    import wandb

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return wandb.init(
        entity="cv-final-project", project="libero-forecasting", mode=mode,
        name=f"probe-vjepa2-libero-bottle-spatial-seed{SEED}-{stamp}",
        config=config, dir=str(output.resolve()),
    )


def run_pilot(cache, output, git, *, wandb_mode="online", epochs=EPOCHS):
    """Fit fixed-epoch CPU probes and write scoring and validation artifacts."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    data = load_cache(cache)
    with Path(cache).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    splits = {split: np.flatnonzero(data["split"] == split)
              for split in ("train", "validation")}
    train, validation = splits.values()
    stats = {key: feature_stats(data[key], train) for key in ("current", "bins")}
    regression, classes = pack_targets(data)
    mean = regression[train].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = regression[train].std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale >= 1e-6, scale, np.float32(1))
    labels = torch.from_numpy(classes.astype(np.float32))
    targets = torch.from_numpy((regression - mean) / scale)
    weights = torch.from_numpy(class_weights(classes[train]))
    has_both = (weights.numpy() > 0).all(axis=0)
    truth = {key: data[key][validation] for key in (*TARGETS, *CLASSES)}
    constant = decode_regression(np.broadcast_to(mean, (len(validation), REGRESSION_SIZE)))
    majority = (classes[train].sum(axis=0) > len(train) / 2)
    majority_decisions = np.broadcast_to(majority, (len(validation), len(CLASSES)))

    torch.set_num_threads(THREADS)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "git_revision": git, "cache": str(cache), "cache_sha256": digest,
        "seed": SEED, "epochs": epochs, "batch_size": BATCH_SIZE,
        "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "hidden_dim": HIDDEN_DIM, "bins": BINS, "embedding_dim": data["current"].shape[1],
        "device": "cpu", "threads": THREADS, "numpy": np.__version__, "torch": str(torch.__version__),
        "heads": [f"{feature}-{head}" for feature, head in ARMS],
        "primary_metric": PRIMARY_METRIC, "checkpoint_selection": "final epoch",
        "inputs": "cached current embeddings with train-only feature standardization",
        "feature_normalization": {
            "pooled": "per channel", "flattened": "per bin and channel",
            "attention": "per bin and channel", "std_floor": FEATURE_STD_FLOOR,
        },
        "loss": "train-standardized regression MSE plus class-balanced BCE",
        "regression_widths": [3, 3, 1, 9],
        "regression_order": TARGETS,
        "target_train_mean": mean.tolist(), "target_train_scale": scale.tolist(),
        "class_weight_order": ["negative", "positive"],
        "class_weights": weights.tolist(),
        "rotation": "matrix entry regression projected to SO(3)",
        "relative_position": "object_pos minus gripper_pos",
        "classification_threshold": 0.5, "majority_tie_break": "negative",
    }
    results = {
        "config": config, "classification_column_order": CLASSES,
        "split_counts": {
            split: {
                "rows": len(rows),
                "groups": len(np.unique(data["group_id"][rows])),
                "episodes": len(np.unique(data["episode_id"][rows])),
                "positives": dict(zip(CLASSES, classes[rows].sum(axis=0).tolist(), strict=True)),
            }
            for split, rows in splits.items()
        },
        "baseline": {
            "validation": scores(truth, constant, classes[validation], majority_decisions, has_both),
            "majority": dict(zip(CLASSES, majority.tolist(), strict=True)),
        },
        "arms": {},
    }
    predictions = {
        **{key: data[key][validation] for key in METADATA},
        **{f"truth_{key}": values for key, values in truth.items()},
        **{f"baseline_{key}": values for key, values in constant.items()},
        "baseline_class_decision": majority_decisions,
    }
    with _tracked_run(wandb_mode, output, config) as run, (output / "curves.jsonl").open("x") as log:
        def write_curve(row):
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if run is not None:
                arm = row["arm"]
                run.log({
                    f"{arm}/epoch": row["epoch"],
                    **{f"{arm}/{split}/{key}": value
                       for split in splits for key, value in row[split].items() if value is not None},
                })

        for feature, head in ARMS:
            arm = f"{feature}-{head}"
            input_stats = stats["current" if feature == "pooled" else "bins"]
            if run is not None:
                run.define_metric(f"{arm}/epoch")
                for split in splits:
                    run.define_metric(f"{arm}/{split}/*", step_metric=f"{arm}/epoch")
            metrics, prediction = _fit_arm(
                feature, head, data, splits, train, input_stats, mean, scale, targets, labels, weights,
                write_curve, epochs
            )
            results["arms"][arm] = metrics
            predictions.update({f"{arm}_{key}": values for key, values in prediction.items()})
            print(f"{arm} validation bottle {metrics['validation'][PRIMARY_METRIC]:.3f} cm",
                  flush=True)

        if run is not None:
            results["wandb_url"] = run.url
            run.summary["baseline"] = results["baseline"]["validation"]
            run.summary["validation"] = {
                arm: metrics["validation"] for arm, metrics in results["arms"].items()
            }

    np.savez_compressed(output / "validation_predictions.npz", **predictions)
    with (output / "results.json").open("x") as stream:
        json.dump(results, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--git", required=True, help="source Git revision to record")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"),
                        default=os.environ.get("WANDB_MODE", "online"))
    args = parser.parse_args()
    run_pilot(args.cache, args.output, args.git, wandb_mode=args.wandb_mode)


if __name__ == "__main__":
    main()
