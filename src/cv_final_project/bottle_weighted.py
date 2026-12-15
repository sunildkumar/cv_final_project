"""Two-second residual prediction with linear-oracle feature weighting."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn

from .bottle_horizon_summary import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, MEMBERSHIP, _interval, _macro_f1
from .bottle_horizons import SEEDS, load_horizon, static_config
from .bottle_stream import Target, stream_classification_metrics
from .stream_tune import make_model, predict, save_json, subset
from .stream_tune_data import standardize
from .stream_tune_loop import class_weights, fit, score
from .stream_tune_models import Predictor

CONTROLS = ("uniform", "shuffled", "weighted")
ARMS = ("linear_oracle", *CONTROLS)


class LinearOracle(nn.Module):
    """Linear logits on standardized current and actual-future embeddings."""

    def __init__(self, feature_dim, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.head = nn.Linear(2 * feature_dim, len(Target), device="cpu")

    def forward(self, current, future):
        return self.head(torch.cat((current, future), dim=-1))


def feature_weights(coefficient, seed):
    """Center each future column across class logits before taking its L2 norm."""
    if (
        coefficient.ndim != 2 or coefficient.shape[0] != len(Target)
        or coefficient.shape[1] == 0 or coefficient.shape[1] % 2
        or not torch.isfinite(coefficient).all()
    ):
        raise ValueError("expected finite paired coefficients in stream class order")
    future = coefficient.detach().chunk(2, dim=1)[1]
    centered = future - future.mean(dim=0)
    norms = centered.norm(dim=0)
    mean = norms.mean()
    if not torch.isfinite(mean) or mean <= 0:
        raise ValueError("future coefficient magnitudes must have a finite positive mean")
    weighted = norms / mean
    order = torch.randperm(len(weighted), generator=torch.Generator(device="cpu").manual_seed(seed))
    return {
        "uniform": torch.ones_like(weighted),
        "shuffled": weighted[order],
        "weighted": weighted,
        "permutation": order,
    }


class WeightedPredictor(Predictor):
    """Keep the same residual MLP initialization and change only its loss."""

    def __init__(self, cfg, weights):
        super().__init__("mlp", cfg["width"], cfg["dropout"], cfg["seed"], cfg["depth"])
        self.register_buffer("coordinate_weights", weights)

    def loss(self, x, future, grid=None, oracle=None, beta=0):
        return ((self.predict(x, grid) - future).square() * self.coordinate_weights).mean()


def _fit_stage(name, model, data, second, profile, out, log, *, predictor=False):
    train = data["train"]
    print(f"Fitting {name}", flush=True)
    with (out / f"{name}.jsonl").open("x") as handle:
        def record(row):
            print(json.dumps(row, allow_nan=False), file=handle, flush=True)
            log({f"{name}/{key}": value for key, value in row.items()})

        epoch, history = fit(
            model, subset(data, train, second, predictor), subset(data, ~train, second, predictor),
            profile["cfg"], predictor=predictor, epochs=profile["epoch"], fixed=True, log=record,
        )
    result = {"epoch": epoch, "metrics": history[-1]}
    torch.save({"state": model.state_dict(), **result}, out / f"{name}.pt")
    return model.requires_grad_(False).eval(), result


def _evaluate_head(model, data, second, weights):
    return score(model, subset(data, ~data["train"], second), weights)


def fit_weighted(raw, config, membership, out, log):
    """Fit the frozen oracle, then refit each matched predictor and head."""
    data = standardize(raw, raw["train"])
    train = data["train"]
    validation = ~train
    weights = class_weights(data["y"][train])
    profiles = config["profiles"]
    torch.save({key: data[key] for key in ("mean", "scale")}, out / "norm.pt")
    oracle, details = _fit_stage(
        "linear_oracle", LinearOracle(data["x"].shape[1], config["seed"]),
        data, data["future"], profiles["oracle"], out, log,
    )
    oracle_metrics, oracle_probs = _evaluate_head(oracle, data, data["future"], weights)
    results = {"linear_oracle": {"fit": details, "validation": oracle_metrics}}
    probabilities = {**membership, "linear_oracle": oracle_probs.numpy()}
    coordinates = feature_weights(oracle.head.weight, config["seed"])
    np.savez_compressed(out / "weights.npz", **{key: value.numpy() for key, value in coordinates.items()})
    for arm in CONTROLS:
        predictor, pred_metrics = _fit_stage(
            f"{arm}-predictor", WeightedPredictor(profiles["predictor"]["cfg"], coordinates[arm]),
            data, None, profiles["predictor"], out, log, predictor=True,
        )
        forecast = predict(predictor, data, torch.ones_like(train))
        classifier, head_metrics = _fit_stage(
            f"{arm}-head", make_model("pair", profiles["forecast"]["cfg"], torch.device("cpu")),
            data, forecast, profiles["forecast"], out, log,
        )
        metrics, values = _evaluate_head(classifier, data, forecast, weights)
        errors = (forecast[validation] - data["future"][validation]).square()
        validation_reconstruction = {
            f"{key}_mse": (errors * coordinates[key]).mean().item() for key in CONTROLS
        }
        results[arm] = {
            "predictor": pred_metrics, "classifier": head_metrics, "validation": metrics,
            "validation_reconstruction": validation_reconstruction,
        }
        probabilities[arm] = values.numpy()
        log({f"{arm}/validation_{key}": value for key, value in validation_reconstruction.items()})
    np.savez_compressed(out / "validation.npz", **probabilities)
    return results


def summarize(root):
    reference = None
    predictions = {arm: {} for arm in ARMS}
    runs = {}
    for seed in SEEDS:
        path = root / f"seed{seed}"
        config = json.loads((path / "config.json").read_text())
        if (config["horizon_frames"], config["seed"]) != (40, seed):
            raise ValueError(f"unexpected run settings at {path}")
        run = json.loads((path / "results.json").read_text())
        runs[str(seed)] = {"git": config["git"], **run}
        with np.load(path / "validation.npz") as archive:
            membership = {key: archive[key] for key in MEMBERSHIP}
            if reference is None:
                reference = membership
            if any(not np.array_equal(reference[key], membership[key]) for key in MEMBERSHIP):
                raise ValueError(f"validation membership differs at {path}")
            n = len(membership["row"])
            if len(np.unique(membership["row"])) != n or any(values.shape != (n,) for values in membership.values()):
                raise ValueError(f"invalid validation membership at {path}")
            for arm in ARMS:
                values = archive[arm]
                if (
                    values.shape != (n, len(Target)) or not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1))
                    or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)
                ):
                    raise ValueError(f"invalid {arm} probabilities at {path}")
                predictions[arm][seed] = values.argmax(axis=1)
    summary = bootstrap(reference["target"], reference["scene"], predictions)
    for arm, method in summary["methods"].items():
        for seed, metrics in method["per_seed"].items():
            np.testing.assert_allclose(
                metrics["macro_f1"], runs[seed][arm]["validation"]["macro_f1"], atol=1e-12, rtol=0,
            )
    return dict(summary, runs=runs)


def bootstrap(target, scene, predictions, draws=BOOTSTRAP_DRAWS):
    scenes, scene_ids = np.unique(scene, return_inverse=True)
    sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(len(scenes), size=(draws, len(scenes)))
    methods, samples = {}, {}
    for arm, by_seed in predictions.items():
        per_seed, resamples = {}, []
        for seed, pred in by_seed.items():
            per_seed[str(seed)] = stream_classification_metrics(target, pred)
            confusion = np.zeros((len(scenes), len(Target), len(Target)), dtype=np.int64)
            np.add.at(confusion, (scene_ids, target, pred), 1)
            resamples.append(_macro_f1(confusion[sampled].sum(1)))
        f1 = [metrics["macro_f1"] for metrics in per_seed.values()]
        samples[arm] = np.stack(resamples).mean(0)
        methods[arm] = {
            "per_seed": per_seed,
            "mean_macro_f1": float(np.mean(f1)),
            "sample_sd_macro_f1": float(np.std(f1, ddof=1)) if len(f1) > 1 else None,
            **_interval(samples[arm]),
        }
    return {
        "windows": len(target), "scenes": len(scenes), "methods": methods,
        "bootstrap": {"draws": draws, "seed": BOOTSTRAP_SEED, "level": 0.95},
        "paired_macro_f1": {
            f"weighted_minus_{arm}": {
                "mean": methods["weighted"]["mean_macro_f1"] - methods[arm]["mean_macro_f1"],
                **_interval(samples["weighted"] - samples[arm]),
            }
            for arm in ("uniform", "shuffled")
        },
    }


def main():
    if sys.argv[1:2] == ["summarize"]:
        cli = argparse.ArgumentParser(description="Summarize matched two-second weighted MSE runs.")
        cli.add_argument("root", type=Path)
        args = cli.parse_args(sys.argv[2:])
        print(json.dumps(summarize(args.root), allow_nan=False, indent=2))
        return

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pooled", "events", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--seed", type=int, required=True, choices=SEEDS)
    args = cli.parse_args()

    import wandb

    torch.set_float32_matmul_precision("highest")
    raw, membership, coverage, digest = load_horizon(args.pooled, args.events, 40, torch.device("cpu"))
    args.output.mkdir(exist_ok=False, parents=True)
    config = static_config(40, args.seed)
    del config["profiles"]["current"]
    oracle_profile = config["profiles"]["oracle"]
    oracle_profile.update(kind="linear", trial=None)
    for unused in ("width", "depth", "dropout"):
        del oracle_profile["cfg"][unused]
    config.update(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        global_sha256=digest, torch=str(torch.__version__), device="cpu", threads=torch.get_num_threads(),
        training_windows=int(raw["train"].sum()), validation_windows=len(membership["row"]),
        split_scenes=coverage["split_scenes"], objectives=list(CONTROLS),
        weighting="centered L2 magnitude across the three logits for the future columns, mean one",
        shuffle_seed=args.seed, selection="fixed final epochs",
    )
    save_json(args.output / "config.json", config)
    save_json(args.output / "coverage.json", coverage)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"forecast-mlp-bottle-weighted-mse-h40-seed{args.seed}-{timestamp}"
    with wandb.init(
        entity="cv-final-project", project="libero-forecasting", name=name,
        config=config, dir=str(args.output.resolve()),
    ) as run:
        print(run.url, flush=True)
        results = fit_weighted(raw, config, membership, args.output, run.log)
        save_json(args.output / "results.json", {**results, "url": run.url})
    print("SUCCESS", flush=True)


if __name__ == "__main__":
    main()
