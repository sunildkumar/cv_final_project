"""Fit every forecasting architecture to the same cached training example on CPU."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn

from .models.clip_mlp import CurrentClipMLP
from .models.future_gru import FutureEmbeddingGRU
from .models.gru import CausalGRU
from .models.transformer import CausalTransformer
from .synthetic_embedding_data import SyntheticEmbeddingDataset
from .synthetic_video import _environment


_ARCHITECTURES = ("current_clip_mlp", "causal_gru", "future_embedding_gru", "causal_transformer")
_AUXILIARY = "future_embedding_gru"


@dataclass(frozen=True)
class FitConfig:
    seed: int = 2026
    max_steps: int = 300
    learning_rate: float = 0.003
    tolerance_px: float = 0.5
    aux_weight: float = 0.1

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an integer in [0, 2**64)")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        for name in ("learning_rate", "tolerance_px", "aux_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")


def _model_settings(name, input_dim, num_future_offsets):
    # These fixed sizes match the baseline architecture defaults. Disable
    # dropout so the fitting gate measures optimizer and objective plumbing.
    baseline = dict(input_dim=input_dim, output_dim=2, hidden_dim=128, num_layers=1, dropout=0.0)
    if name == _AUXILIARY:
        return {
            "baseline": baseline,
            "future_head": dict(num_future_offsets=num_future_offsets, hidden_dim=128,
                                num_layers=1, dropout=0.0),
        }
    if name == "causal_transformer":
        return {**baseline, "num_layers": 2, "num_heads": 4, "feedforward_dim": 256,
                "max_history": 64}
    return baseline


def _new_model(name, settings):
    if name == _AUXILIARY:
        baseline = CausalGRU(**settings["baseline"])
        return FutureEmbeddingGRU(baseline, **settings["future_head"]).to("cpu")
    model_type = {
        "current_clip_mlp": CurrentClipMLP,
        "causal_gru": CausalGRU,
        "causal_transformer": CausalTransformer,
    }[name]
    return model_type(**settings).to("cpu")


def _masked_future_mse(predicted, target, mask):
    """Average only over valid (sample, offset) pairs and their features."""
    if (predicted.shape != target.shape or target.ndim != 3
            or mask.dtype != torch.bool or mask.shape != target.shape[:2]):
        raise ValueError("future embeddings and boolean mask must have shapes [B,K,D] and [B,K]")
    if not mask.any():
        raise ValueError("the auxiliary fit needs at least one valid future target")
    return nn.functional.mse_loss(predicted[mask], target[mask])


def _prediction_losses(model, batch, use_future):
    outputs = model(batch["observed"])
    if use_future:
        xy, embeddings = outputs
        aux_loss = _masked_future_mse(embeddings, batch["future"], batch["mask"])
    else:
        xy, embeddings = outputs, None
        aux_loss = None
    if xy.shape != batch["xy"].shape:
        raise RuntimeError("XY output must have shape [1,2]")
    xy_loss = nn.functional.mse_loss(xy, batch["xy"])
    if not torch.isfinite(xy_loss) or (aux_loss is not None and not torch.isfinite(aux_loss)):
        raise FloatingPointError("nonfinite prediction loss")
    return xy, embeddings, xy_loss, aux_loss


def _metrics(model, batch, use_future, aux_weight):
    model.eval()
    with torch.no_grad():
        xy, _, xy_loss, aux_loss = _prediction_losses(model, batch, use_future)
        error = torch.linalg.vector_norm((xy - batch["xy"]) * batch["pixel_scale"])
        total = xy_loss + aux_weight * aux_loss if use_future else xy_loss
    if not torch.isfinite(error):
        raise FloatingPointError("nonfinite pixel error")
    if not torch.isfinite(total):
        raise FloatingPointError("nonfinite total objective")
    return {
        "xy_mse": xy_loss.item(),
        "xy_error_px": error.item(),
        "aux_mse": aux_loss.item() if aux_loss is not None else None,
        "total_loss": total.item(),
        "prediction_xy_normalized": xy[0].tolist(),
        "prediction_xy_px": (xy[0] * batch["pixel_scale"]).tolist(),
    }


def _auxiliary_gradient_norms(model, loss):
    head = tuple(model.future_head.parameters())
    backbone = tuple(model.baseline.gru.parameters())
    gradients = torch.autograd.grad(loss, head + backbone, retain_graph=True)
    norms = {}
    for name, group in (("head", gradients[:len(head)]), ("backbone", gradients[len(head):])):
        norm = math.sqrt(sum(g.detach().double().square().sum().item() for g in group))
        if not math.isfinite(norm) or norm == 0:
            raise FloatingPointError(f"auxiliary gradient into {name} must be finite and nonzero")
        norms[name] = norm
    return norms


def _checkpoint(model, name, settings, batch, path):
    pending = path.with_suffix(".pt.tmp")
    try:
        torch.save(model.state_dict(), pending)
        restored = _new_model(name, settings)
        restored.load_state_dict(torch.load(pending, map_location="cpu", weights_only=True))
        restored.eval()
        model.eval()
        with torch.no_grad():
            actual = restored(batch["observed"])
            expected = model(batch["observed"])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _fit_one(name, batch, config, output, report):
    settings = _model_settings(name, batch["observed"].shape[-1], batch["future"].shape[1])
    report["model_settings"] = settings
    use_future = name == _AUXILIARY
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = _new_model(name, settings)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        initial = _metrics(model, batch, use_future, config.aux_weight)
        report["initial"] = report["final"] = initial
        for step in range(1, config.max_steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            _, _, xy_loss, aux_loss = _prediction_losses(model, batch, use_future)
            loss = xy_loss
            if use_future:
                if step == 1:
                    report["aux_gradient_norms"] = _auxiliary_gradient_norms(model, aux_loss)
                loss = loss + config.aux_weight * aux_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite total objective")
            loss.backward()
            for parameter_name, parameter in model.named_parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError(f"missing or nonfinite gradient: {parameter_name}")
            report["finite_gradient_steps"] = step
            optimizer.step()
            report["steps"] = step
            final = _metrics(model, batch, use_future, config.aux_weight)
            report["final"] = final
            if (
                final["xy_error_px"] <= config.tolerance_px
                and (not use_future or final["aux_mse"] < initial["aux_mse"])
            ):
                checkpoint = output / f"{name}.pt"
                _checkpoint(model, name, settings, batch, checkpoint)
                report["checkpoint"] = checkpoint.name
                report["reload_exact"] = True
                return
        raise RuntimeError("step cap reached before the XY tolerance and applicable auxiliary gate passed")


def _manifest_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _example_batch(example):
    metadata = example["metadata"]
    batch = {
        "observed": example["observed_embeddings"].unsqueeze(0),
        "xy": example["target_xy"].unsqueeze(0),
        "future": example["future_embeddings"].unsqueeze(0),
        "mask": example["future_mask"].unsqueeze(0),
        "pixel_scale": torch.tensor([metadata["width"] - 1, metadata["height"] - 1],
                                    dtype=torch.float32, device="cpu"),
    }
    return batch


def run_single_fit(source_manifest, cache_manifest, output, *, train_index=0, config=FitConfig()):
    """Fit one deterministic training index and write a machine-readable gate report."""
    if type(train_index) is not int or train_index < 0:
        raise ValueError("train_index must be a nonnegative integer")
    source, cache = Path(source_manifest).resolve(), Path(cache_manifest).resolve()
    output = Path(output)
    environment = _environment()
    environment.update(torch=str(torch.__version__), torch_threads=torch.get_num_threads())
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "status": "failed",
        "config": asdict(config),
        "environment": environment,
        "train_index": train_index,
        "split": "train",
        "objective": "normalized XY MSE plus weighted masked future MSE for future_embedding_gru",
        "metric": "Euclidean XY error in source pixels",
        "models": {},
    }
    try:
        report["source_manifest_sha256"] = _manifest_sha(source)
        report["cache_manifest_sha256"] = _manifest_sha(cache)
        data = SyntheticEmbeddingDataset(source, cache, split="train", require_future=True)
        if train_index >= len(data):
            raise ValueError(f"train_index {train_index} is outside the {len(data)} eligible examples")
        example = data[train_index]
        metadata = example["metadata"]
        report["sample"] = metadata
        batch = _example_batch(example)
        report["target_xy_normalized"] = batch["xy"][0].tolist()
        report["target_xy_px"] = (batch["xy"][0] * batch["pixel_scale"]).tolist()
        report["observed_shape"] = list(batch["observed"].shape)
        report["future_shape"] = list(batch["future"].shape)
        for name in _ARCHITECTURES:
            row = {
                "status": "failed",
                "steps": 0,
                "finite_gradient_steps": 0,
                "reload_exact": False,
                "optimizer": "Adam",
            }
            report["models"][name] = row
            try:
                _fit_one(name, batch, config, output, row)
            except (ValueError, RuntimeError, FloatingPointError, AssertionError, OSError) as exc:
                row["failure"] = str(exc)
            else:
                row["status"] = "passed"
        if all(row["status"] == "passed" for row in report["models"].values()):
            report["status"] = "passed"
    except (ValueError, OSError) as exc:
        report["failure"] = str(exc)
    staged_report = output / ".report.json.tmp"
    staged_report.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    staged_report.replace(output / "report.json")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new report and checkpoint directory")
    parser.add_argument("--train-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=FitConfig.seed)
    parser.add_argument("--max-steps", type=int, default=FitConfig.max_steps)
    parser.add_argument("--learning-rate", type=float, default=FitConfig.learning_rate)
    parser.add_argument("--tolerance-px", type=float, default=FitConfig.tolerance_px)
    parser.add_argument("--aux-weight", type=float, default=FitConfig.aux_weight)
    args = parser.parse_args(argv)
    try:
        config = FitConfig(args.seed, args.max_steps, args.learning_rate, args.tolerance_px, args.aux_weight)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            report = run_single_fit(args.source_manifest, args.cache_manifest, args.output,
                                    train_index=args.train_index, config=config)
        finally:
            torch.set_num_threads(previous_threads)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"Single-example fitting gate {report['status']}. Report: {args.output / 'report.json'}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
