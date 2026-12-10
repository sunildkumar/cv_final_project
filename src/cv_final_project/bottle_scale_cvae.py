"""Fit a conditional Gaussian VAE on the dense bottle-feature development pairs."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .bottle_dynamics import BATCH, TokenTransformer, _batches, _membership
from .bottle_oracle import _tracked_run
from .bottle_scale_data import load_index, verified_json
from .bottle_scale_fit import ORIGINAL_DIGESTS, common_config
from .video.bottle_oracle_cache import SPLIT_SEED, _sha256, write_json

LATENTS = 16
DRAW_COUNT = 100
EVAL_SEED = 20261209
DIAGNOSTIC_SEED = EVAL_SEED + 1
DIAGNOSTIC_FILE = "matched-train-membership.json"
# Original #74 training persistence MSE, shared by both scales.
RECONSTRUCTION_SCALE = .025887
FILE_NAMES = (
    "cvae.pt", "curves.json", "train-membership.json", "validation-membership.json",
    "validation-projection.json",
)


@dataclass(frozen=True)
class FitBudget:
    betas: tuple = (.001, .01)
    learning_rate: float = .0003
    warmup_epochs: int = 12
    min_epochs: int = 12
    max_epochs: int = 48
    patience: int = 8
    relative_improvement: float = .001


class ConditionalVAE(TokenTransformer):
    """Share the deterministic token encoder and add a nonlinear latent residual."""

    def __init__(self, dimension):
        super().__init__(dimension)
        width = self.norm.normalized_shape[0]
        self.prior = nn.Linear(width, 2 * LATENTS)
        self.target_projection = nn.Sequential(nn.Linear(dimension, 64), nn.GELU())
        self.posterior = nn.Linear(width + 64, 2 * LATENTS)
        self.latent_hidden = nn.Sequential(nn.Linear(width + LATENTS, width), nn.GELU())
        for head in (self.prior, self.posterior):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _distributions(self, context, current=None, target=None):
        prior = self.parameters_of(self.prior(context))
        if target is None:
            return prior
        residual = self.target_projection(target - current)
        posterior = self.parameters_of(self.posterior(torch.cat((context, residual), dim=-1)))
        return prior, posterior

    @staticmethod
    def parameters_of(output):
        mean, log_std = output.float().chunk(2, dim=-1)
        return mean, log_std.clamp(-5, 3)

    def decode(self, context, current, latent):
        context = context.unsqueeze(-2).expand(*latent.shape[:-1], context.shape[-1])
        residual = self.latent_hidden(torch.cat((context, latent), dim=-1))
        return current.unsqueeze(-2) + self.readout(context + residual).float()

    def forward(self, inputs, current, target, eps):
        if not self.training:
            raise ValueError("the future-conditioned posterior is training-only outside loss diagnostics")
        return self._posterior_prediction(self.encode(inputs), current, target, eps)

    def _posterior_prediction(self, context, current, target, eps):
        prior, posterior = self._distributions(context, current, target)
        mean, log_std = posterior
        prediction = self.decode(context, current, (mean + log_std.exp() * eps).unsqueeze(1))
        return prediction[:, 0], gaussian_kl(posterior, prior)

    def sample(self, inputs, current, eps):
        return self._prior_samples(self.encode(inputs), current, eps)

    def _prior_samples(self, context, current, eps):
        mean, log_std = self._distributions(context)
        latents = mean[:, None] + log_std.exp()[:, None] * eps
        samples = self.decode(context, current, latents)
        prior_center = self.decode(context, current, mean[:, None])[:, 0]
        return samples, prior_center, log_std.exp()

    def _posterior_diagnostic(self, context, current, target, eps, beta):
        prediction, kl = self._posterior_prediction(context, current, target, eps)
        return _objective_metrics(prediction, target, kl, beta, RECONSTRUCTION_SCALE)


def gaussian_kl(posterior, prior):
    """KL(q || p), summed over latent coordinates in nats."""
    q_mean, q_log_std = posterior
    p_mean, p_log_std = prior
    return (p_log_std - q_log_std + .5 * (
        (2 * (q_log_std - p_log_std)).exp()
        + (q_mean - p_mean).square() * (-2 * p_log_std).exp() - 1
    )).sum(dim=-1)


def distribution_metrics(draws, target, center):
    """Per-observation diagnostics with distances normalized by sqrt(feature count)."""
    n, dim = draws.shape[-2:]
    offsets = draws - draws[:, :1]
    mean_offset = offsets.mean(dim=-2)
    mean = draws[:, 0] + mean_offset
    deviations = offsets - mean_offset[:, None]
    # Center draw distances before the matrix multiplication to avoid cancelling
    # large common feature offsets. The diagonal is excluded from the U-statistic.
    pair_dist = torch.cdist(deviations, deviations, compute_mode="use_mm_for_euclid_dist")
    pair_mean = pair_dist.triu(diagonal=1).sum(dim=(-2, -1)) * (2 / (n * (n - 1) * dim**.5))
    target_dist = (draws - target[:, None]).norm(dim=-1).mean(dim=-1) / dim**.5
    mean_mse = (mean - target).square().mean(dim=-1)
    center_mse = (center - target).square().mean(dim=-1)
    return {
        "energy": target_dist - .5 * pair_mean,
        "pairwise_distance": pair_mean,
        "mean_mse": mean_mse,
        "mean_energy": mean_mse.sqrt(),
        "sample_variance": deviations.square().sum(dim=-2).mean(dim=-1) / (n - 1),
        "center_mse": center_mse,
        "center_energy": center_mse.sqrt(),
        "center_shift_mse": (mean - center).square().mean(dim=-1),
        "mean_cosine": F.cosine_similarity(mean, target),
    }


def common_noise():
    """Matched independent draws indexed by row order, reset for each full pass."""
    return torch.Generator(device="cpu").manual_seed(EVAL_SEED)


def prior_batch(model, inputs, current, device, generator):
    eps = torch.randn((len(current), DRAW_COUNT, LATENTS), generator=generator).to(device)
    inputs = inputs.to(device, non_blocking=True)
    current = current.to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model.sample(inputs if device.type == "cuda" else inputs.float(), current, eps)


def validate(model, batches, device):
    return _evaluate(model, batches, device)[0]


def _evaluate(model, batches, device, diagnostic_beta=None):
    model.eval()
    prior_noise = common_noise()
    posterior_noise = torch.Generator(device="cpu").manual_seed(DIAGNOSTIC_SEED)
    prior_sums, posterior_sums, count = {}, {}, 0
    with torch.inference_mode():
        for inputs, current, target in batches:
            inputs, current, target = (x.to(device, non_blocking=True) for x in (inputs, current, target))
            eps = torch.randn((len(current), DRAW_COUNT, LATENTS), generator=prior_noise).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                context = model.encode(inputs if device.type == "cuda" else inputs.float())
                draws, center, prior_std = model._prior_samples(context, current, eps)
                # The objective diagnostic may see the target only after the prior forecast.
                # Its draws, values and reductions have no role in selection or fitting.
                if diagnostic_beta is not None:
                    eps_q = torch.randn((len(current), LATENTS), generator=posterior_noise).to(device)
                    posterior = model._posterior_diagnostic(context, current, target, eps_q, diagnostic_beta)
                    _accumulate(posterior_sums, posterior)
            metrics = distribution_metrics(draws, target, center)
            metrics.update(persistence_mse=(current - target).square().mean(dim=-1),
                           prior_std=prior_std.mean(dim=-1))
            _accumulate(prior_sums, metrics)
            count += len(target)
    prior = _averages(prior_sums, count)
    posterior = _averages(posterior_sums, count) if diagnostic_beta is not None else None
    return prior, posterior


def _diagnostic_batches(train, validation_count, device, workers, output):
    indices = sorted(np.random.default_rng(DIAGNOSTIC_SEED).choice(
        len(train), size=min(len(train), validation_count), replace=False
    ).tolist())
    path = output / DIAGNOSTIC_FILE
    write_json(path, _membership([train.windows[i] for i in indices]))
    # DataLoader also uses this generator for the worker seed. Keep it independent
    # of the training worker, posterior sampling, and model initialization RNGs.
    batches = DataLoader(
        Subset(train, indices), batch_size=BATCH, shuffle=False, num_workers=workers,
        pin_memory=device.type == "cuda", generator=torch.Generator(device="cpu").manual_seed(DIAGNOSTIC_SEED),
    )
    return batches, {"train_pairs": len(indices), "validation_pairs": validation_count,
                     "seed": DIAGNOSTIC_SEED, "train_membership_sha256": _sha256(path)}


def _accumulate(sums, metrics):
    for key, values in metrics.items():
        value = values.detach().sum(dtype=torch.float64)
        sums[key] = sums.get(key, 0) + value


def _averages(sums, count):
    result = {key: value.item() / count for key, value in sums.items()}
    if not result or not np.isfinite(list(result.values())).all():
        raise ValueError("empty or nonfinite CVAE metrics")
    return result


def _objective_metrics(prediction, target, kl, beta, reconstruction_scale):
    mse = (prediction - target).square().mean(dim=-1)
    return {"loss": mse / reconstruction_scale + beta * kl, "posterior_mse": mse, "kl_nats": kl}


def train_epoch(model, batches, device, optimizer, beta, generator, reconstruction_scale):
    model.train()
    sums, count = {}, 0
    for inputs, current, target in batches:
        inputs, current, target = (x.to(device, non_blocking=True) for x in (inputs, current, target))
        eps = torch.randn((len(current), LATENTS), generator=generator).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prediction, kl = model(inputs if device.type == "cuda" else inputs.float(), current, target, eps)
        metrics = _objective_metrics(prediction, target, kl, beta, reconstruction_scale)
        optimizer.zero_grad(set_to_none=True)
        metrics["loss"].mean().backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        _accumulate(sums, dict(metrics, gradient_norm=grad.expand(len(target))))
        count += len(target)
    return _averages(sums, count)


def fit(cache, output, args, oracle_directory, oracle_sha, budget=FitBudget()):
    train, val = (cache.dense(split, tokens=True) for split in ("train", "validation"))
    n_scenes = len(cache.scene_ids["train"])
    dimension = train[0][1].shape[-1]
    device = torch.device(args.device)
    config = {
        **common_config(cache, device, args.workers, args.wandb),
        "family": "conditional_vae", "dimension": dimension, "train_scenes": n_scenes,
        "development_index_sha256": cache.identity["index_sha256"], "budget": asdict(budget),
        "encoder": cache.identity["encoder"], "encoder_revision": cache.identity["encoder_revision"],
        "data_overlay_sha256": cache.identity.get("data_overlay_sha256"),
        "data_overlay_episodes": cache.identity.get("data_overlay_episodes", 0),
        "train_pairs": len(train), "validation_pairs": len(val), "batch": BATCH,
        "latent_dimensions": LATENTS, "prior_draws": DRAW_COUNT, "evaluation_seed": EVAL_SEED,
        "reconstruction_scale_mse": RECONSTRUCTION_SCALE,
        "optimizer": "AdamW, betas .9/.999, eps 1e-8, decay .01, grad clip 1.0",
        "autocast": "BF16 on CUDA", "primary_metric": "validation prior U-statistic energy",
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }
    output.mkdir(parents=True, exist_ok=False)
    for split, data in (("train", train), ("validation", val)):
        write_json(output / f"{split}-membership.json", _membership(data.windows))
    started = time.monotonic()
    validation_batches = _batches(val, device, args.workers)
    diagnostic_train = None
    file_names = FILE_NAMES
    if n_scenes == 700:
        diagnostic_train, config["matched_diagnostics"] = _diagnostic_batches(
            train, len(val), device, args.workers, output,
        )
        file_names += (DIAGNOSTIC_FILE,)
    histories, tracking = {}, {}
    best = (float("inf"), 0, 0)
    checkpoint = output / "cvae.pt"
    for beta in budget.betas:
        torch.manual_seed(SPLIT_SEED)
        noise = torch.Generator(device="cpu").manual_seed(SPLIT_SEED)
        model = ConditionalVAE(dimension).to(device)
        initial_readout = model.readout.weight.detach().clone()
        parameters = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=budget.learning_rate, weight_decay=.01)
        rows = histories[beta] = []
        reference, reference_epoch = float("inf"), 0
        with _tracked_run(args.wandb, "train", f"cvae-scale{n_scenes}-beta{beta:g}",
                          dict(config, beta=beta, parameters=parameters), output) as run:
            for epoch in range(budget.max_epochs + 1):
                weight = beta * min(epoch / budget.warmup_epochs, 1)
                training, updates = {}, 0
                if epoch:
                    batches = _batches(train, device, args.workers, SPLIT_SEED + epoch)
                    updates = epoch * len(batches)
                    training = train_epoch(model, batches, device, optimizer, weight,
                                           noise, RECONSTRUCTION_SCALE)
                diagnostic_weight = weight if diagnostic_train is not None else None
                validation, val_objective = _evaluate(model, validation_batches, device, diagnostic_weight)
                energy = validation["energy"]
                if epoch == 0 and (validation["pairwise_distance"] != 0
                                   or validation["mean_mse"] != validation["persistence_mse"]):
                    raise ValueError("initialized CVAE differs from persistence")
                if epoch == 0 or energy < reference - abs(reference) * budget.relative_improvement:
                    reference, reference_epoch = energy, epoch
                if (energy, epoch, beta) < best:
                    best = (energy, epoch, beta)
                    torch.save(model.state_dict(), checkpoint)
                row = {"epoch": epoch, "updates": updates, "beta": weight,
                       "train": training, "validation": validation}
                if diagnostic_train is not None:
                    train_prior, train_objective = _evaluate(model, diagnostic_train, device, weight)
                    row["matched"] = {
                        "train": dict(train_objective, prior_energy=train_prior["energy"],
                                      prior_mean_mse=train_prior["mean_mse"]),
                        "validation": dict(val_objective, prior_energy=energy,
                                           prior_mean_mse=validation["mean_mse"]),
                    }
                rows.append(row)
                print(json.dumps({"candidate_beta": beta, **row}), flush=True)
                if run is not None:
                    logged = {"updates": updates, "kl_weight": weight}
                    logged.update({f"{split}_{key}": value for split in ("train", "validation")
                                   for key, value in row[split].items()})
                    logged.update({f"matched_{split}_{key}": value
                                   for split, metrics in row.get("matched", {}).items()
                                   for key, value in metrics.items()})
                    run.log(logged, step=epoch)
                if epoch >= budget.min_epochs and epoch - reference_epoch >= budget.patience:
                    break
            if not any(r["train"].get("gradient_norm", 0) > 0 for r in rows) or torch.equal(
                model.readout.weight, initial_readout
            ):
                raise ValueError("CVAE optimizer did not update the readout")
            if run is not None:
                tracking[str(beta)] = {"name": run.name, "url": run.url}
                run.summary["min_validation_energy"] = min(r["validation"]["energy"] for r in rows)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    replay = validate(model, validation_batches, device)
    selected_row = histories[best[2]][best[1]]
    selected = selected_row["validation"]
    if diagnostic_train is not None:
        config["selected_matched_diagnostics"] = selected_row["matched"]
    for metric, value in replay.items():
        if not np.isclose(value, selected[metric], rtol=1e-6, atol=1e-10):
            raise ValueError(f"selected checkpoint failed validation replay for {metric}")
    # Local import keeps the assessment entry point independent of the fitting CLI.
    from .bottle_scale_cvae_score import selected_validation_projection

    write_json(output / "validation-projection.json", selected_validation_projection(
        model, cache.anchors(), oracle_directory, oracle_sha, device, args.workers,
    ))
    write_json(output / "curves.json", histories)
    selection = output / "selection.json"
    write_json(selection, {
        **config, "selected_epoch": best[1], "selected_beta": best[2], "validation": replay,
        "parameters": parameters, "wandb_runs": tracking, "wall_seconds": time.monotonic() - started,
        "diagnostic_oracle_sha256": oracle_sha, "checkpoint_replay": True,
        "files_sha256": {name: _sha256(output / name) for name in file_names},
    })
    print(_sha256(selection), flush=True)
    return selection


def load_selection(path, digest, development_sha, scenes, device):
    record = verified_json(path, digest)
    file_names = (*FILE_NAMES, DIAGNOSTIC_FILE) if scenes == 700 else FILE_NAMES
    if (record["development_index_sha256"] != development_sha or record["train_scenes"] != scenes
            or record["family"] != "conditional_vae" or record["prior_draws"] != DRAW_COUNT
            or record["evaluation_seed"] != EVAL_SEED or record["latent_dimensions"] != LATENTS
            or set(record["files_sha256"]) != set(file_names)):
        raise ValueError("CVAE selection does not match the development cache or model protocol")
    if scenes == 700 and (
        record["matched_diagnostics"]["train_membership_sha256"] != record["files_sha256"][DIAGNOSTIC_FILE]
        or record["matched_diagnostics"]["validation_pairs"] != record["validation_pairs"]
        or record["matched_diagnostics"]["seed"] != DIAGNOSTIC_SEED
    ):
        raise ValueError("matched train diagnostic membership differs")
    for name, sha in record["files_sha256"].items():
        if _sha256(path.parent / name) != sha:
            raise ValueError(f"CVAE selection file differs: {name}")
    model = ConditionalVAE(record["dimension"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(path.parent / "cvae.pt", map_location=device, weights_only=True))
    return model, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("index_sha")
    parser.add_argument("output", type=Path)
    parser.add_argument("--oracle", type=Path, required=True, help="original #73 run root")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    args = parser.parse_args()
    fit(load_index(args.index, "development", args.index_sha), args.output, args,
        args.oracle / "fitted-retry1", ORIGINAL_DIGESTS["oracle"])


if __name__ == "__main__":
    main()
