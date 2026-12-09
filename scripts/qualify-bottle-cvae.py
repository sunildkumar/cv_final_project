"""Recover a known two-mode conditional distribution with the production CVAE."""

import argparse
import json

import torch
from torch.utils.data import TensorDataset

from cv_final_project.bottle_dynamics import _batches
from cv_final_project.bottle_scale_cvae import (
    ConditionalVAE, RECONSTRUCTION_SCALE, common_noise, distribution_metrics, prior_batch, train_epoch,
)


def fixture(samples, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    condition = torch.randint(2, (samples,), generator=generator, device="cpu")
    probability = torch.where(condition == 0, .25, .75)
    mode = (torch.rand(samples, generator=generator, device="cpu") < probability).float() * 2 - 1
    prototype = torch.tensor([1., 1., 1., 1.], device="cpu")
    current = (condition[:, None] * 2 - 1) * prototype
    tokens = current[:, None].expand(-1, 16, -1).clone()
    future = current + mode[:, None] * prototype
    return TensorDataset(tokens, current, future)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=48)
    parser.add_argument("--beta", type=float, default=.01)
    parser.add_argument("--reconstruction-scale", type=float, default=RECONSTRUCTION_SCALE)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    torch.manual_seed(2026)
    model = ConditionalVAE(4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    noise = torch.Generator(device="cpu").manual_seed(2026)
    train, val = fixture(128, 51), fixture(128, 53)

    for epoch in range(1, args.epochs + 1):
        training = train_epoch(model, _batches(train, device, 0, 2026 + epoch), device, optimizer,
                               args.beta * min(epoch / 12, 1), noise, args.reconstruction_scale)

    model.eval()
    generator = common_noise()
    sample_residual, conditional, energy, reference = [], [], [], []
    with torch.inference_mode():
        for inputs, current, target in _batches(val, device, 0):
            draws, center, _ = prior_batch(model, inputs, current, device, generator)
            conditional.append(current[:, 0] > 0)
            sample_residual.append((draws - current[:, None]).mean(dim=-1))
            energy.append(distribution_metrics(draws, target, center)["energy"])
            # The exact squared-error conditional mean of the data-generating process.
            true_mean = current + (.5 * current[:, :1])
            reference.append((target - true_mean).square().mean(dim=-1).sqrt())
    condition = torch.cat(conditional)
    residual = torch.cat(sample_residual)
    modes = []
    for c in (False, True):
        values = residual[condition == c]
        left = (values < -.5).float().mean().item()
        right = (values > .5).float().mean().item()
        modes.append({"condition": int(c), "lower_mode_mass": left,
                      "upper_mode_mass": right, "between_modes_mass": 1 - left - right,
                      "rms_distance_to_nearest_mode": (values.abs() - 1).square().mean().sqrt().item(),
                      "prior_spread_sd": values.std(dim=1).mean().item()})
    result = {
        "train_attempts": len(train), "validation_attempts": len(val), "epochs": args.epochs,
        "beta": args.beta, "reconstruction_scale": args.reconstruction_scale, "training_final": training, "cases": modes, "prior_energy": torch.cat(energy).mean().item(),
        "analytic_mean_energy": torch.cat(reference).mean().item(),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
