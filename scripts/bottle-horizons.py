"""Fit current, actual-future and forecast classifiers at a fixed bottle horizon."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import torch

from cv_final_project.bottle_horizons import (
    HORIZONS, SEEDS, fit_horizon, load_horizon, static_config, verify_reference,
)
from cv_final_project.stream_tune import save_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("pooled", "events", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--horizon", type=int, required=True, choices=HORIZONS)
    cli.add_argument("--seed", type=int, required=True, choices=SEEDS)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--reference", metavar=("CURRENT_BUILD", "MLP_BUILD"), type=Path, nargs=2)
    args = cli.parse_args()
    if args.reference and args.horizon != 40:
        cli.error("--reference is only available at 40 frames")
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        cli.error("CUDA runs require exactly one visible GPU")

    import wandb

    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    raw, metadata, coverage, digest = load_horizon(args.pooled, args.events, args.horizon, device)
    args.output.mkdir(parents=True, exist_ok=False)
    config = static_config(args.horizon, args.seed)
    config.update(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        global_sha256=digest, torch=str(torch.__version__), device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        train_windows=int(raw["train"].sum()), validation_windows=len(metadata["row"]),
        split_scenes=coverage["split_scenes"],
    )
    save_json(args.output / "config.json", config)
    save_json(args.output / "coverage.json", coverage)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"ablation-mlp-bottle-h{args.horizon}frames-seed{args.seed}-{stamp}"
    with wandb.init(
        entity="cv-final-project", project="libero-forecasting", name=name,
        config=config, dir=str(args.output.resolve()),
    ) as run:
        print(run.url, flush=True)
        results = fit_horizon(raw, config, metadata, args.output, run.log)
        if args.reference:
            results["two_second_replay"] = verify_reference(
                args.output / "validation.npz", *args.reference, args.seed,
            )
        results["url"] = run.url
        save_json(args.output / "results.json", results)
    print("SUCCESS", flush=True)


if __name__ == "__main__":
    main()
