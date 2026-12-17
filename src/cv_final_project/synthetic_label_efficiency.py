"""Run the SYN-R2 fixed-label-budget comparison with sealed paired scoring."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.nn import functional as F

from .synthetic_single_clip import publish, verified_manifest
from .synthetic_single_clip_fit import (
    PIXEL_SCALE, bootstrap_paired, build_model, epoch_pass, file_digest, load_split,
)

VARIANTS = ("direct", "joint")


def label_prefixes(n, budgets, seed):
    permutation = np.random.default_rng(seed).permutation(n)
    return {budget: permutation[:budget] for budget in budgets}


def labeled_training(arrays, rows, device):
    """Materialize only selected coordinate labels, separated from observations."""
    return (torch.as_tensor(arrays["observed"][rows], device=device),
            torch.as_tensor(arrays["pixel_xy"][rows] / PIXEL_SCALE, device=device))


def cycled_batches(n, generator):
    """Yield positions in the label bank, reshuffling independently each pass."""
    while True:
        yield from torch.randperm(n, generator=generator).tolist()


def xy_batches(observed_batches, label_stream):
    """Match the separate XY stream to the per-update auxiliary batch sizes."""
    if label_stream is None:
        return observed_batches
    return tuple(torch.tensor([next(label_stream) for _ in rows]) for rows in observed_batches)


def training_epoch(model, optimizer, inputs, xy, orders, auxiliary, weight):
    model.train()
    device = xy.device
    totals = []
    for label_rows, auxiliary_rows in zip(*orders, strict=True):
        label_rows = label_rows.to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction, shared_prediction = model(inputs[label_rows])
        coordinate_loss = F.mse_loss(prediction, xy[label_rows])
        pixel_error = torch.linalg.vector_norm(prediction - xy[label_rows], dim=1).mean() * PIXEL_SCALE
        loss = coordinate_loss
        terms = [coordinate_loss, pixel_error]
        if auxiliary is not None:
            if shared_prediction is None:
                raise ValueError("The joint model needs an auxiliary output")
            if not auxiliary[2]:
                _, shared_prediction = model(auxiliary[0][auxiliary_rows.to(device)])
            embedding_loss = F.mse_loss(shared_prediction, auxiliary[1][auxiliary_rows.to(device)])
            loss = loss + weight * embedding_loss
            terms.append(embedding_loss)
        loss.backward()
        optimizer.step()
        totals.append(torch.stack([loss, *terms]).detach() * len(label_rows))
    count = sum(len(rows) for rows in orders[0])
    sums = torch.stack(totals).sum(dim=0).cpu().tolist()
    metrics = dict(zip(("loss", "xy_mse", "error_px", "aux_mse"), (value / count for value in sums)))
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Nonfinite training loss or error")
    return metrics


def prepare(plan_path, r1, output, runtime_lock):
    plan = json.loads(plan_path.read_text())
    if file_digest(runtime_lock) != plan["fit_runtime_lock_sha256"]:
        raise ValueError("Unexpected frozen runtime lock")
    cache = verified_manifest(r1 / "development-cache.json", plan["development_cache_manifest_sha256"])
    train, val = (load_split(r1, cache["split_files"][split], split, auxiliary=True)
                  for split in ("train", "validation"))
    plan = {
        **plan, "plan_sha256": file_digest(plan_path),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "wandb", "numpy")},
    }
    budgets = {}
    output.mkdir(exist_ok=False)
    for seed in plan["seed"]:
        path = output / f"labels-seed{seed}.json"
        prefixes = label_prefixes(len(train["sample_id"]), plan["budgets"], seed)
        details = {budget: {"sample_id": train["sample_id"][rows].tolist(),
                            "trajectory_id": train["trajectory_id"][rows].tolist()} for budget, rows in prefixes.items()}
        publish(path, {"seed": seed, "budgets": details})
        budgets[str(seed)] = {"path": path.name, "sha256": file_digest(path)}
    publish(output / "execution.json", {**plan, "membership": budgets})
    return plan, train, val


def fit_one(variant, seed, budget, rows, train, val, plan, output):
    import wandb

    torch.manual_seed(seed)
    device = "cuda:0"
    model = build_model(variant, pretrained=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["learning_rate"],
                                  weight_decay=plan["weight_decay"])
    full = len(rows) == len(train["observed"])
    if full:
        rows = np.arange(len(rows))
    inputs, xy = labeled_training(train, rows, device)
    auxiliary = None
    if variant == "joint":
        auxiliary = (inputs if full else torch.as_tensor(train["observed"], device=device),
                     torch.as_tensor(train["future"], device=device), full)
    val_data = (torch.as_tensor(val["observed"], device=device),
                torch.as_tensor(val["pixel_xy"] / PIXEL_SCALE, device=device),
                torch.as_tensor(val["future"], device=device) if variant == "joint" else None)
    val_order = torch.arange(len(val["observed"]), device=device)
    generator = torch.Generator().manual_seed(seed)
    stream = None if full else cycled_batches(len(rows), torch.Generator().manual_seed(seed + 100000))
    tag = f"{variant}-n{budget}-seed{seed}"
    best = None
    history = []
    checkpoint = output / f"{tag}.pt"
    with wandb.init(entity="cv-final-project", project="synthetic-forecasting", mode="online",
                    dir=output, name=f"train-{variant}-synthetic-labels{budget}-seed{seed}-{output.name}",
                    config={**plan, "variant": variant, "labeled_training_count": budget,
                            "chosen_seed": seed, "execution_sha256": file_digest(output / "execution.json")}) as run:
        for epoch in range(1, plan["epochs"] + 1):
            observed = torch.randperm(len(train["observed"]), generator=generator).split(plan["batch_size"])
            labels = xy_batches(observed, stream)
            training = training_epoch(model, optimizer, inputs, xy, (labels, observed), auxiliary,
                                      plan["auxiliary_weight"])
            validation, _ = epoch_pass(model, val_data, val_order)
            row = {"epoch": epoch, "train": training, "validation": validation}
            history.append(row)
            run.log({"epoch": epoch, **{f"train/{key}": value for key, value in training.items()},
                     **{f"validation/{key}": value for key, value in validation.items()}})
            if best is None or validation["error_px"] < best["validation"]["error_px"]:
                best = row
                torch.save(model.state_dict(), checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)
            if epoch - best["epoch"] >= plan["patience"]:
                break
        history_path = output / f"{tag}-history.json"
        publish(history_path, history)
        run.summary["selected_epoch"] = best["epoch"]
        run.summary["selected_validation_error_px"] = best["validation"]["error_px"]
        print(f"{tag} selected epoch {best['epoch']}/{epoch}: {best['validation']['error_px']:.5f} px", flush=True)
        return {"tag": tag, "variant": variant, "budget": budget, "seed": seed, **best,
                "epochs_run": epoch, "history": history_path.name, "history_sha256": file_digest(history_path),
                "checkpoint": checkpoint.name, "checkpoint_sha256": file_digest(checkpoint), "wandb_url": run.url}


def fit(plan_path, r1, output, runtime_lock):
    plan, train, val = prepare(plan_path, r1, output, runtime_lock)
    selections = []
    for seed in plan["seed"]:
        for budget, rows in label_prefixes(len(train["sample_id"]), plan["budgets"], seed).items():
            for variant in VARIANTS:
                selections.append(fit_one(variant, seed, budget, rows, train, val, plan, output))
                publish(output / "completed-fits.json", selections)
    publish(output / "selections.json", {"execution_sha256": file_digest(output / "execution.json"),
                                          "selections": selections})


def score(r1, output, seal_sha):
    seal = verified_manifest(output / "selections.json", seal_sha)
    plan = verified_manifest(output / "execution.json", seal["execution_sha256"])
    selections = seal["selections"]
    expected = {(seed, budget, variant) for seed in plan["seed"] for budget in plan["budgets"]
                for variant in VARIANTS}
    if len(selections) != len(expected) or expected != {(r["seed"], r["budget"], r["variant"]) for r in selections}:
        raise ValueError("Expected one frozen checkpoint for every seed, budget and variant")
    for row in selections:
        history = verified_manifest(output / row["history"], row["history_sha256"])
        best = min(history, key=lambda entry: entry["validation"]["error_px"])
        if any(row[key] != value for key, value in best.items()):
            raise ValueError("Selected checkpoint did not minimize validation error")
        if file_digest(output / row["checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint bytes changed")
    with (output / "test-release.json").open("x") as receipt:
        json.dump({"selections_sha256": seal_sha, "test_cache_sha256": plan["test_cache_sha256"]}, receipt)
    test = load_split(r1, {"file": "test.npz", "sha256": plan["test_cache_sha256"], "examples": 2500},
                      "test", auxiliary=False)
    inputs = torch.as_tensor(test["observed"], device="cuda:0")
    xy = torch.as_tensor(test["pixel_xy"] / PIXEL_SCALE, device="cuda:0")
    order = torch.arange(len(inputs), device="cuda:0")
    predicted = {}
    errors = {}
    for row in selections:
        model = build_model(row["variant"], pretrained=False).to("cuda:0")
        model.load_state_dict(torch.load(output / row["checkpoint"], weights_only=True, map_location="cpu"))
        _, normalized = epoch_pass(model, (inputs, xy, None), order)
        pixels = normalized * PIXEL_SCALE
        predicted[row["tag"]] = pixels
        errors[(row["seed"], row["budget"], row["variant"])] = np.linalg.norm(
            pixels.astype(np.float64) - test["pixel_xy"], axis=1)
    results = {}
    for budget in plan["budgets"]:
        cohort = {variant: np.stack([errors[(seed, budget, variant)] for seed in plan["seed"]])
                  for variant in VARIANTS}
        paired = cohort["joint"] - cohort["direct"]
        metrics = {variant: values.mean(axis=1) for variant, values in {**cohort, "joint_minus_direct": paired}.items()}
        results[budget] = {name: {"by_seed": means.tolist(), "mean": means.mean(), "sample_sd": means.std(ddof=1)}
                           for name, means in metrics.items()}
        results[budget]["joint_minus_direct"]["trajectory_bootstrap_95_percent"] = bootstrap_paired(
            paired.mean(axis=0), draws=plan["bootstrap_draws"], seed=plan["bootstrap_seed"])
    path = output / "test-predictions.npz"
    with path.open("xb") as handle:
        np.savez(handle, sample_id=test["sample_id"], trajectory_id=test["trajectory_id"],
                 target_xy=test["pixel_xy"], **predicted)
    publish(output / "results.json", {"seeds": plan["seed"], "test_n": len(inputs), "budgets": results,
                                      "selections_sha256": seal_sha, "test_predictions_sha256": file_digest(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("r1", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--runtime-lock", type=Path)
    parser.add_argument("--seal-sha256")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one leased CUDA GPU")
    if args.stage == "fit":
        if args.plan is None or args.runtime_lock is None:
            parser.error("fit requires the frozen plan and runtime lock")
        fit(args.plan, args.r1, args.output, args.runtime_lock)
    else:
        if not args.seal_sha256:
            parser.error("score requires the frozen selection SHA-256")
        score(args.r1, args.output, args.seal_sha256)


if __name__ == "__main__":
    main()
