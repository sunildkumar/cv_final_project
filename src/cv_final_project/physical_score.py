"""Score only the released physical pair on original moderate test scenes."""

import argparse
import json
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np
import torch

from .physical_audit import intervals
from .physical_data import metrics, targets
from .physical_train import PhysicalExperiment, States
from .raw_tokens import TokenHead
from .raw_train import make_loader, read, save, write_csv
from .task3_data import inventory
from .video.collection import digest

RELEASE = "53c5a82bba791a07e92066258065b2c72e13a09577f50023c7cc80d0f10ac6fb"


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"changed artifact {path}")
    return path


def main():
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    seal = read(checked(args.base / "physical-seal.json", RELEASE))
    args.seed, args.batch_size, args.device, args.workers, args.coefficient = (
        seal["seed"],
        8,
        "gpu",
        2,
        1.0,
    )
    fits = args.base / "production"
    for arm in ("direct", "aux"):
        checked(fits / arm / "config.json", seal[arm]["config"])
        checked(fits / arm / "best.pt", seal[arm]["checkpoint"])
    manifest = checked(
        Path(read(fits / "direct/config.json")["manifest"]), seal["manifest_sha256"]
    )
    rows = {r["episode_id"]: r for r in inventory(manifest) if r["split"] == "test"}
    if len(rows) != 150 or {int(r["scene_id"]) for r in rows.values()} != set(
        range(170, 200)
    ):
        raise ValueError("unexpected test cohort")
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for row in rows.values():
        checked(row["path"], row["sha256"])
        records.extend(targets(row, args.root, held_out=True))
    with (args.output / "states.jsonl").open("x") as stream:
        print(
            json.dumps(dict(manifest_sha256=digest(manifest), horizon_frames=64)),
            file=stream,
        )
        for r in records:
            print(json.dumps(r), file=stream)
    scale = np.array([seal["train_mean_cm"], seal["train_std_cm"]])
    current = np.array([r["current_cm"] for r in records])
    result = dict(copy=metrics(current, records), windows=len(records), seal=RELEASE)
    predictions = {}
    for arm in ("direct", "aux"):
        auxiliary = arm == "aux"
        model = TokenHead(auxiliary=auxiliary, outputs=7)
        model.load_state_dict(
            torch.load(fits / arm / "best.pt", map_location="cpu", weights_only=True)
        )
        exp = PhysicalExperiment(args, model, {}, None).to("cuda").eval()
        loader = make_loader(States(rows, records, scale, auxiliary), args)
        scores, values = exp.evaluation(
            loader, None, lambda: torch.autocast("cuda", dtype=torch.bfloat16)
        )
        write_csv(args.output / f"{arm}.csv", values)
        predictions[arm] = np.array(
            [[v[f"pred_cm_{i}"] for i in range(7)] for v in values]
        )
        result[arm] = scores
        result[arm + "_minus_copy"] = intervals(records, current, predictions[arm])
        config = dict(
            training=read(fits / arm / "config.json"),
            seal=RELEASE,
            checkpoint=seal[arm],
            seed=args.seed,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            states_sha256=digest(args.output / "states.jsonl"),
            windows=len(records),
            hardware=torch.cuda.get_device_name(),
        )
        with wandb.init(
            entity="cv-final-project",
            project="libero-forecasting",
            config=config,
            name=f"test-tokens-moderate-physical-{arm}-h64-seed{args.seed}-{uuid4().hex[:8]}",
            dir=str(args.output),
        ) as run:
            run.log(scores)
            result[arm + "_url"] = run.url
    result["aux_minus_direct"] = intervals(
        records, predictions["direct"], predictions["aux"]
    )
    save(args.output / "metrics.json", result)


if __name__ == "__main__":
    main()
