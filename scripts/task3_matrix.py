"""Run the nine Task 3 fits in order, or score their fixed selections separately."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

WIDTHS = {"mlp": 384, "rnn": 288, "gru": 128, "transformer": 128}


def pilot_manifest(source, destination):
    """Group the ten calibration scenes solely for disposable wiring checks."""
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if len(rows) != 50 or {r["scene_id"] for r in rows} != set(range(10)):
        raise ValueError("expected the 50-rollout calibration pilot")
    splits = ("train",) * 6 + ("val",) * 2 + ("test",) * 2
    with destination.open("x") as stream:
        for row in rows:
            if row["split"] != "pilot":
                raise ValueError("pilot-only split override")
            row["split"] = splits[row["scene_id"]]
            row["path"] = str((source.parent / row["path"]).resolve())
            print(json.dumps(row), file=stream)


def variants():
    yield "dino", "mlp", 0
    for model in WIDTHS:
        for weight in (0, 1):
            yield "vjepa", model, weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--only", help="One variant, e.g. vjepa-gru-1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    matched = False
    failed = []
    for encoder, model, weight in variants():
        name = f"{encoder}-{model}-{weight}"
        if args.only and name != args.only:
            continue
        matched = True
        manifest = args.cache / encoder / "manifest.jsonl"
        if args.pilot:
            temporary = args.output / f"pilot-{encoder}.jsonl"
            if not temporary.exists():
                pilot_manifest(manifest, temporary)
            manifest = temporary
        fit = args.output / name
        command = [sys.executable, "-m", "cv_final_project.task3_train", args.stage,
                   "--manifest", str(manifest), "--wandb", "disabled" if args.pilot else "online"]
        if args.stage == "fit":
            command.extend(["--output", str(fit), "--device", args.device,
                            "--encoder", "dinov2" if encoder == "dino" else "vjepa2",
                            "--backbone", model, "--width", str(WIDTHS[model]), "--depth", "2",
                            "--weight", str(weight), "--epochs", "2" if args.pilot else "100"])
        else:
            command.extend(["--fit", str(fit), "--output", str(args.output / f"{name}-test")])
        print(" ".join(command), flush=True)
        if subprocess.run(command).returncode:
            failed.append(name)
    if not matched:
        parser.error("unknown variant")
    if failed:
        raise SystemExit(f"failed variants: {failed}")


if __name__ == "__main__":
    main()
