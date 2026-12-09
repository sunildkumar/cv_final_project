"""Run Task 3 fits in order, or score their fixed selections separately."""

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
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


def horizon_frames(seconds):
    value = Decimal(seconds) * 20
    if not value.is_finite() or value < 0 or value % 16:
        raise argparse.ArgumentTypeError("horizon must be a nonnegative multiple of 0.8 seconds")
    return int(value)


def variants(reset="off", horizon=None):
    if reset != "off":
        yield "reset", "mlp", 0
    if reset == "only":
        return
    yield "dino", "mlp", 0
    for model in WIDTHS:
        for weight in ((0,) if horizon == 0 else (0, 1)):
            yield "vjepa", model, weight


def production_plan(cache, target="completion", reset="off", reset_manifest=None):
    """Bind both merged caches, the source revision and scene assignments."""
    plan = {"git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "fits": list(variants(reset)), "widths": WIDTHS}
    if target != "completion":
        plan["target"] = target
    reference = None
    fields = ("episode_id", "scene_id", "scene_sha256", "video_sha256", "split",
              "first_success_frame", "frames", "fps", "plan_sha256", "receipt_sha256")
    manifests = {"dino": "dinov2", "vjepa": "vjepa2"}
    if reset != "off":
        if target != "monitor":
            raise ValueError("reset control requires monitor target")
        manifests["reset"] = "dinov2"
        plan["reset_mode"] = reset
    for folder, encoder in manifests.items():
        path = reset_manifest if folder == "reset" and reset_manifest else cache / folder / "manifest.jsonl"
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if Counter(r["scene_id"] for r in rows) != Counter({i: 5 for i in range(200)}):
            raise ValueError("expected five attempts per production scene")
        scenes = {}
        for row in rows:
            scene = row["scene_id"]
            expected = "train" if scene < 140 else "val" if scene < 170 else "test"
            split = "val" if row["split"] == "validation" else row["split"]
            if split != expected or scenes.setdefault(scene, row["scene_sha256"]) != row["scene_sha256"]:
                raise ValueError("unexpected scene split or identity")
            if (row.get("frame_source") == "reset") != (folder == "reset"):
                raise ValueError("incorrect reset frame source")
            geometry = (1, 0) if folder == "reset" else (16, 16)
            if row["encoder"] != encoder or (row["clip_frames"], row["stride"]) != geometry:
                raise ValueError("unexpected encoder or clip geometry")
        if len(set(scenes.values())) != 200 or len({r["plan_sha256"] for r in rows}) != 1:
            raise ValueError("duplicate scenes or mixed collection plans")
        if len({(r["model_id"], r["revision"]) for r in rows}) != 1:
            raise ValueError("mixed encoder revisions")
        if folder == "dino":
            dino = rows[0]["model_id"], rows[0]["revision"]
        if folder == "reset" and (rows[0]["model_id"], rows[0]["revision"]) != dino:
            raise ValueError("reset and latest must use the same DINO revision")
        episodes = sorted(tuple(r[key] for key in fields) for r in rows)
        if reference is not None and episodes != reference:
            raise ValueError("encoder manifests describe different rollouts")
        reference = episodes
        plan[folder] = {"sha256": hashlib.sha256(raw).hexdigest(), "revision": rows[0]["revision"]}
        plan["collection"] = rows[0]["plan_sha256"]
    return json.dumps(plan, indent=2, sort_keys=True) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=["completion", "timeout", "monitor"], default="completion")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--monitor-smoke", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--only", help="One variant, e.g. vjepa-gru-1")
    parser.add_argument("--horizon", type=horizon_frames, help="Future state horizon in seconds")
    parser.add_argument("--reset", choices=("off", "include", "only"), default="off")
    parser.add_argument("--reset-manifest", type=Path)
    args = parser.parse_args()
    if args.horizon is not None and args.target != "monitor":
        parser.error("forecast horizon requires monitor")
    if args.reset != "off" and args.target != "monitor":
        parser.error("reset requires monitor")
    if args.reset_manifest and args.reset == "off":
        parser.error("specify --reset include or only")
    if bool(args.labels) != (args.target == "monitor") or (args.labels and args.pilot):
        parser.error("use --labels exclusively with --target monitor and production caches")
    if args.monitor_smoke and (not args.labels or args.stage != "fit"):
        parser.error("monitor smoke uses only the fit stage and internal training scenes")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.pilot and (args.output / "plan.json").exists():
        parser.error("use a separate pilot directory")
    if not args.pilot:
        if any(args.output.glob("pilot-*.jsonl")):
            parser.error("use a separate production directory")
        frozen = args.output / "plan.json"
        plan = production_plan(args.cache, args.target, args.reset, args.reset_manifest)
        if args.labels:
            protocol = json.loads(plan)
            if args.horizon is not None:
                protocol.update(horizon_frames=args.horizon, fits=list(variants(args.reset, args.horizon)))
            protocol.update(labels_sha256=hashlib.sha256(args.labels.read_bytes()).hexdigest(),
                            monitor_smoke=args.monitor_smoke)
            plan = json.dumps(protocol, indent=2, sort_keys=True) + "\n"
        if not frozen.exists() and args.stage == "fit":
            with frozen.open("x") as stream:
                stream.write(plan)
        if frozen.read_text() != plan:
            parser.error("production inputs or source revision changed")
        if args.stage == "test":
            if args.target in ("timeout", "monitor"):
                seal = json.loads((args.output / "frozen-selections.json").read_text())
            for encoder, model, weight in variants(args.reset, args.horizon):
                selection = args.output / f"{encoder}-{model}-{weight}" / "selection.json"
                if not selection.is_file():
                    parser.error(f"freeze all validation selections first, missing {selection}")
                if args.target in ("timeout", "monitor") and hashlib.sha256(selection.read_bytes()).hexdigest() != seal[selection.parent.name]:
                    parser.error(f"changed selection: {selection}")
    matched = False
    failed = []
    for encoder, model, weight in variants(args.reset, args.horizon):
        name = f"{encoder}-{model}-{weight}"
        if args.only and name != args.only:
            continue
        matched = True
        manifest = args.cache / encoder / "manifest.jsonl"
        if encoder == "reset" and args.reset_manifest:
            manifest = args.reset_manifest
        if args.pilot:
            temporary = args.output / f"pilot-{encoder}.jsonl"
            if not temporary.exists():
                pilot_manifest(manifest, temporary)
            manifest = temporary
        fit = args.output / name
        command = [sys.executable, "-m", "cv_final_project.task3_train", args.stage,
                   "--manifest", str(manifest), "--wandb", "disabled" if args.pilot or args.monitor_smoke else "online"]
        if args.labels:
            command.extend(["--labels", str(args.labels)])
        if args.horizon is not None:
            command.extend(["--horizon-frames", str(args.horizon)])
        if args.monitor_smoke:
            command.append("--monitor-smoke")
        if args.stage == "fit":
            command.extend(["--output", str(fit), "--device", args.device, "--target", args.target,
                            "--encoder", "dinov2" if encoder in ("dino", "reset") else "vjepa2",
                            "--backbone", model, "--width", str(WIDTHS[model]), "--depth", "2",
                            "--weight", str(weight), "--epochs", "2" if args.pilot or args.monitor_smoke else "100"])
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
