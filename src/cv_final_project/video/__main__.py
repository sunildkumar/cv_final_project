"""Inspect, import, batch, and encode real episode recordings."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import VideoWindowDataset, WindowConfig, iter_batches
from .lerobot import DATASET_ID, DATASET_REVISION, DEFAULT_CAMERA, fetch_lerobot, import_lerobot


def preview(sample, path):
    frames = sample["observed"][-1].transpose(1, 2, 3, 0)
    selected = np.linspace(0, len(frames) - 1, min(8, len(frames)), dtype=int)
    height, width = frames.shape[1:3]
    sheet = Image.new("RGB", (len(selected) * width, height + 24), "black")
    draw = ImageDraw.Draw(sheet)
    for panel, index in enumerate(selected):
        sheet.paste(Image.fromarray(frames[index]), (panel * width, 24))
        draw.text((panel * width + 4, 4), f't={sample["observed_times"][-1, index]:.2f}s', fill="white")
    sheet.save(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("fetch", "import"):
        p = commands.add_parser(command)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True, help="new manifest JSON path")
        p.add_argument("--episode-ids", nargs="+", type=int, required=True)
        p.add_argument("--camera", default=DEFAULT_CAMERA)
        p.add_argument("--split", default="train", help="explicit assignment, not an automatic evaluation split")
        p.add_argument("--repo-id", default=DATASET_ID if command == "fetch" else "local")
        p.add_argument("--revision", default=DATASET_REVISION if command == "fetch" else None)
        if command == "fetch":
            p.add_argument("--max-download-mb", type=float, default=1024)
    for command in ("inspect", "encode"):
        p = commands.add_parser(command)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--split", default="train")
        p.add_argument("--output", type=Path, required=True, help="new output directory")
        if command == "inspect":
            p.add_argument("--batch-size", type=int, default=1)
        else:
            from .encoder import MODEL_ID, MODEL_REVISION
            p.add_argument("--model-id", default=MODEL_ID)
            p.add_argument("--model-revision", default=MODEL_REVISION)
            p.add_argument("--device", default="cuda")
            p.add_argument("--clip-batch-size", type=int, default=1)
            p.add_argument("--max-windows", type=int, default=1,
                           help="bounded smoke default; set explicitly for a larger feature cache")
    args = parser.parse_args(argv)
    try:
        if args.command in ("fetch", "import"):
            kwargs = dict(root=args.root, output=args.output, episode_ids=args.episode_ids,
                          camera=args.camera, split=args.split, repo_id=args.repo_id, revision=args.revision)
            if args.command == "fetch":
                kwargs["max_download_mb"] = args.max_download_mb
            episodes = (fetch_lerobot if args.command == "fetch" else import_lerobot)(**kwargs)
            print(json.dumps({"manifest": str(args.output), "episodes": [
                {"id": e.episode_id, "task": e.task, "frames": len(e.timestamps), "fps": e.fps} for e in episodes]}, indent=2))
        else:
            config = WindowConfig.from_json(args.config)
            if args.output.exists():
                raise FileExistsError(args.output)
            if args.command == "inspect":
                dataset = VideoWindowDataset(args.manifest, config, args.split)
                batch = next(iter_batches(dataset, args.batch_size))
                args.output.mkdir(parents=True)
                preview(dataset[0], args.output / "observed-preview.png")
                report = {"source": dataset.source, "window_config": asdict(config),
                          "windows": len(dataset), "batch_shapes": {k: list(v.shape) for k, v in batch.items() if isinstance(v, np.ndarray)},
                          "first_task": batch["task"][0], "future_mask": batch["future_mask"].tolist(),
                          "scope": "decoded real frames; no encoder or simulator run"}
                (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps(report, indent=2))
            else:
                from .encoder import FrozenVJEPAEncoder, cache_features
                VideoWindowDataset(args.manifest, config, args.split)  # fail bad data settings before weights download
                encoder = FrozenVJEPAEncoder.from_pretrained(args.model_id, args.model_revision,
                                                             args.device, args.clip_batch_size)
                report = cache_features(args.manifest, config, args.split, encoder, args.output, args.max_windows)
                print(json.dumps({"cached_windows": report["cached_windows"], "model_revision": report["model_revision"],
                                  "windows": report["windows"]}, indent=2))
    except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
