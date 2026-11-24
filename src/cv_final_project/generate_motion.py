"""CLI: uv run --locked python -m cv_final_project.generate_motion --help."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from .motion_baselines import run_baselines
from .synthetic import MotionConfig, MotionDataset, render_frames, save_sample


def write_preview(dataset: MotionDataset, path: Path) -> None:
    """Contact sheet: observed frames then future frames, clearly separated."""
    c = dataset.config
    sample = dataset[0]
    future = render_frames(sample.target_positions, c, sample.radius, sample.shape)
    panels = np.concatenate([sample.frames, future])[:, 0]
    scale, margin, caption = 3, 8, 26
    width = c.width * scale
    sheet = Image.new("RGB", ((width + margin) * len(panels) + margin,
                             c.height * scale + caption + 2 * margin), "#202020")
    draw = ImageDraw.Draw(sheet)
    for i, frame in enumerate(panels):
        x = margin + i * (width + margin)
        sheet.paste(Image.fromarray(frame).resize((width, c.height * scale)), (x, caption + margin))
        if i < c.context_frames:
            label = f"input t={i * c.dt:g}s"
        else:
            label = f"TARGET +{c.horizons[i-c.context_frames] * c.dt:g}s"
        draw.text((x, margin), label, fill="white" if i < c.context_frames else "#ffbe55")
    sheet.save(path)


def export_dataset(config: MotionConfig, output: Path) -> dict:
    """Stream one NPZ per sample. Refuse an existing output directory."""
    output.mkdir(parents=True, exist_ok=False)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    manifest = {
        "schema_version": 1, "config": config.to_dict(),
        "environment": {"python": platform.python_version(), "numpy": version("numpy"),
                        "pillow": version("pillow"), "platform": platform.platform(),
                        "device": "CPU", "git_revision": revision, "git_dirty": dirty},
        "frames": "uint8 [context_frames, 1, height, width]; observed history only",
        "targets": "float64 [len(horizons), 2]; (x,y) pixel centers",
        "speed_semantics": "initial speed at t=0 in pixels/second",
        "motion": "p(t)=p0+v0*t+0.5*a*t^2; no boundary interactions",
        "diagnostics": "observed_positions and motion parameters are privileged; do not feed models",
        "splits": {},
    }
    for split in config.splits:
        directory = output / split.name
        directory.mkdir()
        dataset = MotionDataset(config, split.name)
        for index, sample in enumerate(dataset):
            save_sample(directory / f"{index:06d}.npz", sample)
        write_preview(dataset, output / f"preview-{split.name}.png")
        manifest["splits"][split.name] = {"size": split.size, "files": f"{split.name}/NNNNNN.npz"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON overrides for the selected export profile")
    parser.add_argument("--output", type=Path, required=True, help="new directory, e.g. outputs/motion-v1")
    parser.add_argument(
        "--format", choices=("npz", "paired-video"), default="npz",
        help="NPZ arrays (default) or paired 9 fps observed and future videos",
    )
    parser.add_argument("--baselines", action="store_true", help="also fit/evaluate centroid sanity baselines")
    args = parser.parse_args(argv)
    try:
        if args.format == "paired-video":
            from .synthetic_video import export_paired_videos, paired_motion_config

            if args.baselines:
                raise ValueError("--baselines is supported only for NPZ export")
            if args.config is None:
                raise ValueError("paired-video requires an explicit --config")
            overrides = json.loads(args.config.read_text())
            config = paired_motion_config(overrides)
            export_paired_videos(config, args.output)
        else:
            config = MotionConfig.from_json(args.config) if args.config else MotionConfig()
            if args.baselines and not any(s.name == "train" for s in config.splits):
                raise ValueError("baselines require a train split")
            export_dataset(config, args.output)
            if args.baselines:
                report = run_baselines(config)
                (args.output / "baseline_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    except (ValueError, TypeError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"Wrote {sum(s.size for s in config.splits)} examples to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
