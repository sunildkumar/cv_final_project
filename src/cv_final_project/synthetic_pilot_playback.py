"""Render fixed S5 test predictions over the source videos without inference."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .synthetic_pilot_report import _artifact, _check_order, _digest, _require, _resolve, _target
from .synthetic_video import CUTOFF_FRAME, FPS, FUTURE_FRAMES, OBSERVED_FRAMES, TARGET_OFFSET
from .video.folder_cache import _read_clips, _video
from .video.server import write_rgb_video


_PANELS = {
    "current_clip_mlp": "M1  Current clip MLP",
    "causal_gru": "M2  Causal GRU",
    "future_embedding_gru": "M3  Auxiliary GRU",
    "causal_transformer": "M4  Causal transformer",
}
_TARGET_FRAME = CUTOFF_FRAME + TARGET_OFFSET
_TRUE = "#54ebe1"
_PREDICTION = "#ffb64a"


def _predictions(run_root, source_hash, test_rows, indices):
    binding_path = run_root / "validation-selections.json"
    selection = json.loads(binding_path.read_bytes())
    _require(
        [row["model"] for row in selection] == list(_PANELS),
        "expected pre-test checkpoint binding for all four models in order",
    )
    chosen, evidence, cache_hashes = {}, {}, set()
    for binding in selection:
        model = binding["model"]
        fit_path = _resolve(run_root, binding["fit_report"])
        checkpoint = _resolve(run_root, binding["checkpoint"])
        test_dir = _resolve(run_root, f"{model}/test")
        test_path = test_dir / "report.json"
        fit, test = _artifact(fit_path), _artifact(test_path)
        _require(
            fit_path == run_root / model / "fit/report.json"
            and fit["stage"] == "fit" and fit["status"] == "passed"
            and fit["config"]["model"] == model
            and fit["source_manifest_sha256"] == source_hash
            and test["stage"] == "test" and test["status"] == "passed"
            and test["config"]["model"] == model
            and test["source_manifest_sha256"] == source_hash
            and test["cache_manifest_sha256"] == fit["cache_manifest_sha256"]
            and test["test_metrics"]["sample_count"] == len(test_rows),
            f"{model} fit/test reports differ from the requested source",
        )
        _require(
            _digest(fit_path) == binding["fit_report_sha256"] == test["fit_report_sha256"]
            and _resolve(fit_path.parent, fit["selected_checkpoint"]) == checkpoint
            and fit["selected_checkpoint"] == test["selected_checkpoint"]
            and _digest(checkpoint) == binding["checkpoint_sha256"]
            == fit["selected_checkpoint_sha256"] == test["selected_checkpoint_sha256"],
            f"{model} saved selection differs from the pre-test binding",
        )
        predictions_path = _resolve(test_dir, test["predictions"])
        cache_hashes.add(test["cache_manifest_sha256"])
        predictions = _artifact(predictions_path)["records"]
        _check_order(predictions, test_rows, model)
        chosen[model] = []
        for index in indices:
            row, raw = predictions[index], test_rows[index]
            _require(
                row["split"] == "test" and row["trajectory_id"] == raw["trajectory_id"]
                and row["width"] == raw["observed"]["width"]
                and row["height"] == raw["observed"]["height"],
                f"{model} prediction does not match {raw['sample_id']}",
            )
            _target(row, raw, "target_xy_px")
            xy = row["prediction_xy_px"]
            _require(
                isinstance(xy, list) and len(xy) == 2
                and all(type(value) in (int, float) and math.isfinite(value) for value in xy),
                f"{model} prediction must be a finite pixel pair",
            )
            chosen[model].append(xy)
        evidence[model] = {
            "fit_report_sha256": binding["fit_report_sha256"],
            "checkpoint_sha256": binding["checkpoint_sha256"],
            "test_report_sha256": _digest(test_path),
            "predictions_sha256": _digest(predictions_path),
        }
    _require(len(cache_hashes) == 1, "all four test reports must use the same embedding cache")
    return chosen, evidence, cache_hashes.pop()


def _paired_frames(root, record):
    observed, future = (_video(record[key], root) for key in ("observed", "future"))
    _require(
        observed.path != future.path and observed.sha256 != future.sha256
        and observed.fps == future.fps == FPS
        and (observed.width, observed.height) == (future.width, future.height)
        and observed.frame_offset == 0 and observed.frame_count == OBSERVED_FRAMES
        and future.frame_offset == OBSERVED_FRAMES and future.frame_count == FUTURE_FRAMES
        and record["cutoff_frame"] == CUTOFF_FRAME and record["target_frame"] == _TARGET_FRAME,
        f"paired video timing or geometry differs for {record['sample_id']}",
    )
    chunks = []
    for video in (observed, future):
        bounds = (video.frame_offset, video.frame_offset + video.frame_count - 1)
        clip, _ = _read_clips(video, [bounds], frames_per_clip=video.frame_count)
        chunks.append(clip[0].transpose(1, 2, 3, 0))
    return np.concatenate(chunks)


def _marker(draw, xy, *, left, top, scale, radius, color, outline=False):
    x = left + (xy[0] + 0.5) * scale
    y = top + (xy[1] + 0.5) * scale
    area = (x - radius, y - radius, x + radius, y + radius)
    if outline:
        draw.ellipse(area, outline=color, width=2)
    else:
        draw.ellipse(area, fill=color)


def _composite(frames, target, predictions):
    height, width = frames.shape[1:3]
    scale = 3
    tile_width, tile_height = max(width * scale, 180) + 24, height * scale + 45
    canvas_size = (tile_width * 2, 52 + tile_height * 2)
    canvas_size = tuple(value + value % 2 for value in canvas_size)
    for index, pixels in enumerate(frames):
        canvas = Image.new("RGB", canvas_size, "#15202b")
        image = Image.fromarray(pixels).resize((width * scale, height * scale), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(canvas)
        phase = "Observed context" if index <= CUTOFF_FRAME else "Future ground truth"
        if index == CUTOFF_FRAME:
            phase = "CUTOFF  /  Last observed frame"
        elif index == _TARGET_FRAME:
            phase = "+3 s TARGET  /  Cyan ring: true position  /  Orange dot: prediction"
        draw.text((12, 10), phase, fill="#ffffff")
        draw.text((12, 28), f"Frame {index:03d}  /  {index / FPS:.2f} s", fill="#cbd5e1")
        for panel, (title, xy) in enumerate(zip(_PANELS.values(), predictions, strict=True)):
            left = (panel % 2) * tile_width + 12
            top = 75 + (panel // 2) * tile_height
            draw.text((left, top - 17), title, fill="#ffffff")
            canvas.paste(image, (left, top))
            if index == CUTOFF_FRAME:
                draw.rectangle((left - 2, top - 2, left + image.width, top + image.height),
                               outline="#f5d061", width=2)
            if index == _TARGET_FRAME:
                _marker(draw, target, left=left, top=top, scale=scale, radius=8,
                        color=_TRUE, outline=True)
                if 0 <= xy[0] <= width - 1 and 0 <= xy[1] <= height - 1:
                    _marker(draw, xy, left=left, top=top, scale=scale, radius=4, color=_PREDICTION)
                else:
                    draw.text((left, top + image.height + 3),
                              f"Prediction off canvas ({xy[0]:.1f}, {xy[1]:.1f})", fill=_PREDICTION)
        yield np.asarray(canvas)


def write_playbacks(run_root: Path, source_manifest: Path, output: Path) -> dict:
    """Write first/middle/last test playbacks and an input/output hash manifest."""
    root, source_path, output = (Path(path).resolve() for path in (run_root, source_manifest, output))
    _require(not output.is_relative_to(source_path.parent), "output must be outside source videos")
    source_hash = _digest(source_path)
    test_rows = [row for row in _artifact(source_path)["records"] if row["split"] == "test"]
    ids = [row["sample_id"] for row in test_rows]
    _require(len(ids) >= 3 and len(set(ids)) == len(ids), "expected at least three unique test IDs")
    indices = (0, len(ids) // 2, len(ids) - 1)
    predictions, evidence, cache_hash = _predictions(root, source_hash, test_rows, indices)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for rank, (label, index) in enumerate(zip(("first", "middle", "last"), indices, strict=True)):
        row = test_rows[index]
        frames = _paired_frames(source_path.parent, row)
        coordinates = [predictions[model][rank] for model in _PANELS]
        filename = f"{rank + 1:02d}-{label}.mp4"
        rendered = np.stack(list(_composite(frames, row["target_xy"], coordinates)))
        write_rgb_video(output / filename, rendered, FPS)
        results.append({
            "sample_id": row["sample_id"],
            "trajectory_id": row["trajectory_id"],
            "test_index": index,
            "file": filename,
            "sha256": _digest(output / filename),
            "observed_sha256": row["observed"]["sha256"],
            "future_sha256": row["future"]["sha256"],
            "target_xy_px": row["target_xy"],
            "prediction_xy_px": dict(zip(_PANELS, coordinates, strict=True)),
        })
    report = {
        "schema_version": 1,
        "source_manifest_sha256": source_hash,
        "cache_manifest_sha256": cache_hash,
        "selection": "first, upper-middle, last in source test order (zero-based indices)",
        "fps": FPS, "frame_count": OBSERVED_FRAMES + FUTURE_FRAMES,
        "cutoff_frame": CUTOFF_FRAME, "target_frame": _TARGET_FRAME,
        "future_local_target_frame": _TARGET_FRAME - OBSERVED_FRAMES,
        "models": evidence, "videos": results,
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = write_playbacks(args.run_root, args.source_manifest, args.output)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"playback: {exc}\n")
    print(f"Rendered {len(report['videos'])} qualitative playbacks in {args.output}")


if __name__ == "__main__":
    main()
