"""Score observed-video centroid baselines on one explicitly selected S5 split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .motion_baselines import image_centroids
from .video.folder_cache import _ranges, _read_clips, _video


def _predictions(frames: np.ndarray, horizon_frames: int) -> dict[str, np.ndarray]:
    centers = image_centroids(frames)
    # Center time at cutoff and use frame units consistently for fit and prediction.
    times = np.arange(len(centers), dtype=np.float64) - (len(centers) - 1)
    basis = np.vander(times, 3, increasing=True)
    coefficients = np.linalg.lstsq(basis, centers, rcond=None)[0]
    return {
        "persistence": centers[-1],
        "quadratic_centroid": np.array([1.0, horizon_frames, horizon_frames**2]) @ coefficients,
    }


def score_baselines(source_manifest: str | Path, *, split: str) -> dict:
    """Return raw pixel errors for one split, only decoding observed videos.

    The baselines use one centroid for every unique frame through cutoff. The
    quadratic is fitted separately per example using observed centroids only.
    Native pixel labels are used solely to score the +3 s predictions.
    """
    source_path = Path(source_manifest).resolve()
    raw = source_path.read_bytes()
    manifest = json.loads(raw)
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or not isinstance(manifest.get("records"), list)
        or any(not isinstance(record, dict) for record in manifest["records"])
    ):
        raise ValueError("expected a schema_version 1 source video manifest")
    selected = [record for record in manifest["records"] if record.get("split") == split]
    if not selected:
        raise ValueError(f"no samples for split {split!r}")

    rows = []
    seen_ids = set()
    for record in selected:
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in seen_ids:
            raise ValueError(f"missing or duplicate sample ID {sample_id!r} in split {split!r}")
        seen_ids.add(sample_id)

        try:
            video = _video(record["observed"], source_path.parent)
            if "future" in video.path.relative_to(source_path.parent).parts[:-1]:
                raise ValueError("observed video is inside a future folder")
            cutoff = record["cutoff_frame"]
            target_frame = record["target_frame"]
            if (
                type(cutoff) is not int
                or type(target_frame) is not int
                or video.frame_count < 3
                or cutoff != video.frame_offset + video.frame_count - 1
                or target_frame - cutoff != 3 * video.fps
            ):
                raise ValueError("need at least three observed frames ending at cutoff and a +3 s label")
            ranges = _ranges(record["observed_clip_ranges"], cutoff, video.frame_offset)
            if ranges[0][0] != video.frame_offset or any(
                following[0] > previous[1] + 1
                for previous, following in zip(ranges, ranges[1:])
            ):
                raise ValueError("observed clip ranges must cover the complete baseline context")
            xy = record["target_xy"]
            if (
                not isinstance(xy, list)
                or len(xy) != 2
                or any(type(value) not in (int, float) for value in xy)
            ):
                raise ValueError("target_xy must be two native pixel coordinates")
            target = np.asarray(xy, dtype=np.float64)
            if (
                not np.isfinite(target).all()
                or np.any(target < 0)
                or np.any(target > [video.width - 1, video.height - 1])
            ):
                raise ValueError("target_xy must be finite and within native pixel bounds")
            clips, _ = _read_clips(
                video, [(video.frame_offset, cutoff)], frames_per_clip=video.frame_count
            )
            # FFV1 pilot inputs are grayscale, so any RGB channel has the same intensity.
            frames = clips[0, :1].transpose(1, 0, 2, 3)
            predictions = _predictions(frames, target_frame - cutoff)
        except (KeyError, OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"sample {sample_id!r}: {exc}") from exc

        rows.append(
            {
                "sample_id": sample_id,
                "cutoff_frame": cutoff,
                "target_frame": target_frame,
                "target_xy_pixels": target.tolist(),
                "predicted_xy_pixels": {name: xy.tolist() for name, xy in predictions.items()},
                "euclidean_error_pixels": {
                    name: float(np.linalg.norm(xy - target)) for name, xy in predictions.items()
                },
            }
        )

    return {
        "schema_version": 1,
        "source_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "split": split,
        "sample_count": len(rows),
        "horizon_seconds": 3,
        "baselines": {
            name: {
                "sample_count": len(rows),
                "mean_euclidean_error_pixels": float(np.mean([
                    row["euclidean_error_pixels"][name] for row in rows
                ])),
            }
            for name in ("persistence", "quadratic_centroid")
        },
        "samples": rows,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = score_baselines(args.source_manifest, split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
