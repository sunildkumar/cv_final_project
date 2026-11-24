"""CPU checks for the frozen pilot's image-only reference scores."""

import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pytest

from cv_final_project.synthetic_pilot_baselines import main, score_baselines


def _observed(root, relative, centers):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=1)
        stream.width, stream.height, stream.pix_fmt = 42, 14, "gray"
        for x, y in centers:
            pixels = np.zeros((14, 42), dtype=np.uint8)
            pixels[y, x] = 255
            frame = av.VideoFrame.from_ndarray(pixels, format="gray")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "fps": 1,
        "frame_count": len(centers),
        "width": 42,
        "height": 14,
        "frame_offset": 2,
        "local_frame_range": [0, len(centers) - 1],
    }


@pytest.fixture
def source_manifest(tmp_path):
    moving = _observed(
        tmp_path, Path("test/observed/moving.mkv"), [(3 + i**2, 2 + i) for i in range(4)]
    )
    stationary = _observed(tmp_path, Path("test/observed/static.mkv"), [(4, 10)] * 4)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "records": [
            # Other splits may be absent from the machine used to score this split.
            {"sample_id": "train-unused", "split": "train", "observed": {"path": "missing.mkv"}},
            {
                "sample_id": "moving", "split": "test", "observed": moving,
                "future": {"path": "future-deliberately-not-present.mkv"},
                "observed_clip_ranges": [[2, 4], [3, 5]],
                "cutoff_frame": 5, "target_frame": 8, "target_xy": [39, 8],
            },
            {
                "sample_id": "stationary", "split": "test", "observed": stationary,
                "future": {"path": "future-also-not-present.mkv"},
                "observed_clip_ranges": [[2, 4], [3, 5]],
                "cutoff_frame": 5, "target_frame": 8, "target_xy": [4, 10],
            },
        ],
    }))
    return manifest


def test_selected_split_pixel_metrics_and_report(source_manifest, tmp_path):
    output = tmp_path / "metrics" / "baselines.json"
    args = ["--source-manifest", str(source_manifest), "--split", "test", "--output", str(output)]
    main(args)
    report = json.loads(output.read_text())
    assert report["split"] == "test"
    assert report["sample_count"] == 2
    assert report["horizon_seconds"] == 3
    assert report["source_manifest_sha256"] == hashlib.sha256(source_manifest.read_bytes()).hexdigest()
    assert [row["sample_id"] for row in report["samples"]] == ["moving", "stationary"]
    first = report["samples"][0]
    assert (first["cutoff_frame"], first["target_frame"]) == (5, 8)
    assert first["target_xy_pixels"] == [39, 8]
    assert first["predicted_xy_pixels"]["persistence"] == [12, 5]
    assert first["predicted_xy_pixels"]["quadratic_centroid"] == pytest.approx([39, 8])
    persistence = np.hypot(27, 3)
    assert first["euclidean_error_pixels"]["persistence"] == pytest.approx(persistence)
    assert report["baselines"]["persistence"]["sample_count"] == 2
    assert report["baselines"]["persistence"]["mean_euclidean_error_pixels"] == pytest.approx(
        persistence / 2
    )
    assert report["baselines"]["quadratic_centroid"]["mean_euclidean_error_pixels"] == pytest.approx(0)
    with pytest.raises(SystemExit):
        main(args)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("cutoff_frame", 4, r"ending at cutoff and a \+3 s label"),
        ("target_frame", 9, r"ending at cutoff and a \+3 s label"),
        ("observed_clip_ranges", [[2, 2], [4, 5]], "complete baseline context"),
        ("observed_clip_ranges", [[3, 5]], "complete baseline context"),
        ("target_xy", [42, 10], "native pixel bounds"),
        ("target_xy", [float("nan"), 10], "native pixel bounds"),
    ],
)
def test_rejects_wrong_timing_and_pixel_labels(source_manifest, key, value, message):
    manifest = json.loads(source_manifest.read_text())
    manifest["records"][1][key] = value
    source_manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        score_baselines(source_manifest, split="test")


def test_fails_when_observed_video_bytes_differ_from_manifest(source_manifest):
    manifest = json.loads(source_manifest.read_text())
    manifest["records"][1]["observed"]["sha256"] = "0" * 64
    source_manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        score_baselines(source_manifest, split="test")


def test_requires_existing_split(source_manifest):
    with pytest.raises(ValueError, match="no samples for split"):
        score_baselines(source_manifest, split="validation")
