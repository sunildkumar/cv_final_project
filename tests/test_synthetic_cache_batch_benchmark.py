"""CPU checks for grouped clip batching and legacy-cache parity."""

from pathlib import Path
import json

import numpy as np

from cv_final_project.synthetic_cache_batch_benchmark import _numeric, encode_record_blocks
from cv_final_project.synthetic_video import _write_video
from cv_final_project.video.folder_cache import _manifest_examples, cache_video_folder


class FakeEncoder:
    frames_per_clip = 3
    device = "cpu"
    clip_batch_size = 1

    def __init__(self):
        self.subbatch_sizes = []

    def encode(self, clips):
        groups = [
            clips[i:i + self.clip_batch_size]
            for i in range(0, len(clips), self.clip_batch_size)
        ]
        self.subbatch_sizes.extend(len(group) for group in groups)
        return clips[:, 0, :, 0, 0].astype(np.float32)


def test_cross_record_batches_and_tail_reproduce_legacy_arrays(tmp_path):
    source_root = tmp_path / "source"
    for role in ("observed", "future"):
        (source_root / role).mkdir(parents=True)
    records = []
    for index in range(5):
        base = index * 20
        observed = np.broadcast_to(
            np.arange(base, base + 5, dtype=np.uint8)[:, None, None], (5, 4, 6)
        ).copy()
        future = np.broadcast_to(
            np.arange(base + 5, base + 8, dtype=np.uint8)[:, None, None], (3, 4, 6)
        ).copy()
        records.append({
            "sample_id": str(index), "trajectory_id": f"trajectory-{index}", "split": "train",
            "observed": _write_video(source_root, Path(f"observed/{index}.mkv"), observed, 0),
            "future": _write_video(source_root, Path(f"future/{index}.mkv"), future, 5),
            "observed_clip_ranges": [[0, 2], [2, 4]], "cutoff_frame": 4, "target_frame": 6,
        })
    source = source_root / "manifest.json"
    source.write_text(json.dumps({"schema_version": 1, "records": records}))
    legacy_root = tmp_path / "legacy"
    legacy = cache_video_folder(
        source_root, legacy_root, FakeEncoder(), source_manifest=source, include_future=True,
    )
    examples, _ = _manifest_examples(source, source_root, include_future=True)
    grouped_encoder = FakeEncoder()
    grouped_files = []
    for index, (example, identity, arrays) in enumerate(
        encode_record_blocks(examples, grouped_encoder, clip_batch_size=4)
    ):
        assert example.sample_id == str(index)
        old = legacy["records"][index]
        assert identity == {key: old[key] for key in identity}
        payload = tmp_path / f"{index}.npz"
        np.savez_compressed(payload, **arrays)
        grouped_files.append(payload)
    assert grouped_encoder.subbatch_sizes == [4, 4, 4, 3]
    parity = _numeric([legacy_root / row["file"] for row in legacy["records"]], grouped_files)
    assert parity["compatible"] and parity["max_absolute_difference"] == 0.0


def test_parity_uses_absolute_difference_gate_as_well_as_allclose(tmp_path):
    reference, candidate = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(reference, observed_embeddings=np.array([[1000.0, 1000.0]], dtype=np.float32))
    np.savez(candidate, observed_embeddings=np.array([[1000.0, 1000.001]], dtype=np.float32))
    numeric = _numeric([reference], [candidate])
    assert numeric["allclose"] is True
    assert numeric["max_absolute_difference"] > 1e-4
    assert numeric["compatible"] is False
