"""Extract and evaluate the declared SYN-R1 single-clip experiment."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .video.encoder import MODEL_ID, MODEL_REVISION, FrozenVJEPAEncoder
from .video.folder_cache import _decoded_sha256, _read_clips, _video

SPLITS = {"train": 5000, "validation": 2500, "test": 2500}
OBSERVED = (9, 72)
AUXILIARY = (36, 99)
SOURCE_SHA = "7fb34d4b53e60fabf6e64be90237b938040b964ce02c77656b835d54bf736ccb"
LEGACY_SHA = "980c03baa3abd942da651b9f7f978dd6f1a25e05fae1a164470992939402dd01"
SEED = 2026
BATCH_SIZE = 128
AUX_WEIGHT = 0.1
EPOCHS = {"resnet18": 40, "direct": 240, "joint": 240}
PATIENCE = 10


def publish(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def verified_manifest(path, expected_sha):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha:
        raise ValueError(f"Manifest SHA-256 mismatch: {path}")
    return json.loads(content)


def membership(source_path, cache_path):
    source = verified_manifest(source_path, SOURCE_SHA)
    cache = verified_manifest(cache_path, LEGACY_SHA)
    if (cache["source_manifest_sha256"], cache["model_id"], cache["model_revision"],
        cache["embedding_width"]) != (SOURCE_SHA, MODEL_ID, MODEL_REVISION, 1024):
        raise ValueError("Legacy observation cache provenance mismatch")
    labels = source["records"]
    encoded = {row["sample_id"]: row for row in cache["records"]}
    if (Counter(row["split"] for row in labels) != SPLITS
        or len(labels) != len({row["sample_id"] for row in labels})
        or len(labels) != len({row["trajectory_id"] for row in labels})
        or len(encoded) != len(cache["records"])
        or {row["sample_id"] for row in labels} != encoded.keys()):
        raise ValueError("Expected a one-to-one join on the fixed S5 membership")
    joined = []
    for row in labels:
        old = encoded[row["sample_id"]]
        if (row["split"], row["trajectory_id"], row["observed"]["sha256"],
            row["future"]["sha256"], row["observed"]["fps"], row["observed"]["width"],
            row["observed"]["height"], row["cutoff_frame"], row["target_frame"],
            old["observed_clip_ranges"][-1]) != (
                old["split"], old["trajectory_id"], old["observed_sha256"],
                old["future_sha256"], 9, 80, 80, 72, 99, list(OBSERVED)):
            raise ValueError(f"Unexpected identity or frame alignment: {row['sample_id']}")
        joined.append((row, old))
    return joined


def aligned_clip(observed, future):
    """Combine the observed tail with exactly the first 27 future frames."""
    if observed.shape[1] != 64 or future.shape[1] != 27:
        raise ValueError("Expected the declared 64-frame observation and 27 future frames")
    return np.concatenate((observed[:, AUXILIARY[0] - OBSERVED[0]:], future), axis=1)


def load_row(source_root, cache_root, pair, auxiliary):
    row, old = pair
    path = cache_root / old["file"]
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != old["archive_sha256"]:
        raise ValueError(f"Legacy archive SHA-256 mismatch: {path}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        ranges = old["observed_clip_ranges"]
        observed = archive["observed_embeddings"]
        if (archive["sample_id"].item() != row["sample_id"]
            or not np.array_equal(archive["observed_clip_ranges"], ranges)
            or observed.shape != (len(ranges), 1024)
            or observed.dtype != np.float32 or not np.isfinite(observed).all()):
            raise ValueError(f"Legacy observation archive metadata mismatch: {path}")
        embedding = observed[-1]
    old_video = _video(row["observed"], source_root)
    pixels, _ = _read_clips(old_video, [OBSERVED], 64)
    if _decoded_sha256(pixels[0]) != old["latest_clip_sha256"]:
        raise ValueError(f"Observation clip differs from legacy cache: {row['sample_id']}")
    clip = None
    if auxiliary:
        next_video = _video(row["future"], source_root)
        tail, _ = _read_clips(next_video, [(73, 99)], 27)
        clip = aligned_clip(pixels[0], tail[0])
    return embedding, pixels[0, :, -1], clip


def extract(source, legacy, output):
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Extraction requires one leased visible CUDA GPU")
    rows = membership(source, legacy)
    encoder = FrozenVJEPAEncoder(
        AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True),
        AutoVideoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True),
        device="cuda:0", clip_batch_size=2,
    )
    records = {}
    for split in ("train", "validation"):
        records[split] = prepare_split(source, legacy, output, rows, split, encoder)
    publish(output / "development-cache.json", {
        "source_manifest_sha256": SOURCE_SHA, "legacy_cache_manifest_sha256": LEGACY_SHA,
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "observed_frames": OBSERVED, "auxiliary_frames": AUXILIARY,
        "torch": torch.__version__, "cuda": torch.version.cuda, "split_files": records,
    })


def prepare_split(source, legacy, output, rows, split, encoder=None):
    selected = [pair for pair in rows if pair[0]["split"] == split]
    embeddings, frames, targets = [], [], []
    aux = encoder is not None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(selected), 8):
            batch = selected[start:start + 8]
            loaded = pool.map(lambda pair: load_row(source.parent, legacy.parent, pair, aux), batch)
            embedding_batch, frame_batch, clip_batch = zip(*loaded, strict=True)
            embeddings.extend(embedding_batch)
            frames.extend(frame_batch)
            if aux:
                targets.extend(encoder.encode(np.stack(clip_batch)))
            count = start + len(batch)
            if count % 256 == 0 or count == len(selected):
                print(f"{split} cache {count}/{len(selected)}", flush=True)
    path = output / f"{split}.npz"
    with path.open("xb") as handle:
        np.savez(handle, observed=np.stack(embeddings), image=np.stack(frames),
                 future=np.asarray(targets, dtype=np.float32),
                 pixel_xy=np.asarray([row["target_xy"] for row, _ in selected], dtype=np.float32),
                 sample_id=np.asarray([row["sample_id"] for row, _ in selected]),
                 trajectory_id=np.asarray([row["trajectory_id"] for row, _ in selected]))
    with path.open("rb") as handle:
        return {"file": path.name, "examples": len(selected),
                "sha256": hashlib.file_digest(handle, "sha256").hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify-membership", "extract"))
    parser.add_argument("source", type=Path)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.stage == "verify-membership":
        rows = membership(args.source, args.legacy)
        print(json.dumps(Counter(row["split"] for row, _ in rows)))
    elif args.output is None:
        parser.error("extract requires output")
    else:
        extract(args.source, args.legacy, args.output)


if __name__ == "__main__":
    main()
