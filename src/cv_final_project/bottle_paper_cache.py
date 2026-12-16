"""Extract repeated latest-frame features for the fixed bottle development cohort."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .bottle_raw_loader import pool_tokens
from .bottle_stream_fit import _matched_label_rows
from .video.bottle_oracle_cache import FPS, FRAMES, SIZE, write_json
from .video.bottle_raw_encode import BATCH_SIZE, _encoded_tokens, make_encoder
from .video.folder_cache import Video, _decoded_sha256, _package_versions, _read_clips, _sha256

PLAN = "7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60"
INDEX = "7b95873b46fc4aa5c6acbe10a086537087fad8dd8f193c066d7b088229fae49f"
LABELS = "ddc860d77396267e76f31ee5fb1efac71f8a89a78974e96b9b64722362d36844"
COUNTS = (33043, 1429)
WIDTH = 1024


def verify(path, digest):
    if _sha256(path) != digest:
        raise ValueError(f"unexpected SHA-256: {path}")
    return path


def load_cohort(raw, pilot):
    meta = json.loads(verify(raw / "pooled/index.json", INDEX).read_text())
    with np.load(verify(pilot / "labels.npz", LABELS), allow_pickle=False) as data:
        labels = dict(data)
    train, val = _matched_label_rows(labels, meta["representations"]["global"]["shape"][0])
    if (len(train), len(val)) != COUNTS:
        raise ValueError("unexpected matched split sizes")
    rows = np.concatenate((train, val))
    if len(np.unique(labels["current"][rows])) != len(rows):
        raise ValueError("duplicate current endpoint in the matched cohort")
    np.testing.assert_array_equal(labels["future"][rows], labels["current"][rows] + 4)
    return meta, labels, rows


def episode_jobs(raw, meta, labels, rows):
    data = json.loads(verify(raw / "plan.json", PLAN).read_text())
    if data["role"] != "development":
        raise ValueError("expected a development-only raw plan")
    positions = np.full(meta["representations"]["global"]["shape"][0], -1, dtype=np.int64)
    positions[labels["current"][rows]] = np.arange(len(rows))
    seen = 0
    for plan, episode in zip(data["episodes"], meta["episodes"], strict=True):
        if any(plan[k] != episode[k] for k in (
            "episode_id", "group_id", "split", "frames_total", "ends", "video_sha256"
        )) or episode["split"] not in ("train", "validation"):
            raise ValueError("raw plan and pooled episode identity differ")
        group = positions[episode["row_start"]:episode["row_stop"]]
        keep = group >= 0
        if not keep.any():
            continue
        dest = group[keep]
        selected = rows[dest]
        ends = np.asarray(episode["ends"])[keep]
        np.testing.assert_array_equal(ends, labels["end"][selected])
        np.testing.assert_array_equal(labels["train"][selected], episode["split"] == "train")
        np.testing.assert_array_equal(
            labels["scene"][selected], int(episode["group_id"].rsplit("-", 1)[1]),
        )
        video = Video(
            Path(plan["video_path"]), Fraction(FPS), 0, plan["video_sha256"],
            plan["frames_total"], SIZE, SIZE,
        )
        seen += len(dest)
        yield video, episode["split"], episode["episode_id"], ends, dest
    if seen != len(rows):
        raise ValueError("matched rows are not fully represented by the raw plan")


def pool(tokens):
    return pool_tokens(tokens, "4x4")


def qualify(raw, meta, labels, rows, jobs, encoder):
    ref = meta["representations"]["4x4"]
    spatial = np.load(verify(raw / "pooled" / ref["path"], ref["sha256"]), mmap_mode="r")
    evidence = []
    for split in ("train", "validation"):
        video, _, episode, ends, dest = next(
            job for job in jobs if job[1] == split and len(job[3]) >= BATCH_SIZE
        )
        ends = ends[:BATCH_SIZE].tolist()
        frames, _ = _read_clips(video, [(end, end) for end in ends], 1, intra_only=True)
        clips, _ = _read_clips(
            video, [(end - FRAMES + 1, end) for end in ends], FRAMES, intra_only=True,
        )
        np.testing.assert_array_equal(frames, clips[:, :, -1:])
        originals = np.stack([pool(t) for t in _encoded_tokens(video, ends, encoder)])
        np.testing.assert_array_equal(originals, spatial[labels["current"][rows[dest[:BATCH_SIZE]]]])
        repeated = np.stack([pool(t) for t in _encoded_tokens(video, ends, encoder, latest=True)])
        # Use an independent expansion of the decoded final frame as a parity check.
        expected = np.tile(clips[:, :, -1:], (1, 1, FRAMES, 1, 1))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, = encoder.token_batches(expected)
        np.testing.assert_array_equal(repeated, np.stack([pool(t) for t in tokens.half().cpu().numpy()]))
        if not np.isfinite(repeated).all() or np.array_equal(originals, repeated):
            raise ValueError("unexpected repeated-frame pooled features")
        evidence.append({
            "episode": episode, "split": split, "ends": ends,
            "frame_sha256": [_decoded_sha256(np.ascontiguousarray(x)) for x in frames],
            "original_pool_bitwise": True, "repeat_pool_bitwise": True,
            "maximum_pool_delta": float(np.max(np.abs(repeated - originals))),
        })
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "pilot", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("mode", choices=("smoke", "extract"))
    parser.add_argument("shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    meta, labels, rows = load_cohort(args.raw, args.pilot)
    jobs = list(episode_jobs(args.raw, meta, labels, rows))
    encoder = make_encoder()
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    receipt = {
        "plan_sha256": PLAN, "pooled_index_sha256": INDEX, "labels_sha256": LABELS,
        "row_sha256": hashlib.sha256(rows.tobytes()).hexdigest(), "runtime": _package_versions(),
        "mode": args.mode, "shard": args.shard,
    }
    if args.mode == "smoke":
        receipt["evidence"] = qualify(args.raw, meta, labels, rows, jobs, encoder)
    else:
        jobs = jobs[args.shard::2]
        dest = np.concatenate([job[4] for job in jobs])
        np.save(args.output / "positions.npy", dest)
        spatial = np.lib.format.open_memmap(
            args.output / "spatial.npy", mode="w+", dtype=np.float32, shape=(len(dest), 16 * WIDTH),
        )
        offset = 0
        for i, (video, _, _, ends, _) in enumerate(jobs, 1):
            pooled = np.stack([pool(t) for t in _encoded_tokens(video, ends.tolist(), encoder, latest=True)])
            if not np.isfinite(pooled).all():
                raise ValueError(f"nonfinite features for {video.path}")
            spatial[offset:offset + len(ends)] = pooled
            offset += len(ends)
            if i == 1 or i % 50 == 0 or i == len(jobs):
                print(f"episodes={i}/{len(jobs)} windows={offset}/{len(dest)}", flush=True)
        spatial.flush()
        receipt.update(
            positions_sha256=_sha256(args.output / "positions.npy"),
            spatial_sha256=_sha256(args.output / "spatial.npy"), windows=offset,
        )
    receipt.update(seconds=monotonic() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    write_json(args.output / "cache.json", receipt)


if __name__ == "__main__":
    main()
