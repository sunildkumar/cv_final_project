"""Verify frozen cache membership, exact oracle clips, and representative causal prefixes."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from cv_final_project.video.bottle_dynamics_cache import audit_cache
from cv_final_project.video.bottle_oracle_cache import FPS, FRAMES, FUTURE_OFFSET, load_cache, write_json
from cv_final_project.video.folder_cache import Video, _decoded_sha256, _read_clips, _sha256


def verify_prefix(video_path, end, expected):
    with TemporaryDirectory() as temporary:
        prefix = Path(temporary) / "prefix.mp4"
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path), "-map", "0:v:0", "-frames:v", str(end + 1),
            "-c:v", "copy", str(prefix),
        ], check=True)
        video = Video(prefix, Fraction(FPS), 0, None, end + 1, 256, 256)
        clips, _ = _read_clips(video, [(end - FRAMES + 1, end)], FRAMES, intra_only=True)
        if _decoded_sha256(clips[0]) != expected:
            raise ValueError(f"current RGB changed when all frames after {end} were removed")


def compare(plan, root, oracle_plan, oracle_cache, footage, hash_tokens):
    audit = audit_cache(plan, root, hash_tokens=hash_tokens)
    requested = json.loads(plan.read_text())
    rows, prior, oracle = load_cache(oracle_plan, oracle_cache, requested["role"])
    if requested["oracle_plan_sha256"] != _sha256(oracle_plan):
        raise ValueError("oracle plan digest mismatch")
    reference = {
        row["episode_id"]: (row, embedding, receipt)
        for row, embedding, receipt in zip(rows, prior, oracle["receipts"], strict=True)
    }
    matched = set()
    prefix_checks = set()
    dense_prefix_clips = 0
    max_error = 0.0
    min_cosine = 1.0
    token_pool_max_error = 0.0
    for relative_manifest in audit["shard_manifest_sha256"]:
        manifest = root / relative_manifest
        for row in json.loads(manifest.read_text())["episodes"]:
            clip_digests = dict(zip(row["clip_ends"], row["clip_sha256"], strict=True))
            dense = row["dense_indices"]
            if footage is not None and dense and row["grasp_frame"] is None and not dense_prefix_clips:
                for index in (dense[0], dense[-1]):
                    current, future = row["current_ends"][index], row["future_ends"][index]
                    if future != current + FUTURE_OFFSET:
                        raise ValueError("dense future cutoff shifted")
                    for end in (current, future):
                        verify_prefix(footage / row["video_path"], end, clip_digests[end])
                        dense_prefix_clips += 1
            indices = row["evaluation_indices"]
            if not indices:
                continue
            episode = row["episode_id"]
            reference_row, reference_embedding, reference_receipt = reference[episode]
            for arm, key in enumerate(("current", "future")):
                pool = np.load(manifest.parent / row[key], mmap_mode="r", allow_pickle=False)
                observed = pool[indices]
                expected = reference_embedding[arm]
                difference = np.max(np.abs(observed - expected))
                cosine = (observed * expected).sum(1) / (
                    np.linalg.norm(observed, axis=1) * np.linalg.norm(expected, axis=1)
                )
                max_error = max(max_error, float(difference))
                min_cosine = min(min_cosine, float(cosine.min()))
                if difference > 0.02 or cosine.min() < 0.9999:
                    raise ValueError(f"oracle pooled feature parity mismatch: {episode}, {key}")
                choose_prefix = footage is not None and arm == 0 and row["label"] not in prefix_checks
                for lead, index in enumerate(indices):
                    start, end = reference_row["ranges"][arm][lead]
                    actual_digest = clip_digests[row[f"{key}_ends"][index]]
                    expected_digest = reference_receipt["clip_sha256"][arm * len(indices) + lead]
                    if (row[f"{key}_ends"][index] != end or start != end - FRAMES + 1
                            or actual_digest != expected_digest):
                        raise ValueError(f"oracle RGB or frame mismatch: {episode}, {key}, {lead}")
                    if choose_prefix:
                        verify_prefix(footage / row["video_path"], end, actual_digest)
                if choose_prefix:
                    prefix_checks.add(row["label"])
                    tokens = np.load(manifest.parent / row["tokens"], mmap_mode="r", allow_pickle=False)
                    reconstructed = tokens[indices].mean(axis=1, dtype=np.float32)
                    error = float(np.max(np.abs(reconstructed - observed)))
                    token_pool_max_error = max(token_pool_max_error, error)
                    if error > 0.001:
                        raise ValueError(f"stored token spatial/temporal mean mismatch: {episode}")
            matched.add(episode)
    if not requested["smoke"] and matched != reference.keys():
        raise ValueError("cache has incomplete oracle membership")
    if footage is not None and prefix_checks != {True, False}:
        raise ValueError("causal prefixes require both labels")
    if footage is not None and requested["role"] == "development" and not dense_prefix_clips:
        raise ValueError("no dense prefix from a missed grasp")
    return {
        **audit, "oracle_cache_sha256": oracle["payload_sha256"],
        "oracle_episodes_matched": len(matched), "oracle_clips_rgb_matched": len(matched) * 10,
        "remuxed_current_clips_matched": len(prefix_checks) * 5,
        "remuxed_dense_clips_matched": dense_prefix_clips,
        "pooled_max_abs_error": max_error, "pooled_min_cosine": min_cosine,
        "token_mean_max_abs_error": token_pool_max_error if prefix_checks else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("oracle_plan", type=Path)
    parser.add_argument("oracle_cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--footage", type=Path)
    parser.add_argument("--hash-tokens", action="store_true")
    args = parser.parse_args()
    write_json(args.output, compare(
        args.plan, args.cache, args.oracle_plan, args.oracle_cache, args.footage, args.hash_tokens,
    ))


if __name__ == "__main__":
    main()
