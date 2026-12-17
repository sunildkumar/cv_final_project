"""Write continuous raw V-JEPA token sequences from frozen bottle footage."""

from fractions import Fraction
from pathlib import Path

import numpy as np

from .bottle_dynamics_cache import TOKEN_COUNT, WIDTH
from .bottle_oracle_cache import FPS, FRAMES, SIZE, _load_encoder
from .folder_cache import Video, _read_clips, _sha256

BATCH_SIZE = 4
STRIDE = 10
# Bound the RGB buffer even if an unusually long episode enters the plan.
DECODE_CLIPS = 48
DTYPE = np.dtype("float16")


def make_encoder():
    """Load the original pinned encoder offline on logical CUDA device zero."""
    return _load_encoder(BATCH_SIZE)


def _inputs(row):
    ends = row["ends"]
    if (
        not ends
        or any(type(end) is not int or end < FRAMES - 1 or end >= row["frames_total"]
               or (end - FRAMES + 1) % STRIDE for end in ends)
        or ends != sorted(set(ends))
    ):
        raise ValueError("invalid chronological raw clip ends")
    video_path = Path(row["video_path"])
    if not video_path.is_absolute():
        raise ValueError(f"expected absolute footage path: {video_path}")
    video = Video(
        video_path, Fraction(FPS), 0, row["video_sha256"], row["frames_total"], SIZE, SIZE,
    )
    raw_reuse = row["reuse"]
    if raw_reuse.keys() - {str(end) for end in ends}:
        raise ValueError("raw row reuse contains an unplanned clip end")
    reuse = {end: raw_reuse[str(end)] for end in ends if str(end) in raw_reuse}
    if len(set(reuse.values())) != len(reuse):
        raise ValueError("raw row reuse contains duplicate source rows")
    source = None
    if reuse:
        source_path = Path(row["tokens_path"])
        if not source_path.is_absolute() or _sha256(source_path) != row["tokens_sha256"]:
            raise ValueError(f"source token payload identity mismatch: {source_path}")
        source = np.load(source_path, mmap_mode="r", allow_pickle=False)
        if source.ndim != 3 or source.shape[1:] != (TOKEN_COUNT, WIDTH) or source.dtype != DTYPE:
            raise ValueError(f"source token shape or dtype mismatch: {source_path}")
        if any(type(index) is not int or not 0 <= index < len(source) for index in reuse.values()):
            raise ValueError(f"source token index outside payload: {source_path}")
    return video, ends, reuse, source


def _encoded_tokens(video, ends, encoder, *, latest=False):
    import torch

    if not ends:
        # With every clip reused, the exact original bytes are sufficient evidence.
        if _sha256(video.path) != video.sha256:
            raise ValueError(f"video sha256 mismatch: {video.path}")
        return
    cuda = torch.device(encoder.device).type == "cuda"
    for start in range(0, len(ends), DECODE_CLIPS):
        selection = ends[start:start + DECODE_CLIPS]
        frames = 1 if latest else FRAMES
        bounds = [(end - frames + 1, end) for end in selection]
        clips, digest = _read_clips(video, bounds, frames, intra_only=True)
        if latest:
            clips = np.repeat(clips, FRAMES, axis=2)
        if digest != video.sha256:
            raise ValueError(f"video sha256 mismatch: {video.path}")
        if len(clips) != len(selection):
            raise ValueError("incomplete decoded raw clip sequence")
        for offset in range(0, len(clips), BATCH_SIZE):
            inputs = clips[offset:offset + BATCH_SIZE]
            count = len(inputs)
            if count < BATCH_SIZE:
                # Keep the CUDA forward shape fixed. Only the real clips are persisted.
                padding = np.repeat(inputs[-1:], BATCH_SIZE - count, axis=0)
                inputs = np.concatenate((inputs, padding))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                batch, = encoder.token_batches(inputs)
                if batch.shape != (BATCH_SIZE, TOKEN_COUNT, WIDTH):
                    raise ValueError(f"unexpected V-JEPA token shape: {tuple(batch.shape)}")
                stored = batch[:count].to(torch.float16).cpu().numpy()
            yield from stored


def encode_episode(row, encoder, path):
    """Create an exclusive staging NPY with native-order FP16 rows by clip end."""
    video, ends, reuse, source = _inputs(row)
    missing = [end for end in ends if end not in reuse]
    shape = (len(ends), TOKEN_COUNT, WIDTH)
    path = Path(path)
    encoded = _encoded_tokens(video, missing, encoder)

    output = path.open("xb")
    try:
        with output:
            np.lib.format.write_array_header_2_0(output, {
                "descr": DTYPE.str, "fortran_order": False, "shape": shape,
            })
            for end in ends:
                tokens = source[reuse[end]] if end in reuse else next(encoded)
                if not np.isfinite(tokens).all():
                    raise ValueError(f"nonfinite stored tokens at frame {end}: {row['episode_id']}")
                output.write(memoryview(np.ascontiguousarray(tokens)).cast("B"))
            # Exhaust the generator to validate the count or verify an all-reuse video.
            if next(encoded, None) is not None:
                raise ValueError("unexpected extra raw V-JEPA token row")
        digest = _sha256(path)
    except BaseException:
        path.unlink()
        raise
    finally:
        encoded.close()
    return {
        "episode_id": row["episode_id"], "sha256": digest,
        "decoded_video_sha256": video.sha256, "shape": list(shape), "dtype": DTYPE.name,
        "reused": len(reuse), "encoded": len(missing),
    }


def qualify(row, encoder):
    """Compare the first four reused clips with a fresh forward pass."""
    import torch

    video, _, reuse, source = _inputs(row)
    ends = list(reuse)[:BATCH_SIZE]
    if len(ends) != BATCH_SIZE:
        raise ValueError("raw qualification requires four reusable clips in one episode")
    device = torch.device(encoder.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    results = []
    for end, actual in zip(ends, _encoded_tokens(video, ends, encoder), strict=True):
        expected = source[reuse[end]]
        finite = bool(np.isfinite(expected).all() and np.isfinite(actual).all())
        cosine, relative_l2 = None, None
        if finite:
            expected = expected.astype(np.float64).ravel()
            actual = actual.astype(np.float64).ravel()
            reference_norm = np.linalg.norm(expected)
            actual_norm = np.linalg.norm(actual)
            if reference_norm > 0:
                relative_l2 = float(np.linalg.norm(actual - expected) / reference_norm)
                if actual_norm > 0:
                    cosine = float(np.clip(np.dot(expected, actual) / (reference_norm * actual_norm), -1, 1))
        results.append({
            "end": end, "source_row": reuse[end], "finite": finite,
            "cosine": cosine, "relative_l2": relative_l2,
        })
    return {
        "episode_id": row["episode_id"], "clips": results,
        "all_finite": all(item["finite"] for item in results),
        "min_cosine": min(item["cosine"] for item in results)
        if all(item["cosine"] is not None for item in results) else None,
        "max_relative_l2": max(item["relative_l2"] for item in results)
        if all(item["relative_l2"] is not None for item in results) else None,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
    }
