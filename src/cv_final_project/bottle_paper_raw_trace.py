"""Bind archived GPU pooling evidence to development decodes and fixed scores."""

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_paper_intake import bind_development_samples, check_candidate
from .bottle_paper_preflight import (
    DevelopmentFiles, INDEX_SHA, LABELS_SHA, POOLED, ROOT, SEEDS, cohort,
)
from .bottle_paper_spatial_replay import PREFLIGHT, PREFLIGHT_SHA, selected_models
from .bottle_stream_fit import FEATURE_DIM
from .bottle_stream_predictors import GRID_SIZE
from .video.bottle_oracle_cache import FPS, FRAMES, SIZE
from .video.folder_cache import Video, _decoded_sha256, _read_clips

PLAN = Path("cv-bottle-raw-cache/outputs/v1/plan.json")
PLAN_SHA = "7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60"
PROOFS = Path("cv-bottle-paper-controls-results-20261216")
QUAL_SOURCE = "e86b8f30075cb33ab2775f38472133f55d43794a"
QUAL_CACHE_SHA = (
    "5c66b4df5bde609fbd13f4b34bf5b0c291f921122d395e3d01e87504dd0f9865",
    "36cdec7076f7428c014ca47dee013fc72333d193045cde683f054b86f9614ea6",
)
QUAL_START_SHA = (
    "8402d45f86e30c08bf81ba4e7fca70d0676141d26da243c1310fc2f9e721185e",
    "48cf6e14198cf5861635428750262f3a4426edd8980d1b83df8c9fbde3d925b6",
)
QUAL_FINISH_SHA = "9faf11c5e11c25bc2fd1820fa46a86f11737c1e24ae706e10506bd5c380b5bdd"
SPATIAL_REPLAY = PREFLIGHT.parent.relative_to(ROOT) / "spatial-restore"
SPATIAL_RESULTS_SHA = "8640709cf35c66eaebd792d52cb091bbef855f2aaa322224e24b00012add3b4b"
SPATIAL_NORM_SHA = "d95efeb748e2159891811bfe0b4cd3e8baa4754a830f88c3cb87a7d22048de74"
SPATIAL_REPLAY_SHA = "3f1ec2d002386d8cab99db095e264dd197e24f51a3b9ac9d46644796439b7ae4"
DECODER_BLOB = "f4f1c97f351200f04a2064fc0ba3328e534d6868"
POOLING_BLOB = "2926fca50a357f10e2da58550b478b4c667de6a8"


def proofs(files, row_sha):
    receipts = []
    for shard in (0, 1):
        root = PROOFS / f"smoke-{shard}"
        receipt = files.read(root / "cache.json", QUAL_CACHE_SHA[shard])
        start = files.pin(root / "start", QUAL_START_SHA[shard]).read_text().splitlines()
        finish = files.pin(root / "finish", QUAL_FINISH_SHA).read_text()
        expected = dict(plan_sha256=PLAN_SHA, pooled_index_sha256=INDEX_SHA, labels_sha256=LABELS_SHA,
                        row_sha256=row_sha, mode="smoke", shard=shard)
        if (any(receipt[k] != v for k, v in expected.items()) or
                f"source={QUAL_SOURCE}" not in start or "host=bumbershoot2" not in start
                or not finish.startswith("exit=0 ")):
            raise ValueError("GPU smoke provenance differs from development cohort")
        evidence = receipt["evidence"]
        if (len(evidence) != 2 or {r["split"] for r in evidence} != {"train", "validation"}
                or any(len(r["ends"]) != 4 or len(r["frame_sha256"]) != 4
                       or r["original_pool_bitwise"] is not True for r in evidence)):
            raise ValueError("raw-to-pooled exact parity is missing")
        receipts.append(evidence)
    if receipts[0] != receipts[1]:
        raise ValueError("GPU qualification fixtures differ across shards")
    return receipts[0]


def raw_samples(files, labels, train, val, index, evidence):
    plan = files.read(PLAN, PLAN_SHA)
    if plan["role"] != "development" or plan["fps"] != FPS:
        raise ValueError("expected the released development-only raw plan")
    by_episode = {}
    for position, item in enumerate(plan["episodes"]):
        key = item["episode_id"]
        if item["split"] not in ("train", "validation") or key in by_episode:
            raise ValueError("duplicate or non-development raw episode")
        by_episode[key] = (position, item)
    envelope = dict(schema_version=1, role="development", plan_sha256=PLAN_SHA,
                    index_sha256=INDEX_SHA, labels_sha256=LABELS_SHA,
                    samples=[dict(episode=r["episode"], split=r["split"], start=t - 15, end=t)
                             for r in evidence for t in r["ends"]])
    pooled = bind_development_samples(envelope, index, LABELS_SHA, PLAN_SHA, INDEX_SHA)
    picked = []
    for group in evidence:
        key, ends = group["episode"], group["ends"]
        cache = pooled[key]
        episode_ix, item = by_episode[key]
        if any(item[k] != cache[k] for k in ("episode_id", "group_id", "split", "frames_total",
                                             "ends", "video_sha256")):
            raise ValueError("raw and pooled episode provenance differs")
        mask = train if item["split"] == "train" else val
        rows = np.flatnonzero(mask & (labels["episode"] == episode_ix))
        np.testing.assert_array_equal(labels["end"][rows[:4]], ends)
        scene = int(item["group_id"].rsplit("-", 1)[1])
        attempt = key.rsplit("-", 1)[1]
        path = Path(item["video_path"])
        if path.parts[-3:] != (f"scene-{scene:04}", f"attempt-{attempt}", "full.mp4"):
            raise ValueError("development video path differs from its approved episode")
        source = files.pin(path.relative_to(ROOT), item["video_sha256"])
        video = Video(source, Fraction(FPS), 0, item["video_sha256"], item["frames_total"], SIZE, SIZE)
        clips, digest = _read_clips(video, [(end - FRAMES + 1, end) for end in ends], FRAMES,
                                    intra_only=True)
        latest = [_decoded_sha256(np.ascontiguousarray(clip[:, -1:])) for clip in clips]
        if digest != item["video_sha256"] or latest != group["frame_sha256"]:
            raise ValueError("RGB decode differs from original GPU receipt")
        for i, row in enumerate(rows[:4]):
            current = int(labels["current"][row])
            if current != cache["row_start"] + cache["ends"].index(ends[i]):
                raise ValueError("development label and pooling row differ")
            picked.append(dict(episode_id=key, split=item["split"], start=ends[i] - 15, end=ends[i],
                               pilot_row=int(row), pooled_row=current, video_sha256=digest,
                               endpoint_sha256=latest[i], rgb_clip_sha256=_decoded_sha256(clips[i])))
    return picked


def verified_pool_rows(path, metadata, rows):
    """Hash and sample the same open NPY file, rejecting edits during either read."""
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError(f"development pooled payload digest differs: {path}")
        stream.seek(0)
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("expected the released NPY v1 format")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != tuple(metadata["shape"]) or fortran or dtype != np.float32:
            raise ValueError("development feature dimensions or format differ")
        mapped = np.memmap(stream, dtype=dtype, mode="r", offset=stream.tell(), shape=shape)
        values = mapped[rows]
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ):
            raise ValueError(f"development pooled payload changed during read: {path}")
    return values


@torch.no_grad()
def pooled_scores(files, picked, index, prior):
    report = files.read(SPATIAL_REPLAY / "results.json", SPATIAL_RESULTS_SHA)
    representations = index["representations"]
    if report["representation_hashes_verified"] != {key: value["sha256"]
                                                      for key, value in representations.items()}:
        raise ValueError("cached-feature replay used different released payloads")
    pool_rows = [r["pooled_row"] for r in picked]
    arrays = {}
    for key, filename in (("global", "global.npy"), ("4x4", "spatial_4x4.npy")):
        path = ROOT / POOLED / filename
        if representations[key]["path"] != filename or path.is_symlink():
            raise ValueError("unexpected development pooled feature path")
        arrays[key] = verified_pool_rows(path, representations[key], pool_rows)
    prior_trace = files.read(SPATIAL_REPLAY.parent / "raw-development-trace.json",
                             "6f76d31c83cb019335c956f865cff272685f1ed1d303ac4df478f45dec8dcaaa")
    prior_rows = {row["pooled_row"]: row for row in prior_trace["samples"]}
    cells = arrays["4x4"].reshape(len(picked), GRID_SIZE, FEATURE_DIM)
    np.testing.assert_array_equal(
        np.stack([clip.mean(axis=0, dtype=np.float32) for clip in cells]), arrays["global"])
    for i, row in enumerate(picked):
        row["spatial_feature_sha256"] = hashlib.sha256(arrays["4x4"][i].tobytes()).hexdigest()
        row["global_feature_sha256"] = hashlib.sha256(arrays["global"][i].tobytes()).hexdigest()
        for name in ("spatial_feature_sha256", "global_feature_sha256"):
            if row[name] != prior_rows[row["pooled_row"]][name]:
                raise ValueError("sample feature checksum differs from the earlier trace")
    valid = np.asarray([r["split"] == "validation" for r in picked])
    keys = np.asarray([r["pilot_row"] for r, flag in zip(picked, valid, strict=True) if flag])
    summary = {}
    with (files.array(SPATIAL_REPLAY / "train-normalizers.npz", SPATIAL_NORM_SHA) as stats,
          files.array(SPATIAL_REPLAY / "validation-replay.npz", SPATIAL_REPLAY_SHA) as archived):
        positions = np.searchsorted(archived["row"], keys)
        np.testing.assert_array_equal(archived["row"][positions], keys)
        norm = (stats["global_mean"], stats["global_scale"])
        x = torch.from_numpy((arrays["global"][valid] - norm[0]) / norm[1])
        g = (arrays["4x4"][valid] - stats["grid_mean"]) / stats["grid_scale"]
        g = torch.from_numpy(g.reshape(len(x), GRID_SIZE, FEATURE_DIM))
        for seed in SEEDS:
            direct, predictor, head = selected_models(files, prior, seed, norm)
            forecast = predictor.predict(x, g)
            for name, logits in (("direct", direct(x, g)), ("forecast", head(torch.cat((x, forecast), 1)))):
                key = f"{name}_{seed}"
                scores = logits.softmax(1).numpy()
                expected = archived[key][positions]
                np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(scores.argmax(1), expected.argmax(1))
                summary[key] = dict(decisions=scores.argmax(1).tolist(),
                                    maximum_probability_difference=float(np.max(np.abs(scores - expected))))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check_candidate(json.loads(Path("docs/experiments/bottle-paper-07-candidate.json").read_text()))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    files = DevelopmentFiles(ROOT)
    for path, expected in (("src/cv_final_project/video/folder_cache.py", DECODER_BLOB),
                           ("src/cv_final_project/bottle_raw_derive.py", POOLING_BLOB)):
        if subprocess.check_output(["git", "hash-object", path], text=True).strip() != expected:
            raise ValueError("CPU decode or pooling source differs from archived GPU qualification")
    prior = files.read(PREFLIGHT.relative_to(ROOT), PREFLIGHT_SHA)["files"]
    labels, train, val, _, _, index, _ = cohort(files)
    matched = np.r_[np.flatnonzero(train), np.flatnonzero(val)]
    evidence = proofs(files, hashlib.sha256(matched.tobytes()).hexdigest())
    picked = raw_samples(files, labels, train, val, index, evidence)
    result = dict(scope="development only; fresh release withheld", gpu_reused=True,
        qualification_source=QUAL_SOURCE, decoder_blob=DECODER_BLOB, pooling_blob=POOLING_BLOB,
        verifier_source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        samples=picked, scores=pooled_scores(files, picked, index, prior), files=files.verified,
        payload_hashes_reverified={name: entry["sha256"] for name, entry in index["representations"].items()})
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
