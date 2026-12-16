"""Audit raw bottle cache receipts and sample original FP16 rows independently."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np

from cv_final_project.video.bottle_oracle_cache import FPS, FRAMES, write_json
from cv_final_project.video.bottle_raw_plan import DEVELOPMENT_INDEX_SHA256, STRIDE, TOKEN_DTYPE, TOKEN_SHAPE
from cv_final_project.video.encoder import MODEL_ID, MODEL_REVISION
from cv_final_project.video.folder_cache import _sha256


SPLITS = ("train", "validation", "total")
HORIZONS = (10, 20, 40, 60, 80)
IDENTITY = ("source", "plan_sha256", "gpu", "host", "runtime")


def _json(path):
    return json.loads(path.read_text())


def _hex(value, size):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{size}}}", value) is not None


def _start(run, mode, digest, source):
    values = {}
    for line in (run / "start").read_text().splitlines():
        key, delimiter, value = line.partition("=")
        if delimiter:
            if key in values:
                raise ValueError(f"duplicate start receipt field in {run.name}: {key}")
            values[key] = value
    if (
        values.get("plan") != digest or values.get("source") != source or values.get("mode") != mode
        or not re.fullmatch(r"GPU-[a-f0-9-]+", values.get("uuid", ""))
        or not run.name.startswith(f"{values.get('host')}-{values.get('index')}-{mode}.")
    ):
        raise ValueError(f"incorrect {mode} start identity: {run.name}")
    return values


def _finish(run, *, early=False):
    path = run / "finish"
    if early and (not path.exists() or not path.stat().st_size):
        return False
    if not path.exists() or not re.fullmatch(r"exit=0 utc=\S+\n?", path.read_text()):
        raise ValueError(f"run did not finish successfully: {run.name}")
    return True


def _qualification(stage, start, digest, source, reference):
    gate = _json(stage / f"{start['uuid']}.approved.json")
    name = gate["run"]
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+-qualify\.[A-Za-z0-9]+", name):
        raise ValueError(f"invalid qualification directory: {name}")
    proof = stage / name
    if proof.is_symlink():
        raise ValueError(f"qualification directory is a symlink: {name}")
    started = _start(proof, "qualify", digest, source)
    if any(started[key] != start[key] for key in ("host", "index", "uuid")):
        raise ValueError(f"qualification device differs from build device: {name}")
    _finish(proof)
    qualification_path = proof / "qualification.json"
    if _sha256(qualification_path) != gate["sha256"]:
        raise ValueError(f"qualification digest mismatch: {name}")
    qualification = _json(qualification_path)
    identity, metrics = qualification["identity"], qualification["metrics"]
    if (
        set(identity) != set(IDENTITY) or identity["plan_sha256"] != digest
        or identity["source"] != source or identity["gpu"] != start["uuid"]
        or identity["host"].split(".")[0] != start["host"]
        or not identity["runtime"] or any(not version for version in identity["runtime"].values())
    ):
        raise ValueError(f"qualification identity mismatch: {name}")
    expected = [(end, reference["reuse"][str(end)]) for end in reference["ends"]
                if str(end) in reference["reuse"]][:4]
    clips = metrics["clips"]
    if (
        metrics["episode_id"] != reference["episode_id"] or len(clips) != 4
        or [(clip["end"], clip["source_row"]) for clip in clips] != expected
        or metrics["all_finite"] is not True
        or any(clip["finite"] is not True or not math.isfinite(clip["cosine"])
               or not math.isfinite(clip["relative_l2"])
               or not .999 <= clip["cosine"] <= 1 or not 0 <= clip["relative_l2"] <= .04
               for clip in clips)
        or metrics["min_cosine"] != min(clip["cosine"] for clip in clips)
        or metrics["max_relative_l2"] != max(clip["relative_l2"] for clip in clips)
        or not 0 < metrics["cuda_peak_allocated_bytes"] < 22 * 2**30
    ):
        raise ValueError(f"qualification metrics do not meet admission criteria: {name}")
    return identity, {"run": name, "sha256": gate["sha256"], **metrics}


def _worker(run, digest, source, reference, *, early):
    if not run.is_dir() or run.is_symlink():
        raise ValueError(f"invalid build directory: {run.name}")
    start = _start(run, "build", digest, source)
    identity, qualification = _qualification(run.parent, start, digest, source, reference)
    return {
        "identity": identity, "qualification": qualification, "finished": _finish(run, early=early),
        "completed_episodes": 0, "reuse_sample": None,
    }


def _array(path, *, rows=None):
    tokens = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        tokens.ndim != 3 or tokens.shape[1:] != TOKEN_SHAPE or tokens.dtype != TOKEN_DTYPE
        or not tokens.flags.c_contiguous or (rows is not None and tokens.shape[0] != rows)
        or path.stat().st_size != tokens.offset + tokens.nbytes
    ):
        raise ValueError(f"token array metadata mismatch: {path}")
    return tokens


def _summary(rows):
    counts = {split: Counter(episodes=0, clips=0, reused_clips=0, new_clips=0) for split in SPLITS}
    pairs = {split: dict.fromkeys(HORIZONS, 0) for split in SPLITS}
    for row in rows:
        ends, reused = set(row["ends"]), len(row["reuse"])
        for split in (row["split"], "total"):
            counts[split].update(episodes=1, clips=len(ends), reused_clips=reused, new_clips=len(ends) - reused)
            for horizon in HORIZONS:
                count = sum(end + horizon in ends for end in ends)
                if count != max(0, len(ends) - horizon // STRIDE):
                    raise ValueError(f"noncontinuous pair coverage: {row['episode_id']}")
                pairs[split][horizon] += count
    return counts, pairs


def _read_rows(stage, digest):
    plan_path = stage / "plan.json"
    if _sha256(plan_path) != digest:
        raise ValueError("raw plan SHA-256 mismatch")
    plan = _json(plan_path)
    configuration = {
        "schema_version": 1, "role": "development", "index_sha256": DEVELOPMENT_INDEX_SHA256,
        "encoder": MODEL_ID, "encoder_revision": MODEL_REVISION, "fps": FPS,
        "frames_per_clip": FRAMES, "stride_frames": STRIDE, "token_shape": list(TOKEN_SHAPE),
        "token_dtype": TOKEN_DTYPE.name,
    }
    if any(plan[key] != value for key, value in configuration.items()):
        raise ValueError("raw plan configuration mismatch")
    ordered = plan["episodes"]
    rows = {row["episode_id"]: row for row in ordered}
    if not rows or len(rows) != len(ordered):
        raise ValueError("empty or duplicate raw plan membership")
    groups = {}
    for name, row in rows.items():
        if (
            not re.fullmatch(r"goal2-scene-\d{4}-attempt-[0-4]", name)
            or row["group_id"] != name.rsplit("-attempt-", 1)[0] or row["split"] not in SPLITS[:2]
            or groups.setdefault(row["group_id"], row["split"]) != row["split"]
            or type(row["frames_total"]) is not int or row["frames_total"] < FRAMES
            or row["ends"] != list(range(FRAMES - 1, row["frames_total"], STRIDE))
            or row["reuse"].keys() - {str(end) for end in row["ends"]}
            or any(type(index) is not int or index < 0 for index in row["reuse"].values())
            or len(row["reuse"]) != len(set(row["reuse"].values()))
            or not Path(row["tokens_path"]).is_absolute()
            or not _hex(row["tokens_sha256"], 64) or not _hex(row["video_sha256"], 64)
        ):
            raise ValueError(f"malformed planned episode: {name}")
    counts, pairs = _summary(ordered)
    token_bytes = math.prod(TOKEN_SHAPE) * TOKEN_DTYPE.itemsize
    if plan["counts"] != counts or plan["bytes"] != {
        "token_payload": counts["total"]["clips"] * token_bytes,
        "reused_payload": counts["total"]["reused_clips"] * token_bytes,
        "new_payload": counts["total"]["new_clips"] * token_bytes,
    }:
        raise ValueError("raw plan aggregates differ from membership")
    return rows, counts, pairs


def _verify_reuse(row, actual):
    original_path = Path(row["tokens_path"])
    if _sha256(original_path) != row["tokens_sha256"]:
        raise ValueError(f"original token SHA-256 mismatch: {row['episode_id']}")
    original = _array(original_path)
    for index, end in enumerate(row["ends"]):
        source = row["reuse"].get(str(end))
        if source is not None and (
            source >= len(original)
            or not np.array_equal(actual[index].view(np.uint16), original[source].view(np.uint16))
        ):
            raise ValueError(f"reused token bytes differ: {row['episode_id']} at frame {end}")
    return {
        "episode_id": row["episode_id"], "rows": len(row["reuse"]),
        "tokens_sha256": row["tokens_sha256"],
    }


def audit(stage, digest, source, *, early=False):
    if not _hex(digest, 64) or not _hex(source, 40):
        raise ValueError("expected a SHA-256 plan digest and full Git commit")
    stage = Path(stage).resolve(strict=True)
    rows, planned_counts, planned_pairs = _read_rows(stage, digest)
    reference = next(row for row in rows.values() if row["split"] == "train" and len(row["reuse"]) >= 4)
    workers = {}
    for run in sorted(stage.glob("*-build.*")):
        if early and run.is_dir() and not run.is_symlink():
            start = run / "start"
            if not start.exists() or not start.stat().st_size:
                continue
        workers[run.name] = _worker(run, digest, source, reference, early=early)

    completed, pending = [], []
    for claim in sorted((stage / "episodes").glob("*")):
        name = claim.name
        if name not in rows or not claim.is_dir() or claim.is_symlink():
            raise ValueError(f"unplanned episode claim: {name}")
        receipt_path = claim / "receipt.json"
        if not receipt_path.exists():
            pending.append(name)
            continue
        row, receipt = rows[name], _json(receipt_path)
        run = receipt["run"]
        # An early audit may enumerate workers just before another claims an episode.
        if run not in workers and early:
            run_path = stage / run
            if run_path.parent == stage and run_path.match("*-build.*"):
                workers[run] = _worker(run_path, digest, source, reference, early=True)
        if run not in workers:
            raise ValueError(f"episode receipt references unknown worker: {name}, {run}")
        worker = workers[run]
        identity = worker["identity"]
        if (
            _json(claim / "owner.json") != {"run": run, **identity}
            or any(receipt[key] != value for key, value in identity.items())
            or receipt["episode_id"] != name or receipt["decoded_video_sha256"] != row["video_sha256"]
            or receipt["reused"] != len(row["reuse"]) or receipt["encoded"] != len(row["ends"]) - len(row["reuse"])
            or receipt["shape"] != [len(row["ends"]), *TOKEN_SHAPE]
            or receipt["dtype"] != TOKEN_DTYPE.name or not _hex(receipt["sha256"], 64)
        ):
            raise ValueError(f"episode receipt provenance or counts mismatch: {name}")
        tokens = _array(claim / "tokens.npy", rows=len(row["ends"]))
        if row["reuse"] and worker["reuse_sample"] is None:
            worker["reuse_sample"] = _verify_reuse(row, tokens)
        worker["completed_episodes"] += 1
        completed.append(row)

    counts, pairs = _summary(completed)
    missing = sorted(rows.keys() - {row["episode_id"] for row in completed} - set(pending))
    unsampled = [run for run, worker in workers.items() if worker["reuse_sample"] is None]
    if not early and (pending or missing or counts != planned_counts or pairs != planned_pairs or unsampled):
        raise ValueError(
            f"incomplete audit: {len(pending)} pending, {len(missing)} missing, workers without samples {unsampled}"
        )
    return {
        "plan_sha256": digest, "source": source, "early": early,
        "counts": counts, "planned_counts": planned_counts, "horizon_pairs_frames": pairs,
        "planned_horizon_pairs_frames": planned_pairs, "pending_episodes": pending,
        "missing_episodes": missing, "unsampled_workers": unsampled, "workers": workers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("plan_sha256")
    parser.add_argument("--source", required=True)
    parser.add_argument("--early", action="store_true", help="permit incomplete builds")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.stage, args.plan_sha256, args.source, early=args.early)
    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
