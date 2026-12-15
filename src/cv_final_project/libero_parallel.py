"""Prepare and consolidate portable, resumable grouped LIBERO encoder shards."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .libero_protocol import MODELS, SPLITS, read_json, window_targets
from .video.collection import digest, write_json
from .video.data import WindowConfig, read_manifest


@contextmanager
def worker_lock(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another worker owns {path}") from exc
        yield


def staged_inputs(stage):
    stage = Path(stage).resolve()
    receipt = read_json(stage / "stage.json")
    source = stage / "episodes.json"
    annotations = stage / "annotations.json"
    protocol = Path(receipt["protocol"])
    fingerprints = {key: digest(path) for key, path in (
        ("protocol_sha256", protocol), ("source_sha256", source),
        ("annotations_sha256", annotations))}
    if receipt["gate"] or not receipt["videos_verified"] or any(
        receipt[key] != sha for key, sha in fingerprints.items()
    ):
        raise ValueError("parallel encoding requires an unchanged, full, video-verified stage")
    return source, read_json(protocol), read_json(annotations), fingerprints


def make_plan(stage, output, width=6):
    """Balance each split independently by its frozen number of windows."""
    if type(width) is not int or width < 1:
        raise ValueError("shards per split must be positive")
    source, protocol, annotations, hashes = staged_inputs(stage)
    _, provenance = read_manifest(source)
    config = _config(protocol)
    shards = {}
    for split in SPLITS:
        episodes = [(r["episode_id"], len(list(window_targets(r, config, protocol["horizon_seconds"]))))
                    for r in annotations if r["split"] == split]
        episodes = sorted((item for item in episodes if item[1]), key=lambda x: (-x[1], x[0]))
        if not episodes:
            raise ValueError(f"no complete windows for {split}")
        buckets = [{"split": split, "episodes": [], "windows": 0}
                   for _ in range(min(width, len(episodes)))]
        for episode, windows in episodes:
            bucket = min(buckets, key=lambda b: b["windows"])
            bucket["episodes"].append(episode)
            bucket["windows"] += windows
        shards.update({f"{split}-{i:03d}": value for i, value in enumerate(buckets)})
    plan = {"schema_version": 1, **hashes,
            "source_provenance": provenance, "shards": shards}
    _write_new(output, plan)
    return plan


def _config(protocol):
    cfg = protocol["window_config"]
    return WindowConfig(**{**cfg, "future_offsets_seconds": tuple(cfg["future_offsets_seconds"])})


def _write_new(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def _check_plan(stage, plan_path):
    source, protocol, annotations, hashes = staged_inputs(stage)
    _, provenance = read_manifest(source)
    plan = read_json(plan_path)
    if any(plan[key] != sha for key, sha in hashes.items()) or plan["source_provenance"] != provenance:
        raise ValueError("shard plan and staged release differ")
    return source, protocol, plan, annotations


def _check_gate(path, protocol_sha, profile, *, fixture):
    gate = read_json(path)
    if (not gate["passed"] or gate["protocol_sha256"] != protocol_sha
            or gate["profile"] != profile or len(gate["results"]) != len(MODELS)
            or {r["model"] for r in gate["results"]} != set(MODELS)
            or not all(r["passed"] and r["exact_reload"] for r in gate["results"])):
        raise ValueError("parallel encoding requires the matching passing gate")
    if not fixture and gate["identity"]["git_commit"] != subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
    ).strip():
        raise ValueError("rerun gate at the exact parallel worker revision")


def _safe_payload(root, name):
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or path == root or not path.is_relative_to(root):
        raise ValueError("cache payload escapes its directory")
    return path


def _episode_receipt(path, episode, split, cfg, plan):
    r = read_json(path / "manifest.json")
    rows = r["windows"]
    if (r["split"] != split or r["window_config"] != cfg or not rows
            or len(rows) != r["available_windows"] or len(rows) != r["cached_windows"]
            or r["manifest_sha256"] != plan["source_sha256"]
            or r["dataset_source"] != plan["source_provenance"]
            or any(w["episode_id"] != episode for w in rows)):
        raise ValueError(f"incorrect episode manifest for {episode}")
    for row in rows:
        if digest(_safe_payload(path, row["file"])) != row["payload_sha256"]:
            raise ValueError(f"changed episode payload for {episode}")
    return r


def encode_shard(stage, plan_path, shard, gate_report, root, encoder, *, hardware=None):
    """Resume from verified rollout directories; incomplete rollouts restart."""
    from .video.encoder import cache_features
    source, protocol, plan, annotations = _check_plan(stage, plan_path)
    episodes, _ = read_manifest(source)
    video_paths = {e.episode_id: e.video_path for e in episodes}
    video_hashes = {e["episode_id"]: e["video_sha256"] for e in annotations}
    requested = plan["shards"][shard]
    split = requested["split"]
    profile = {"model_id": encoder.model_id, "model_revision": encoder.revision,
               "pooling": "encoder token mean per clip"}
    if not protocol["fixture"] and profile != protocol["encoder"]:
        raise ValueError("worker encoder differs from the frozen profile")
    _check_gate(gate_report, plan["protocol_sha256"], profile, fixture=protocol["fixture"])
    root = Path(root).resolve() / shard
    root.mkdir(parents=True, exist_ok=True)
    identity = {"plan_sha256": digest(plan_path), "gate_sha256": digest(gate_report),
                "shard": shard, "profile": profile}
    with worker_lock(root / ".worker.lock"):
        worker = root / "worker.json"
        if not worker.exists():
            write_json(worker, identity)
        if read_json(worker) != identity:
            raise ValueError("worker output belongs to a different shard plan or gate")
        manifests = []
        receipts = []
        for index, episode in enumerate(requested["episodes"]):
            destination = root / f"episode-{index:04d}"
            if not destination.exists():
                if digest(video_paths[episode]) != video_hashes[episode]:
                    raise ValueError(f"staged video changed before encoding: {episode}")
                with TemporaryDirectory(prefix=".encode-", dir=root) as scratch:
                    output = Path(scratch) / "cache"
                    report = cache_features(source, _config(protocol), split, encoder, output,
                                            episode_ids=(episode,))
                    report["hardware"] = hardware
                    write_json(output / "manifest.json", report)
                    output.rename(destination)
            receipt = _episode_receipt(destination, episode, split, protocol["window_config"], plan)
            if {k: receipt[k] for k in profile} != profile:
                raise ValueError(f"mixed encoder profiles in {shard}")
            manifests.append(digest(destination / "manifest.json"))
            receipts.append(receipt)
        if sum(r["cached_windows"] for r in receipts) != requested["windows"]:
            raise ValueError("encoded shard has incorrect window count")
        completed = {**identity, "manifests": manifests}
        marker = root / "shard.json"
        if marker.exists() and read_json(marker) != completed:
            raise ValueError("finished shard has changed")
        if not marker.exists():
            write_json(marker, completed)
    return completed


def aggregate_split(stage, plan_path, split, gate_report, root, output):
    """Consolidate verified worker results into one existing-format split cache."""
    source, protocol, plan, annotations = _check_plan(stage, plan_path)
    config = _config(protocol)
    episodes, source_provenance = read_manifest(source)
    by_id = {e.episode_id: e for e in episodes if e.split == split}
    expected = {(r["episode_id"], w["start"]) for r in annotations if r["split"] == split
                for w in window_targets(r, config, protocol["horizon_seconds"])}
    if not expected:
        raise ValueError("nothing to assemble for split")
    output, root = Path(output).resolve(), Path(root).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, provenance, packages, seen = [], [], None, set()
    profile = read_json(gate_report)["profile"]
    _check_gate(gate_report, plan["protocol_sha256"], profile, fixture=protocol["fixture"])
    if not protocol["fixture"] and profile != protocol["encoder"]:
        raise ValueError("gate encoder differs from frozen profile")
    gate_sha, plan_sha = digest(gate_report), digest(plan_path)
    with TemporaryDirectory(prefix=".aggregate-", dir=output.parent) as scratch:
        destination = Path(scratch) / "cache"
        destination.mkdir()
        for shard, spec in sorted(plan["shards"].items()):
            if spec["split"] != split:
                continue
            group = root / shard
            receipt = read_json(group / "shard.json")
            if (receipt["shard"] != shard or receipt["profile"] != profile
                    or receipt["plan_sha256"] != plan_sha or receipt["gate_sha256"] != gate_sha
                    or len(receipt["manifests"]) != len(spec["episodes"])):
                raise ValueError(f"shard receipt differs from plan: {shard}")
            for i, (episode, sha) in enumerate(zip(spec["episodes"], receipt["manifests"], strict=True)):
                path = group / f"episode-{i:04d}"
                if digest(path / "manifest.json") != sha:
                    raise ValueError(f"changed episode manifest for {episode}")
                raw = _episode_receipt(path, episode, split, protocol["window_config"], plan)
                if {k: raw[k] for k in profile} != profile:
                    raise ValueError(f"encoder profile differs for {episode}")
                packages = raw["packages"] if packages is None else packages
                if raw["packages"] != packages:
                    raise ValueError(f"encoder package versions differ for {episode}")
                provenance.append({"shard": shard, "episode_id": episode, "manifest_sha256": sha,
                                   "source_sha256": raw["manifest_sha256"], "hardware": raw.get("hardware")})
                ep = by_id[episode]
                for row in raw["windows"]:
                    start = row["window_start_frame"]
                    key = (episode, start)
                    if key not in expected or key in seen:
                        raise ValueError(f"duplicate or off-grid window {key}")
                    remaining = len(ep.timestamps) - 1 - (start + config.observed_span)
                    valid_future = sum(round(offset * ep.fps) + (config.frames_per_clip - 1) * config.frame_stride
                                       <= remaining for offset in config.future_offsets_seconds)
                    if row["valid_future_targets"] != valid_future:
                        raise ValueError(f"future timing differs for window {key}")
                    if not protocol["fixture"] and row["observed_shape"] != [2, 1024]:
                        raise ValueError(f"unexpected production shape for window {key}")
                    filename = f"{len(rows):08d}.npz"
                    shutil.copyfile(_safe_payload(path, row["file"]), destination / filename)
                    if digest(destination / filename) != row["payload_sha256"]:
                        raise ValueError(f"copied payload differs for window {key}")
                    seen.add(key)
                    rows.append({**row, "file": filename})
        if seen != expected:
            raise ValueError("aggregate is missing frozen windows")
        rows.sort(key=lambda r: (r["episode_id"], r["window_start_frame"]))
        report = {"schema_version": 1, "manifest_sha256": digest(source), "dataset_source": source_provenance,
                  "window_config": protocol["window_config"], "split": split, **profile,
                  "packages": packages, "available_windows": len(expected), "cached_windows": len(rows),
                  "windows": rows, "parallel_plan_sha256": plan_sha, "gate_sha256": gate_sha,
                  "encoder_receipts": provenance}
        write_json(destination / "manifest.json", report)
        destination.rename(output)
    return {"split": split, "windows": len(rows), "manifest": str(output / "manifest.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    plan = cmds.add_parser("plan")
    plan.add_argument("--stage", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--shards-per-split", type=int, default=6)
    for command in ("encode", "aggregate"):
        p = cmds.add_parser(command)
        p.add_argument("--stage", type=Path, required=True)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--gate-report", type=Path, required=True)
        p.add_argument("--shard-root", type=Path, required=True)
        if command == "encode":
            p.add_argument("--shard", required=True)
            p.add_argument("--clip-batch-size", type=int, default=1)
        else:
            p.add_argument("--split", choices=SPLITS, required=True)
            p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        result = make_plan(args.stage, args.output, args.shards_per_split)
    elif args.command == "encode":
        import torch
        from .video.encoder import FrozenVJEPAEncoder
        _, protocol, plan_data, _ = _check_plan(args.stage, args.plan)
        _check_gate(args.gate_report, plan_data["protocol_sha256"], protocol["encoder"], fixture=protocol["fixture"])
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if (not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu)
                or not torch.cuda.is_available() or torch.cuda.device_count() != 1):
            raise ValueError("shard worker requires exactly one allocated and visible physical GPU UUID")
        encoder = FrozenVJEPAEncoder.from_pretrained(
            protocol["encoder"]["model_id"], protocol["encoder"]["model_revision"],
            "cuda", args.clip_batch_size)
        result = encode_shard(args.stage, args.plan, args.shard, args.gate_report, args.shard_root, encoder,
                              hardware={"uuid": gpu, "host": platform.node(),
                                        "gpu": torch.cuda.get_device_name(0),
                                        "clip_batch_size": args.clip_batch_size})
    else:
        result = aggregate_split(args.stage, args.plan, args.split, args.gate_report, args.shard_root, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
