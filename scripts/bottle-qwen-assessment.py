#!/usr/bin/env python3
"""Prepare frozen matched assessment clips and audit full-cohort Qwen ledgers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import re
import hashlib

import numpy as np

media = importlib.import_module("bottle-qwen-manifest")
scorer = importlib.import_module("summarize-bottle-qwen")


def roster_rows(roster, role):
    rows = []
    videos = {}
    seen = set()
    for position, item in enumerate(roster):
        scene, attempt, end, target = (item[key] for key in ("scene", "attempt", "end", "target"))
        episode = item["episode_id"]
        if role == "assessment" and not 760 <= scene <= 909:
            raise ValueError("Unexpected assessment scene")
        if role == "development" and not 0 <= scene < 760:
            raise ValueError("Unexpected development scene")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", episode):
            raise ValueError("Unsafe episode identifier")
        if (scene, attempt, end) in seen or not 15 <= end < item["frames_total"] or (end - 15) % 10:
            raise ValueError("Duplicate or invalid endpoint")
        if target not in range(3):
            raise ValueError("Roster contains an unmatched target")
        seen.add((scene, attempt, end))
        source = {key: item[key] for key in ("episode_id", "video_path", "video_sha256", "frames_total")}
        if videos.setdefault(episode, source) != source:
            raise ValueError("Conflicting episode identities")
        rows.append({
            "position": position, "scene": scene, "attempt": attempt, "episode": episode,
            "end": end, "start": end - 15, "target": target, "truth": media.CLASSES[target],
            "video_sha256": item["video_sha256"],
        })
    if not rows:
        raise ValueError("Empty roster")
    return rows, videos


def check_release(freeze, release):
    if freeze is None or release is None:
        raise ValueError("Assessment requires a frozen protocol and owner release")
    for path in (freeze, release):
        if path.is_symlink():
            raise ValueError("Symlinked protocol receipt")
        envelope = json.loads(path.read_text())
        payload = json.dumps(envelope["payload"], sort_keys=True, separators=(",", ":"), allow_nan=False)
        if hashlib.sha256(payload.encode()).hexdigest() != envelope["payload_sha256"]:
            raise ValueError("Receipt checksum mismatch")
    authorization = envelope["payload"]
    if (authorization["freeze_sha256"] != media.digest(freeze)
            or authorization["scenes"] != list(range(760, 910))
            or not authorization["authorization"]):
        raise ValueError("Assessment release mismatch")


def prepare(roster_path, roster_hash, output, role, freeze=None, release=None):
    if role == "assessment":
        check_release(freeze, release)
    if media.digest(roster_path) != roster_hash:
        raise ValueError("Roster hash mismatch")
    rows, videos = roster_rows(json.loads(roster_path.read_text()), role)
    output.mkdir()
    rgb = output / "rgb"
    rgb.mkdir()

    def decode_video(episode):
        path = rgb / f"{episode['episode_id']}.npy"
        np.save(path, media.decode(episode), allow_pickle=False)
        return episode["episode_id"], media.digest(path)

    with ThreadPoolExecutor(max_workers=6) as pool:
        hashes = dict(pool.map(decode_video, videos.values()))
    media.write_json(output / "assessment.json", {
        "data": "continuous-v1-assessment" if role == "assessment" else "continuous-v1-development",
        "roster_sha256": roster_hash, "rows": rows, "video_arrays": hashes,
        "geometry": media.GEOMETRY, "fps": 20,
    })


def audit(inputs, manifest_hash, source, output, arms):
    manifest = inputs / "assessment.json"
    if media.digest(manifest) != manifest_hash:
        raise ValueError("Assessment manifest hash mismatch")
    membership = json.loads(manifest.read_text())
    rows = membership["rows"]
    scenes, scene_index = np.unique([row["scene"] for row in rows], return_inverse=True)
    truth = np.array([row["target"] for row in rows])
    results = {}
    for name, result_path in arms.items():
        mode = scorer.verify_provenance(
            result_path, name, manifest_hash, source,
            "a72e23125ada084e0efcc06072ddd9f0b2b05618e978361727a42c5ca13278c6",
            phase="assessment",
        )
        predictions, counts, responses = scorer.read_ledger(result_path, rows, mode)
        matrix = scorer.scene_confusion(predictions, truth, scene_index, len(scenes))
        precision, recall, macro_f1 = scorer.ratios(matrix.sum(axis=0))
        results[name] = {
            "precision": precision.tolist(), "recall": recall.tolist(), "macro_f1": float(macro_f1),
            "audit": counts, "responses_sha256": media.digest(result_path / "responses.jsonl"),
        }
    media.write_json(output, {"roster_sha256": membership["roster_sha256"], "windows": len(rows),
                             "scenes": len(scenes), "arms": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    materialize = sub.add_parser("prepare")
    materialize.add_argument("role", choices=("development", "assessment"))
    materialize.add_argument("roster", type=Path)
    materialize.add_argument("roster_hash")
    materialize.add_argument("output", type=Path)
    materialize.add_argument("--freeze", type=Path)
    materialize.add_argument("--release", type=Path)
    verify = sub.add_parser("audit")
    verify.add_argument("inputs", type=Path)
    verify.add_argument("manifest_hash")
    verify.add_argument("source")
    verify.add_argument("output", type=Path)
    verify.add_argument("arms", nargs="+")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.roster, args.roster_hash, args.output, args.role, args.freeze, args.release)
    else:
        audit(args.inputs, args.manifest_hash, args.source, args.output,
              dict((name, Path(path)) for name, path in (arm.split("=", 1) for arm in args.arms)))
