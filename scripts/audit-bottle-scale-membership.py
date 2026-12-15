"""Independently check sealed scale-cache memberships against producer manifests."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check(producer, index_path, first, last, scene_count):
    index = read(index_path)
    role = index["role"]
    split = "train" if role == "development" else "test"
    cache_root = index_path.parent / role
    source_root = producer / split
    part_audits = sorted(cache_root.glob("worker-*/part-*/seal.json"))
    indexed = {Path(entry["path"]).resolve(): entry for entry in index["parts"]}
    counts = Counter()
    seen = set()
    geometry = set()
    physical_resets = set()
    simulations = set()
    receipts = {}
    for audit_path in part_audits:
        output = audit_path.parent.resolve()
        producer_part = source_root / output.relative_to(cache_root.resolve())
        source_seal = read(producer_part / "seal.json")
        part_audit = read(audit_path)
        plan_path = output / "plan.json"
        plan = read(plan_path)
        expectation = set(source_seal["scenes"])
        if (seen & expectation or len(expectation) != len(plan["scene_states"])
                or not expectation <= set(range(first, last))):
            raise ValueError(f"duplicate or unexpected scene IDs: {producer_part}")
        if (geometry.intersection(source_seal["initial_state_sha256s"])
                or physical_resets.intersection(source_seal["physical_reset_sha256s"])):
            raise ValueError(f"duplicate initial-state or physical-reset identity: {producer_part}")
        seen.update(expectation)
        geometry.update(source_seal["initial_state_sha256s"])
        physical_resets.update(source_seal["physical_reset_sha256s"])
        simulations.add(source_seal["dispatch_sha256"])
        manifest = producer_part / "manifest.jsonl"
        if (sha256(manifest) != plan["collection_manifest_sha256"]
                or sha256(producer_part / "seal.json") != plan["producer_seal_sha256"]
                or sha256(plan_path) != part_audit["plan_sha256"]):
            raise ValueError(f"producer or plan digest mismatch: {producer_part}")
        if indexed_part := indexed.pop(output, None):
            if (indexed_part["plan_sha256"] != part_audit["plan_sha256"]
                    or indexed_part["shards_sha256"] != {"shard-00": sha256(output / "shard-00/cache.json")}):
                raise ValueError(f"index digest mismatch: {output}")
        elif plan["episodes"]:
            raise ValueError(f"nonempty part omitted from index: {output}")
        attempts = {row["episode_id"]: row for row in map(json.loads, manifest.read_text().splitlines())}
        feature_rows = {row["episode_id"]: row for row in plan["episodes"]}
        if len(attempts) != 5 * len(expectation) or feature_rows.keys() - attempts.keys():
            raise ValueError(f"attempt count or feature membership mismatch: {producer_part}")
        counts["attempts"] += len(attempts)
        for episode, attempt in attempts.items():
            end = attempt["last_frame"]
            release = attempt["release_frame"]
            label = attempt["upright_supported_at_2s"]
            # Compute the two window schedules without importing the planner.
            dense = [frame for frame in range(15, end + 1, 20) if frame + 40 <= end] if split == "train" else []
            anchors = [release - lead for lead in (4, 8, 16, 32, 40)] if release is not None and label is not None else []
            if anchors and (min(anchors) < 15 or max(anchors) + 40 > end):
                anchors = []
            if not dense and not anchors:
                if episode in feature_rows:
                    raise ValueError(f"out-of-bounds episode retained: {episode}")
                continue
            row = feature_rows[episode]
            current = row["current_ends"]
            future = row["future_ends"]
            if (current != sorted(set(dense + anchors)) or future != [t + 40 for t in current]
                    or [current[i] for i in row["dense_indices"]] != dense
                    or [current[i] for i in row["evaluation_indices"]] != anchors
                    or row["label"] is not label or row["video_sha256"] != attempt["video_sha256"]
                    or row["group_id"] != attempt["group_id"] or row["split"] != split):
                raise ValueError(f"window or label mismatch: {episode}")
            counts["dense_pairs"] += len(dense)
            counts["dense_pairs_without_grasp"] += len(dense) * (attempt["grasp_frame"] is None)
            counts["unique_pairs"] += len(current)
            counts["unique_clips"] += len(set(current + future))
            if anchors:
                counts["event_attempts"] += 1
                counts["stable_event_attempts"] += int(label)
        counts["remuxed_dense_clips"] += part_audit.get("remuxed_dense_clips_matched", 0)
        counts["remuxed_event_clips"] += part_audit.get("remuxed_current_clips_matched", 0)
        receipts[str(output.relative_to(cache_root.resolve()))] = sha256(audit_path)
    old_parts = list(indexed.values())
    if ((role == "test" and old_parts) or (role == "development" and len(old_parts) != 1)
            or len(seen) != scene_count or len(geometry) != scene_count or len(physical_resets) != scene_count
            or len(simulations) != 1):
        raise ValueError("incomplete aggregate membership or competing dispatches")
    counts["scenes"] = len(seen)
    return {"index_sha256": sha256(index_path), "dispatch_sha256": simulations.pop(),
            "part_audits_sha256": receipts, "counts": dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("producer", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    role = read(args.index)["role"]
    bounds = {"development": (200, 760, 560), "test": (760, 910, 150)}
    audit = check(args.producer, args.index, *bounds[role])
    with args.output.open("x") as file:
        json.dump(audit, file, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    main()
