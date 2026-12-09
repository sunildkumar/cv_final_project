"""Verify completed Goal 2 scale worker receipts and produce split audit summaries."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assigned_parts(config, split, worker):
    start, end, workers, width = config["allocation"][split]
    scenes = list(range(start + workers.index(worker), end, len(workers)))
    return [scenes[i:i + width] for i in range(0, len(scenes), width)]


def worker_receipt(directory, device, scenes, source):
    if (directory / "collect.exit").read_text().strip() != "0":
        raise ValueError(f"collection failed at {directory}")
    finished, = directory.glob("lease-*-finished.json")
    admitted = finished.with_name(finished.name.replace("-finished.json", ".json"))
    a, b = read(admitted), read(finished)
    keys = {"pid", "boot_id", "process_start_ticks", "scenes", "source", "command",
            "gpu", "gpu_family", "host", "plan_sha256"}
    if (a["status"] != "admitted" or b["status"] != "finished"
            or any(a[key] != b[key] for key in keys)
            or a["scenes"] != scenes or a["source"] != source
            or a["gpu"] != device["uuid"] or a["host"] != device["host"]):
        raise ValueError(f"collection receipts do not match dispatch at {directory}")
    elapsed = (datetime.fromisoformat(b["timestamp"]) - datetime.fromisoformat(a["timestamp"])).total_seconds()
    if elapsed <= 0:
        raise ValueError(f"invalid worker duration at {directory}")
    return dict(host=a["host"], index=device["index"], gpu=a["gpu"], source=a["source"],
                plan_sha256=a["plan_sha256"], admitted=a["timestamp"], finished=b["timestamp"],
                scene_count=len(scenes), duration_seconds=elapsed,
                admitted_sha256=digest(admitted), finished_sha256=digest(finished))


def summarize(root, dispatch, split, source):
    config = read(dispatch)
    dispatch_hash = digest(dispatch)
    records = []
    workers = []
    inputs = {}
    expected_files = set()
    for worker in config["allocation"][split][2]:
        parts = assigned_parts(config, split, worker)
        directory = root / split / f"worker-{worker}"
        device = config["workers"][worker]
        worker_record = worker_receipt(directory, device, sum(parts, []), source)
        workers.append(worker_record)
        for part, scenes in enumerate(parts):
            seal_path = directory / f"part-{part:02d}/seal.json"
            expected_files.add(seal_path)
            seal = read(seal_path)
            manifest = seal_path.with_name("manifest.jsonl")
            if (seal["source"] != source or seal["split"] != split or seal["worker"] != worker
                    or seal["part"] != part or seal["scenes"] != scenes or seal["gpu"] != device["uuid"]
                    or seal["dispatch_sha256"] != dispatch_hash or seal["manifest_sha256"] != digest(manifest)
                    or seal["plan_sha256"] != worker_record["plan_sha256"]):
                raise ValueError(f"seal does not match the manifest and dispatch at {seal_path}")
            rows = [json.loads(line) for line in manifest.read_text().splitlines()]
            if [(row["scene_id"], row["attempt"]) for row in rows] != [
                    (scene, attempt) for scene in scenes for attempt in range(5)]:
                raise ValueError(f"mismatched split membership at {manifest}")
            records.extend(rows)
            inputs[str(manifest.relative_to(root))] = dict(manifest_sha256=seal["manifest_sha256"],
                                                         seal_sha256=digest(seal_path))
    if set((root / split).glob("worker-*/part-*/seal.json")) != expected_files:
        raise ValueError(f"unexpected sealed parts in {split}")
    start, end, _, _ = config["allocation"][split]
    if len(records) != 5 * (end - start) or len({r["episode_id"] for r in records}) != len(records):
        raise ValueError(f"invalid episode inventory in {split}")
    grouped = {row["scene_id"]: row for row in records if row["attempt"] == 0}
    for key in ("group_id", "scene_seed", "initial_state_sha256"):
        if len({row[key] for row in grouped.values()}) != len(grouped):
            raise ValueError(f"duplicate {key} in {split}")
    rows_eligible = [r for r in records if r["release_frame"] is not None and r["release_frame"] >= 55
                     and r["upright_supported_at_2s"] is not None]
    audit = dict(source=source, dispatch_sha256=dispatch_hash, split=split,
                 groups=len(grouped), attempts=len(records), manifests=inputs, workers=workers,
                 admitted_gpu_hours=sum(w["duration_seconds"] for w in workers) / 3600)
    if split != "test":
        audit.update(native_success=sum(r["native_success"] for r in records),
                     statuses=Counter(r["label_status"] for r in records), eligible=len(rows_eligible),
                     eligible_group_count=len({r["group_id"] for r in rows_eligible}),
                     eligible_stable=sum(r["upright_supported_at_2s"] for r in rows_eligible))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dispatch", type=Path)
    parser.add_argument("split", choices=["smoke", "train", "test"])
    parser.add_argument("source")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.dispatch, args.split, args.source), indent=2))


if __name__ == "__main__":
    main()
