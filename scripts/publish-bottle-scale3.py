"""Publish a complete development-only index from sealed scale3 parts."""

import argparse
from collections import Counter
from datetime import datetime
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

path = Path(__file__).with_name("bottle-scale3.py")
spec = importlib.util.spec_from_file_location("bottle_scale3", path)
scale3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scale3)
scale = scale3.scale
digest = scale3.digest
read = scale.read

LEGACY_PLAN = "7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60"


def legacy_inputs(plan, previous):
    if digest(plan) != LEGACY_PLAN:
        raise ValueError("legacy raw development plan differs from the recorded pin")
    original = read(previous / "reference.json")
    dispatch = scale3.CONFIG_FILE
    if original["manifests"] != read(dispatch)["reference_manifests"]:
        raise ValueError("prior reference pins differ")
    records = [original]
    # Only previous seal identity metadata is needed, including for held-out roles.
    for split, (start, stop, workers, _) in read(dispatch)["allocation"].items():
        seen = set()
        for worker in workers:
            for part_index, scenes in enumerate(scale.list_parts(read(dispatch), split, worker)):
                folder = previous / split / f"worker-{worker}" / f"part-{part_index:02d}"
                seal = read(folder / "seal.json")
                if (seal["dispatch_sha256"] != digest(dispatch) or seal["scenes"] != scenes
                        or seal["group_ids"] != [f"goal2-scene-{scene:04d}" for scene in scenes]
                        or seal["attempts"] != 5 * len(scenes)):
                    raise ValueError(f"previous scale-v1 membership differs at {folder}")
                records.append(seal)
                seen.update(scenes)
        if seen != set(range(start, stop)):
            raise ValueError(f"previous scale-v1 membership incomplete for {split}")
    if sum(len(record["group_ids"]) for record in records) != 916:
        raise ValueError("previous reset inventory does not contain 916 prior groups")
    rows = [{**row, "source": "legacy-development"} for row in read(plan)["episodes"]]
    if Counter(row["split"] for row in rows) != {"train": 3500, "validation": 150}:
        raise ValueError("legacy development split counts differ")
    return rows, records


def sealed_part(folder, scenes, source, campaign_sha):
    seal = read(folder / "seal.json")
    manifest = folder / "manifest.jsonl"
    if (seal["scenes"] != scenes or seal["source"] != source
            or seal["campaign"] != campaign_sha or seal["manifest_sha256"] != digest(manifest)
            or seal["counts"]["attempts"] != 5 * len(scenes)):
        raise ValueError(f"part seal differs at {folder}")
    rows = scale.manifest_rows(manifest)
    order = [(scene, attempt) for scene in scenes for attempt in range(5)]
    if [(row["scene_id"], row["attempt"]) for row in rows] != order:
        raise ValueError(f"manifest inventory differs at {folder}")
    admitted, = folder.glob("lease-*-finished.json")
    lease = read(admitted)
    if (lease["scenes"] != scenes or lease["source"] != source or lease["gpu"] != seal["uuid"]
            or lease["status"] != "finished"):
        raise ValueError(f"finish receipt disagrees at {folder}")
    owner = read(folder / "owner.json")
    if owner != seal["admission"] or owner["pid"] != lease["pid"] or owner["boot"] != lease["boot_id"]:
        raise ValueError(f"owner receipt disagrees at {folder}")
    start = read(admitted.with_name(admitted.name.replace("-finished", "")))
    fields = ("source", "gpu", "host", "pid", "boot_id", "process_start_ticks", "plan_sha256", "scenes")
    if start["status"] != "admitted" or any(lease[key] != start[key] for key in fields):
        raise ValueError(f"admission receipt disagrees at {folder}")
    elapsed = (datetime.fromisoformat(lease["timestamp"]) - datetime.fromisoformat(start["timestamp"])).total_seconds()
    if elapsed <= 0:
        raise ValueError(f"nonpositive rollout time at {folder}")
    return seal, rows, elapsed


def geometry(reports):
    names = ("cabinet_delta", "arm_delta", *read(scale3.CONFIG_FILE)["free_delta"])
    values = {name: np.asarray([
        report.get(name, report["free_delta"].get(name)) for report in reports
    ]) for name in names}
    return {name: {
        "p05": np.quantile(array, .05, axis=0).tolist(),
        "p50": np.quantile(array, .50, axis=0).tolist(),
        "p95": np.quantile(array, .95, axis=0).tolist(),
    } for name, array in values.items()}


def publish(root, legacy_plan, previous):
    root, legacy_plan, previous = (p.resolve(strict=True) for p in (root, legacy_plan, previous))
    campaigns = root / "campaign.json"
    campaign = read(campaigns)
    campaign_sha = digest(campaigns)
    roles = scale3.membership()
    batches = scale3.batches(roles)
    if (campaign["protocol"] != scale3.PROTOCOL or campaign["batches"] != batches
            or campaign["roles"] != {str(scene): role for scene, role in roles.items()}):
        raise ValueError("campaign assignment differs")
    if list((root / "devices").glob("*.active")):
        raise ValueError("collection still has active or unreconciled device receipts")
    legacy, reset_metadata = legacy_inputs(legacy_plan, previous)
    inputs = {}
    gpu_seconds = Counter()
    qualification = {}
    qualified = set()
    for folder in sorted((root / "qualification").iterdir()):
        slot = int(folder.name.removeprefix("slot-"))
        if not 0 <= slot < len(scale3.FLEET):
            raise ValueError(f"unknown qualification slot at {folder}")
        seal, _, elapsed = sealed_part(folder, [3570 + slot], campaign["source"], campaign_sha)
        owner = seal["admission"]
        if (owner["host"], owner["index"]) != scale3.FLEET[slot] or owner["mode"] != "qualify":
            raise ValueError(f"qualification physical board differs at {folder}")
        qualified.add(seal["uuid"])
        reset_metadata.append(seal)
        qualification[seal["uuid"]] = dict(
            groups=1, attempts=5, admitted_seconds=elapsed, seconds_with_startup_and_audit=seal["seconds"],
            payload_bytes=seal["audit_and_payload_bytes"], seal_sha256=digest(folder / "seal.json"),
        )

    new = []
    raw = {"train": [], "validation": []}
    proposals = {"train": [], "validation": []}
    rejected = Counter()
    expected = {f"part-{i:02d}" for i in range(len(batches))}
    if {p.name for p in (root / "parts").iterdir()} != expected:
        raise ValueError("scale3 part inventory is incomplete or has unexpected entries")
    for i, scenes in enumerate(batches):
        folder = root / "parts" / f"part-{i:02d}"
        seal, rows, elapsed = sealed_part(folder, scenes, campaign["source"], campaign_sha)
        if seal["uuid"] not in qualified or seal["admission"]["mode"] != "collect":
            raise ValueError(f"unqualified production device at {folder}")
        reset_metadata.append(seal)
        inputs[str(folder.relative_to(root))] = dict(
            manifest_sha256=seal["manifest_sha256"], seal_sha256=digest(folder / "seal.json"),
        )
        gpu_seconds[seal["uuid"]] += elapsed
        for row in rows:
            split = roles[row["scene_id"]]
            footage = folder / row["video_path"]
            if digest(footage) != row["video_sha256"]:
                raise ValueError(f"video changed at {footage}")
            new.append(dict(episode_id=row["episode_id"], group_id=row["group_id"],
                            split=split, video_path=str(footage), video_sha256=row["video_sha256"],
                            frames_total=row["frames_total"], ends=list(range(15, row["frames_total"], 10)),
                            source="scale3", receipt_path=str(footage.with_name("receipt.json"))))
            raw[split].append(row)
            if row["attempt"] == 0:
                proposal = read(footage.parents[1] / "scene.json")
                proposals[split].append(proposal["accepted"])
                rejected[split] += len(proposal["rejected"])
    scale.verify_separation(reset_metadata)
    episodes = sorted([*legacy, *new], key=lambda row: row["episode_id"])
    if (len({row["episode_id"] for row in episodes}) != len(episodes)
            or Counter(row["split"] for row in episodes) != {"train": 15000, "validation": 1500}):
        raise ValueError("combined development inventory differs")
    grouped = {}
    for row in episodes:
        grouped.setdefault(row["group_id"], set()).add(row["split"])
    if (any(len(splits) != 1 for splits in grouped.values())
            or any(count != 5 for count in Counter(row["group_id"] for row in episodes).values())
            or Counter(next(iter(splits)) for splits in grouped.values())
            != {"train": 3000, "validation": 300}):
        raise ValueError("combined scene pairing or role membership differs")
    result = dict(protocol=scale3.PROTOCOL, source=campaign["source"], campaign_sha256=campaign_sha,
                  legacy_development_plan_sha256=LEGACY_PLAN, parts=inputs, qualification=qualification,
                  admitted_gpu_seconds=dict(gpu_seconds),
                  added={split: dict(**scale.outcome_counts(rows), rejected_proposals=rejected[split],
                                    proposal_quantiles=geometry(proposals[split]),
                                    by_noise={str(std): scale.outcome_counts(
                                        [row for row in rows if row["noise_std"] == std]
                                    ) for std in scale3.bottle.STDS})
                         for split, rows in raw.items()},
                  episodes=episodes)
    with TemporaryDirectory(dir=root) as temporary:
        pending = Path(temporary) / "development-index.json"
        scale3.write_json(pending, result)
        (root / pending.name).hardlink_to(pending)
    print(digest(root / pending.name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("legacy_plan", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    publish(args.root, args.legacy_plan, args.previous)
