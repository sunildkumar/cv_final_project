"""Freeze grouped LIBERO splits and bind causal event labels to feature caches.

No torch, simulator, pretrained weights or video decoding is required here.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path

from .video.collection import digest, write_json
from .video.data import WindowConfig, read_manifest, write_manifest

HUB_REPO = "sunildkumar/libero-event-forecasting"
HUB_REVISION = "f631bbda6c1bb940ee6b9a8572b84187d87a8f64"
RELEASE_PATH = "releases/addbcfd8e7f7ab47a1c435f52e317a80dcc43aa459875454f2c619390fac9efd"
SPLITS = ("train", "validation", "test")
MODELS = ("current_clip_mlp", "causal_gru", "future_embedding_gru", "causal_transformer")


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def window_targets(row, config, horizon=3.0):
    """Point event in (cutoff, cutoff+horizon]; censor unavailable follow-up."""
    event = row["first_success_frame"]
    if (type(row["frames"]) is not int or row["frames"] < 1 or not math.isfinite(row["fps"])
            or row["fps"] <= 0 or (event is not None and (type(event) is not int or not 0 < event < row["frames"]))
            or bool(event is not None) != row["ever_success"]):
        raise ValueError("invalid episode event/timing metadata")
    if not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be finite and positive")
    event_time = event / row["fps"] if event is not None else math.inf
    for start in range(0, row["frames"] - config.observed_span, config.window_stride):
        cutoff = (start + config.observed_span) / row["fps"]
        positive = cutoff < event_time <= cutoff + horizon + 1e-9
        valid = cutoff < event_time and (positive or cutoff + horizon <= (row["frames"] - 1) / row["fps"] + 1e-9)
        yield {"sample_id": f'{row["episode_id"]}/window-{start:08d}', "start": start,
               "target": [float(positive), float(valid)]}


def group_key(row):
    init = row["init_state_index"]
    if (type(row["task_id"]) is not int or type(init["index"]) is not int
            or type(init["count"]) is not int or not 0 <= init["index"] < init["count"]):
        raise ValueError("invalid initial-state group")
    return f'task-{row["task_id"]:02d}/init-{init["index"]:03d}'


def inventory_rows(release):
    """Read only small metadata, checking exact sealed source identities."""
    release = Path(release)
    inventory = read_json(release / "release-inventory.json")
    for name in ("videos/metadata.jsonl", "episodes.json"):
        if digest(release / name) != inventory[name]:
            raise ValueError(f"sealed metadata checksum mismatch: {name}")
    rows = [json.loads(line) for line in (release / "videos/metadata.jsonl").read_text().splitlines()]
    ids = [row["episode_id"] for row in rows]
    episodes, _ = read_manifest(release / "episodes.json")
    if len(ids) != len(set(ids)) or set(ids) != {e.episode_id for e in episodes}:
        raise ValueError("metadata and source episode inventory differ")
    by_id = {e.episode_id: e for e in episodes}
    for row in rows:
        e = by_id[row["episode_id"]]
        group_key(row)
        if len(e.timestamps) != row["frames"] or e.fps != row["fps"] or e.split != "unassigned":
            raise ValueError("metadata geometry or original split differs from source")
        if row["intervention"] != "none":
            raise ValueError("this protocol is for the natural production release")
    return rows


def freeze(release, output, *, config=None, seed=2026, candidates=512, fixture=False):
    release, output = Path(release), Path(output)
    if output.exists():
        raise FileExistsError(output)
    config = config or WindowConfig()
    rows = inventory_rows(release)
    if not fixture and (digest(release / "episodes.json") != "eebf104253f4ed12f8c5c7bdfeee9123bce662ecc0080028db2e336c9032ef49"
                        or digest(release / "release-inventory.json") != "3fcaa7710bd9cc7463c30f2f0ec3bc641b5e367b678e9ec09d32d4904dada476"):
        raise ValueError("production freeze requires the exact published immutable release")
    if not fixture and (len(rows) != 1073 or set(r["task_id"] for r in rows) != set(range(10))):
        raise ValueError("expected the full pinned 1,073-episode production inventory")
    by_group = defaultdict(list)
    summary = {}
    for row in rows:
        targets = list(window_targets(row, config))
        summary[row["episode_id"]] = {
            "episodes": 1, "successes": int(row["ever_success"]),
            "positive": sum(t["target"] == [1.0, 1.0] for t in targets),
            "negative": sum(t["target"] == [0.0, 1.0] for t in targets),
            "censored": sum(t["target"][1] == 0 for t in targets),
        }
        by_group[group_key(row)].append(row)
    group_records = {}
    for key, members in sorted(by_group.items()):
        if len({r["init_state_index"]["task_bddl_sha256"] for r in members}) != 1:
            raise ValueError("group mixes task definitions")
        counts = {field: sum(summary[r["episode_id"]][field] for r in members)
                  for field in ("episodes", "successes", "positive", "negative", "censored")}
        group_records[key] = {"task_id": members[0]["task_id"], "episode_ids": sorted(r["episode_id"] for r in members),
                              "counts": counts, "split": "excluded"}
    eligible_tasks = sorted({r["task_id"] for r in rows} - {4})
    for task in eligible_tasks:
        keys = [k for k, g in group_records.items() if g["task_id"] == task]
        n = len(keys)
        if n < 6:
            raise ValueError("each task needs at least six independent groups")
        raw = [n * f for f in (0.70, 0.15, 0.15)]
        sizes = [int(x) for x in raw]
        preferred = 1 if eligible_tasks.index(task) % 2 == 0 else 2
        tie_order = (0, preferred, 3 - preferred)
        for i in sorted(range(3), key=lambda i: (-(raw[i] - sizes[i]), tie_order.index(i)))[:n - sum(sizes)]:
            sizes[i] += 1
        totals = sum((Counter(group_records[k]["counts"]) for k in keys), Counter())
        best = None
        for candidate in range(candidates):
            order = sorted(keys, key=lambda key: stable_hash([seed, task, candidate, key]))
            parts = [order[:sizes[0]], order[sizes[0]:sizes[0] + sizes[1]], order[sizes[0] + sizes[1]:]]
            counts = [sum((Counter(group_records[k]["counts"]) for k in p), Counter()) for p in parts]
            if any(c["positive"] == 0 or c["negative"] == 0 for c in counts):
                continue
            score = sum(((c[field] - totals[field] * fraction) / max(totals[field] * fraction, 1)) ** 2
                        for c, fraction in zip(counts, (0.70, 0.15, 0.15))
                        for field in ("episodes", "successes", "positive", "negative"))
            if best is None or score < best[0]:
                best = (score, parts)
        if best is None:
            raise ValueError(f"cannot create nonempty positive/negative splits for task {task}")
        for split, part in zip(SPLITS, best[1]):
            for key in part:
                group_records[key]["split"] = split
    if not fixture:
        audit_video_hashes(rows, {eid: (g["split"], key) for key, g in group_records.items() for eid in g["episode_ids"]})
    ranking = []
    budgets = {str(percent): [] for percent in (10, 25, 100)}
    for task in eligible_tasks:
        keys = sorted((k for k, g in group_records.items() if g["task_id"] == task and g["split"] == "train"),
                      key=lambda key: stable_hash([seed, "label-budget", key]))
        # Deliberately stratified benchmark masks: only training labels are used.
        first = next(k for k in keys if group_records[k]["counts"]["positive"] > 0)
        second = next((k for k in keys if k != first and group_records[k]["counts"]["negative"] > 0), None)
        if second is None:
            raise ValueError("training label budgets need at least two supported groups per task")
        keys = [first, second] + [k for k in keys if k not in (first, second)]
        ranking.extend(keys)
        for percent in (10, 25, 100):
            budgets[str(percent)].extend(keys[:max(2, math.ceil(len(keys) * percent / 100))])
    selected_video = next(row["episode_id"] for row in sorted(rows, key=lambda r: r["episode_id"])
                          if group_records[group_key(row)]["split"] == "train"
                          and summary[row["episode_id"]]["positive"] > 0 and summary[row["episode_id"]]["negative"] > 0)
    result = {
        "schema_version": 1, "fixture": fixture, "dataset_repo": HUB_REPO, "dataset_revision": HUB_REVISION,
        "release_path": RELEASE_PATH, "source_manifest_sha256": digest(release / "episodes.json"),
        "metadata_sha256": digest(release / "videos/metadata.jsonl"),
        "inventory_sha256": digest(release / "release-inventory.json"),
        "seed": seed, "split_ratios": [0.70, 0.15, 0.15], "stratification_candidates": candidates,
        "excluded_task_ids": [4], "group_unit": "task_id + benchmark initial-state index",
        "window_config": asdict(config), "horizon_seconds": 3.0, "groups": group_records,
        "label_budgets": budgets, "training_group_order": ranking, "single_video_episode_id": selected_video,
        "encoder": {"model_id": "facebook/vjepa2-vitl-fpc64-256",
                    "model_revision": "b3c1679b7c34d3255ef3547f27c7b226aefab26f",
                    "pooling": "encoder token mean per clip"},
        "model_sizes": {"current_clip_mlp": [208, 3], "causal_gru": [344, 3],
                        "future_embedding_gru": [344, 3], "causal_transformer": [168, 5]},
        "future_head": {"hidden_dim": 128, "num_layers": 1, "dropout": 0.0},
        "training": {"seed": 2026, "epochs": 240, "patience": 20, "batch_size": 128,
                     "learning_rate": 0.001, "aux_weight": 0.1, "dropout": 0.0,
                     "primary_metric": "macro_task_average_precision", "tie_break": "macro_task_bce"},
        "single_video": {"seed": 2026, "max_steps": 1000, "learning_rate": 0.003,
                         "max_probability_error": 0.1, "max_bce": 0.05},
        "wandb": {"entity": "cv-final-project", "project": "libero-forecasting", "base_url": "https://api.wandb.ai"},
    }
    result["audit"] = audit_protocol(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


def audit_protocol(protocol):
    seen, counts = set(), defaultdict(Counter)
    train_groups = set()
    for key, g in protocol["groups"].items():
        split = g["split"]
        if split not in (*SPLITS, "excluded") or (g["task_id"] == 4) != (split == "excluded"):
            raise ValueError("invalid task-4 exclusion or split")
        if key != f'task-{g["task_id"]:02d}/init-{int(key.rsplit("-", 1)[1]):03d}':
            raise ValueError("invalid group identity")
        for eid in g["episode_ids"]:
            if eid in seen:
                raise ValueError("episode assigned to multiple groups")
            seen.add(eid)
        counts[split].update(g["counts"])
        counts[split]["groups"] += 1
        if split == "train":
            train_groups.add(key)
    previous = set()
    budget_counts = {}
    for budget in ("10", "25", "100"):
        keys = protocol["label_budgets"][budget]
        current = set(keys)
        if len(keys) != len(current) or not previous <= current <= train_groups:
            raise ValueError("label budgets must be unique nested subsets of training groups")
        c = sum((Counter(protocol["groups"][key]["counts"]) for key in keys), Counter())
        budget_counts[budget] = {**dict(c), "groups": len(keys)}
        previous = current
    if previous != train_groups:
        raise ValueError("100% budget must cover all training groups")
    return {"splits": {k: dict(v) for k, v in counts.items()}, "label_budgets": budget_counts}


def audit_video_hashes(rows, assignments):
    splits = defaultdict(set)
    for row in rows:
        split = assignments[row["episode_id"]][0]
        if split != "excluded":
            splits[row["video_sha256"]].add(split)
    conflicts = sum(len(values) > 1 for values in splits.values())
    if conflicts:
        raise ValueError("identical source video bytes cross experimental splits")
    return {"eligible_unique_videos": len(splits), "cross_split_video_hashes": conflicts}


def stage(release, protocol_path, output, *, gate=False, verify_videos=True):
    release, output, protocol_path = Path(release), Path(output), Path(protocol_path).resolve()
    if output.exists():
        raise FileExistsError(output)
    protocol = read_json(protocol_path)
    audit_protocol(protocol)
    if (digest(release / "episodes.json") != protocol["source_manifest_sha256"]
            or digest(release / "videos/metadata.jsonl") != protocol["metadata_sha256"]
            or digest(release / "release-inventory.json") != protocol["inventory_sha256"]):
        raise ValueError("release differs from frozen protocol")
    rows = inventory_rows(release)
    assignments = {eid: (g["split"], key) for key, g in protocol["groups"].items() for eid in g["episode_ids"]}
    if set(assignments) != {r["episode_id"] for r in rows}:
        raise ValueError("protocol episode inventory differs")
    if not protocol["fixture"]:
        audit_video_hashes(rows, assignments)
    episodes, _ = read_manifest(release / "episodes.json")
    by_id = {e.episode_id: e for e in episodes}
    selected, annotations = [], []
    for row in rows:
        split, key = assignments[row["episode_id"]]
        if split == "excluded" or (gate and row["episode_id"] != protocol["single_video_episode_id"]):
            continue
        if group_key(row) != key:
            raise ValueError("episode initial-state group differs from frozen assignment")
        e = by_id[row["episode_id"]]
        if verify_videos and digest(e.video_path) != row["video_sha256"]:
            raise ValueError("video checksum differs from published metadata")
        selected.append(replace(e, split=split, video_path=os.path.relpath(e.video_path, output.resolve())))
        annotations.append({**row, "split": split, "group": key})
    if gate and (len(selected) != 1 or selected[0].split != "train"):
        raise ValueError("single-video gate must use exactly one training episode")
    output.mkdir(parents=True)
    write_manifest(output / "episodes.json", selected, {"kind": "frozen-libero-grouped-stage",
                   "protocol_sha256": digest(protocol_path), "parent_sha256": protocol["source_manifest_sha256"], "gate": gate})
    write_json(output / "annotations.json", annotations)
    write_json(output / "stage.json", {"protocol": str(protocol_path), "protocol_sha256": digest(protocol_path),
               "source_sha256": digest(output / "episodes.json"), "annotations_sha256": digest(output / "annotations.json"),
               "gate": gate, "videos_verified": verify_videos})
    return {"episodes": len(selected), "gate": gate}


def bind(stage_path, caches, output, *, fit_only=False, portable=False):
    """Require complete, exact window coverage before exposing any feature data."""
    stage_path, output = Path(stage_path).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    staged = read_json(stage_path / "stage.json")
    protocol_path = Path(staged["protocol"])
    if (digest(protocol_path) != staged["protocol_sha256"]
            or digest(stage_path / "episodes.json") != staged["source_sha256"]
            or digest(stage_path / "annotations.json") != staged["annotations_sha256"]):
        raise ValueError("staged input identity changed")
    protocol = read_json(protocol_path)
    audit_protocol(protocol)
    if not protocol["fixture"] and not staged["videos_verified"]:
        raise ValueError("production stages require video checksum verification")
    config = WindowConfig(**{**protocol["window_config"],
                            "future_offsets_seconds": tuple(protocol["window_config"]["future_offsets_seconds"])})
    rows = read_json(stage_path / "annotations.json")
    episodes, dataset_source = read_manifest(stage_path / "episodes.json")
    by_id = {e.episode_id: e for e in episodes}
    expected = {t["sample_id"]: {**t, "episode_id": r["episode_id"], "split": r["split"],
                               "group": r["group"], "task_id": r["task_id"]}
                for r in rows for t in window_targets(r, config, protocol["horizon_seconds"])}
    if fit_only:
        if staged["gate"]:
            raise ValueError("fit-only bundle requires a full stage")
        expected = {sid: record for sid, record in expected.items() if record["split"] != "test"}
    paths, hashes, profiles, seen = [], [], [], set()
    parallel_runs = set()
    for cache in caches:
        cache = Path(cache).resolve()
        report = read_json(cache)
        parallel_runs.add((report.get("parallel_plan_sha256"), report.get("gate_sha256")))
        if report.get("manifest_sha256") != staged["source_sha256"] or report.get("dataset_source") != dataset_source:
            raise ValueError("cache uses another source/provenance")
        if report.get("window_config") != protocol["window_config"]:
            raise ValueError("cache clip/timing config differs from frozen protocol")
        profile = {k: report.get(k) for k in ("model_id", "model_revision", "pooling")}
        if not protocol["fixture"] and profile != protocol["encoder"]:
            raise ValueError("cache encoder differs from frozen checkpoint/pooling")
        profiles.append(profile)
        windows = report["windows"]
        if report["cached_windows"] != report["available_windows"] or len(windows) != report["cached_windows"]:
            raise ValueError("cache is partial; encode all windows explicitly")
        for w in windows:
            sid = f'{w["episode_id"]}/window-{w["window_start_frame"]:08d}'
            if sid not in expected or sid in seen or expected[sid]["split"] != report["split"]:
                raise ValueError("duplicate, unexpected, or cross-split cached window")
            relative = Path(w["file"])
            payload = (cache.parent / relative).resolve()
            if (relative.is_absolute() or ".." in relative.parts
                    or payload == cache.parent or not payload.is_relative_to(cache.parent)):
                raise ValueError("cache payload escapes its manifest directory")
            payload_sha = digest(payload)
            if "payload_sha256" in w and w["payload_sha256"] != payload_sha:
                raise ValueError(f"cache payload differs from encoder receipt: {sid}")
            expected[sid]["payload_sha256"] = payload_sha
            seen.add(sid)
        paths.append(str(cache))
        hashes.append(digest(cache))
    if seen != set(expected) or len({stable_hash(p) for p in profiles}) != 1:
        raise ValueError("cache inventory incomplete or encoder profiles differ")
    if len(parallel_runs) != 1:
        raise ValueError("cache splits belong to different parallel plans or gate reports")
    output.mkdir(parents=True)
    write_json(output / "targets.json", {"schema_version": 1, "cache_manifest_sha256s": hashes,
               "definition": "[task_success_within_3s, supervision_mask]; censor tails and post-success cutoffs",
               "records": [{"sample_id": sid, "target": t["target"]} for sid, t in sorted(expected.items())]})
    def reference(path):
        return os.path.relpath(path, output.resolve()) if portable else str(Path(path).resolve())

    bundle = {"schema_version": 2, "protocol": reference(protocol_path), "protocol_sha256": digest(protocol_path),
              "source": reference(stage_path / "episodes.json"), "source_sha256": staged["source_sha256"],
              "caches": [reference(path) for path in paths], "cache_sha256s": hashes,
              "target": reference(output / "targets.json"),
              "target_sha256": digest(output / "targets.json"), "gate": staged["gate"], "profile": profiles[0],
              "samples": {sid: {k: t[k] for k in ("episode_id", "split", "group", "task_id", "payload_sha256")}
                          for sid, t in sorted(expected.items())}}
    write_json(output / "bundle.json", bundle)
    return {"windows": len(expected), "gate": staged["gate"], "episodes": len(by_id)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for command in ("stage", "bind"):
        p = sub.add_parser(command)
        p.add_argument("--output", type=Path, required=True)
        if command == "stage":
            p.add_argument("--release", type=Path, required=True)
            p.add_argument("--protocol", type=Path, required=True)
            p.add_argument("--gate", action="store_true")
        else:
            p.add_argument("--stage", type=Path, required=True)
            p.add_argument("--cache-manifests", type=Path, nargs="+", required=True)
            p.add_argument("--fit-only", action="store_true")
            p.add_argument("--portable", action="store_true", help="store bundle-relative paths")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        result = freeze(args.release, args.output)["audit"]
    elif args.command == "stage":
        result = stage(args.release, args.protocol, args.output, gate=args.gate)
    else:
        result = bind(args.stage, args.cache_manifests, args.output, fit_only=args.fit_only, portable=args.portable)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
