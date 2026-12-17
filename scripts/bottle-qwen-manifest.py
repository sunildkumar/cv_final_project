#!/usr/bin/env python3
"""Bind archived bottle windows to lossless slices of verified RGB footage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


CLASSES = ("continue", "fail", "complete")
GEOMETRY = (256, 256, 3)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def decode(episode: dict) -> np.ndarray:
    path = Path(episode["video_path"])
    if digest(path) != episode["video_sha256"]:
        raise ValueError(f"RGB digest mismatch: {path}")
    video = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate",
                "-of", "json", str(path),
            ],
            timeout=30,
        )
    )["streams"]
    if len(video) != 1 or (video[0]["height"], video[0]["width"], 3) != GEOMETRY:
        raise ValueError(f"RGB geometry mismatch: {path}")
    if any(Fraction(video[0][key]) != 20 for key in ("avg_frame_rate", "r_frame_rate")):
        raise ValueError(f"RGB frame rate mismatch: {path}")
    data = subprocess.check_output(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
            "-i", str(path), "-map", "0:v:0", "-vsync", "0",
            "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        timeout=120,
    )
    pixels = np.frombuffer(data, dtype=np.uint8).reshape((-1, *GEOMETRY))
    if len(pixels) != episode["frames_total"]:
        raise ValueError(f"RGB frame count mismatch: {path}")
    return pixels


def write_json(path: Path, value: object) -> None:
    with path.open("x") as file:
        json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def prepare(plan_path: Path, index_path: Path, pilot: Path, audit: Path, output: Path) -> None:
    plan = json.loads(plan_path.read_text())
    index = json.loads(index_path.read_text())
    if plan["counts"]["total"]["episodes"] != 3650:
        raise ValueError("Expected continuous development v1")
    if set(plan["counts"]) != {"total", "train", "validation"}:
        raise ValueError("Development-only split required")
    by_id = {episode["episode_id"]: episode for episode in plan["episodes"]}
    if len(by_id) != 3650 or any(episode["split"] not in ("train", "validation") for episode in by_id.values()):
        raise ValueError("Invalid development plan membership")

    paths = {"plan": plan_path, "pooled_index": index_path}
    paths["labels"] = pilot / "labels.npz"
    paths["pilot_predictions"] = pilot / "fit-validation-predictions.npz"
    with np.load(paths["labels"]) as labels, np.load(paths["pilot_predictions"]) as predictions:
        known = (labels["target"] >= 0) & ~labels["train"]
        matched = known & (labels["future"] >= 0)
        expected_rows = np.flatnonzero(matched)
        if not np.array_equal(predictions["row"], expected_rows):
            raise ValueError("Pilot prediction rows do not exactly match eligible labels")
        for key in ("scene", "episode", "end", "target"):
            if not np.array_equal(predictions[key], labels[key][expected_rows]):
                raise ValueError(f"Pilot prediction membership mismatch: {key}")
        unknown = int(np.count_nonzero((labels["target"] < 0) & ~labels["train"]))
        missing_future = int(np.count_nonzero(known & ~matched))
        if (unknown, missing_future) != (20, 0):
            raise ValueError("Unexpected validation exclusions")
        if list(np.bincount(predictions["target"])) != [849, 352, 228]:
            raise ValueError("Unexpected validation class counts")
        rows = []
        videos = {}
        for position, (row, scene, episode_index, end, target) in enumerate(
            zip(*(predictions[key] for key in ("row", "scene", "episode", "end", "target")), strict=True)
        ):
            pooled = index["episodes"][int(episode_index)]
            episode = by_id[pooled["episode_id"]]
            if not (
                episode["split"] == pooled["split"] == "validation"
                and episode["group_id"] == pooled["group_id"] == f"goal2-scene-{scene:04d}"
                and int(end) in pooled["ends"]
                and pooled["ends"] == episode["ends"]
                and 15 <= end < episode["frames_total"]
                and (end - 15) % 10 == 0
            ):
                raise ValueError(f"RGB/label endpoint mismatch: {episode['episode_id']} {end}")
            videos[episode["episode_id"]] = episode
            rows.append(
                {
                    "position": position, "pilot_row": int(row), "scene": int(scene),
                    "episode": episode["episode_id"], "end": int(end),
                    "start": int(end) - 15, "truth": CLASSES[target],
                    "video_sha256": episode["video_sha256"],
                }
            )
        if len(videos) != 150 or len({row["scene"] for row in rows}) != 30:
            raise ValueError("Unexpected validation scene or attempt count")
        if len({(row["episode"], row["end"]) for row in rows}) != len(rows):
            raise ValueError("Duplicate window")
        controls = {
            name: predictions[f"{key}_prediction"].tolist()
            for name, key in (("majority", "D1"), ("elapsed", "D2"), ("actual-future-oracle", "D7"))
        }
        for method in ("current", "mlp"):
            for seed in (2026, 2027, 2028):
                name = f"{method}-seed{seed}"
                paths[name] = audit / f"{method}-build/s{seed}.npz"
                with np.load(paths[name]) as baseline:
                    for actual, expected in (("row", "row"), ("scene", "scene"), ("y", "target")):
                        if not np.array_equal(baseline[actual], predictions[expected]):
                            raise ValueError(f"{name} cohort mismatch: {actual}")
                    scores = baseline["standard"]
                    if scores.shape != (len(rows), 3) or not np.isfinite(scores).all():
                        raise ValueError(f"Invalid archived probabilities: {name}")
                    controls[name] = scores.argmax(axis=1).tolist()

    # Three bounded training-only fixtures exercise both media paths.
    train = [episode for episode in plan["episodes"] if episode["split"] == "train"]
    smoke = [
        {
            "position": position, "episode": episode["episode_id"],
            "start": 0, "end": 15, "video_sha256": episode["video_sha256"],
        }
        for position, episode in enumerate(train[:3])
    ]
    for row, episode in zip(smoke, train, strict=False):
        videos[row["episode"]] = episode

    output.mkdir()
    media = output / "rgb"
    media.mkdir()

    def save_video(episode: dict) -> None:
        pixels = decode(episode)
        np.save(media / f"{episode['episode_id']}.npy", pixels, allow_pickle=False)

    # Decode smoke input first, then the validation endpoints' source footage.
    for episode in train[:3]:
        save_video(episode)
    write_json(output / "smoke.json", smoke)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(save_video, (item for item in videos.values() if item["split"] == "validation")))
    write_json(output / "controls.json", controls)
    write_json(
        output / "validation.json",
        {
            "data": "continuous-v1-development",
            "geometry": GEOMETRY, "fps": 20,
            "sources": {key: {"path": str(path), "sha256": digest(path)} for key, path in paths.items()},
            "classes": CLASSES, "unknown_target": unknown, "missing_future": missing_future,
            "rows": rows, "video_arrays": {path.stem: digest(path) for path in sorted(media.glob("*.npy"))},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for value in ("plan", "index", "pilot", "audit", "output"):
        parser.add_argument(value, type=Path)
    args = parser.parse_args()
    prepare(args.plan, args.index, args.pilot, args.audit, args.output)
