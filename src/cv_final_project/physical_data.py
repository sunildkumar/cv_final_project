"""Build verified camera-aligned state targets for training and validation only."""
import argparse
import json
from pathlib import Path

import numpy as np

from .task3_data import inventory
from .video.collection import digest

COUNTS = {"train": (700, 16090), "val": (150, 3471)}
GROUPS = {"bowl": slice(0, 3), "gripper": slice(3, 6), "drawer": slice(6, 7)}


def targets(row, root, *, held_out=False):
    if row["split"] not in ({"test"} if held_out else COUNTS):
        raise ValueError("physical probe excludes test")
    directory = root / row["episode_id"].split("/", 1)[1]
    receipt = directory / "receipt.json"
    obs = directory / "observables.npz"
    if digest(receipt) != row["receipt_sha256"]:
        raise ValueError("receipt mismatch")
    info = json.loads(receipt.read_text())
    if (info["episode_id"] != row["episode_id"] or info["video_sha256"] != row["video_sha256"]
            or digest(obs) != info["observables_sha256"]):
        raise ValueError("state identity mismatch")
    with np.load(obs, allow_pickle=False) as data:
        state = np.column_stack([data[k] for k in ("bowl_pos", "gripper_pos", "drawer_qpos")]).astype(float) * 100
    if state.shape != (row["frames"], 7) or not np.isfinite(state).all():
        raise ValueError("invalid physical state")
    for f in range(15, len(state) - 64, 16):
        yield dict(episode_id=row["episode_id"], scene_id=row["scene_id"], split=row["split"],
                   cutoff_frame=f, current_cm=state[f].tolist(), future_cm=state[f + 64].tolist())


def prepare(manifest, root, output):
    rows = [r for r in inventory(manifest) if r["split"] in COUNTS]
    records = []
    for i, row in enumerate(rows, 1):
        records.extend(targets(row, root))
        if i % 100 == 0:
            print(i, flush=True)
    for split, expected in COUNTS.items():
        if (sum(r["split"] == split for r in rows), sum(r["split"] == split for r in records)) != expected:
            raise ValueError("unexpected cohort")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        print(json.dumps(dict(manifest_sha256=digest(manifest), horizon_frames=64)), file=stream)
        for record in records:
            print(json.dumps(record), file=stream)
    print(digest(output), output)


def load(manifest, path):
    rows = {r["episode_id"]: r for r in inventory(manifest) if r["split"] in COUNTS}
    with path.open() as stream:
        if json.loads(next(stream)) != dict(manifest_sha256=digest(manifest), horizon_frames=64):
            raise ValueError("changed token inventory")
        records = list(map(json.loads, stream))
    keys = [(r["episode_id"], r["scene_id"], r["split"], f)
            for r in rows.values() for f in range(15, r["frames"] - 64, 16)]
    if keys != [(r["episode_id"], r["scene_id"], r["split"], r["cutoff_frame"]) for r in records]:
        raise ValueError("changed physical support")
    return rows, records


def errors(predictions, targets_cm):
    return {k: np.linalg.norm(predictions[:, s] - targets_cm[:, s], axis=1) for k, s in GROUPS.items()}


def metrics(predictions, records):
    future = np.asarray([r["future_cm"] for r in records])
    displacement = errors(np.asarray([r["current_cm"] for r in records]), future)
    values = errors(predictions, future)
    out = {"mean_cm": float(np.mean(list(values.values())))}
    for k, error in values.items():
        out[k + "_cm"] = float(error.mean())
        moved = displacement[k] >= 2.
        for name, mask in (("moving", moved), ("stationary", ~moved)):
            out[f"{k}_{name}_n"] = int(mask.sum())
            if mask.any():
                out[f"{k}_{name}_cm"] = float(error[mask].mean())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
