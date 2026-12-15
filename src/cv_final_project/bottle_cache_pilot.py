"""Align original development embeddings to current-frame physical observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from .bottle_dynamics import load_role
from .bottle_scale_data import OLD_DEVELOPMENT_PLAN
from .video.bottle_oracle_cache import _sha256, write_json


def spatial_bins(tokens):
    """Time-major native 8 x 16 x 16 tokens, pooled into 4 x 4 spatial cells."""
    if tokens.ndim != 3 or tokens.shape[1] != 2048:
        raise ValueError("invalid token grid")
    grid = tokens.reshape(len(tokens), 8, 4, 4, 4, 4, tokens.shape[-1])
    return grid.mean((1, 3, 5), dtype=np.float32).reshape(len(tokens), 16, -1)


def states(a, frames, n):
    if len(a["sim_time"]) != n or not np.allclose(np.diff(a["sim_time"]), .05, atol=1e-6, rtol=0):
        raise ValueError("telemetry timing mismatch")
    fields = ("object_pos", "object_rot", "gripper_pos", "gripper_opening")
    out = {k: a[k][frames].astype(np.float32) for k in fields}
    if not all(np.isfinite(x).all() for x in out.values()):
        raise ValueError("nonfinite physical state")
    # Instantaneous physical predicates, independent of eventual placement.
    lifted = a["object_pos"][:, 2] >= a["object_pos"][0, 2] + .03 - 1e-12
    out["grasped"] = (lifted & a["left_contact"] & a["right_contact"])[frames]
    out["tipped"] = a["object_rot"][frames, 2, 2] <= .5
    out["supported"] = (a["target_contact"] & a["success"])[frames]
    return out


def cosine(x, y):
    norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    if np.any(norms == 0):
        raise ValueError("zero norm")
    return float(np.mean(np.sum(x * y, axis=1) / norms))


def diagnostics(data):
    x, y = data["current"], data["future"]
    train = data["split"] == "train"
    mean = x[train].mean(0, dtype=np.float64)
    val = ~train
    groups = data["group_id"][val]
    if set(groups) & set(data["group_id"][train]):
        raise ValueError("overlapping scenes")
    a, b = x[val] - mean, y[val] - mean
    # Give every window a deterministic control sampled from another scene.
    rng = np.random.default_rng(2026)
    control = np.array([rng.choice(np.flatnonzero(groups != g)) for g in groups])
    cov = np.cov(a, rowvar=False)
    return dict(raw=cosine(x[val], y[val]), centered=cosine(a, b),
                between_scene_centered=cosine(a, b[control]),
                participation_ratio=float(np.trace(cov)**2 / np.sum(cov**2)),
                total_variance=float(np.trace(cov)))


def build(cache, root, output):
    plan = cache / "plan.json"
    if _sha256(plan) != OLD_DEVELOPMENT_PLAN:
        raise ValueError("expected original development plan")
    episodes, identity = load_role(cache, plan, "development")
    manifest = root / "manifest.jsonl"
    if _sha256(manifest) != identity["collection_manifest_sha256"]:
        raise ValueError("collection identity")
    rows = {r["episode_id"]: r for r in map(json.loads, manifest.read_text().splitlines())}
    output.mkdir(parents=True, exist_ok=False)
    batches = []
    strict_failures = 0
    max_delta = 0.
    for i, episode in enumerate(episodes):
        r = episode.row
        src = rows[r["episode_id"]]
        obs = (root / r["video_path"]).with_name("observables.npz")
        if (src["video_sha256"] != r["video_sha256"] or
                _sha256(obs) != src["observables_sha256"]):
            raise ValueError(f"identity mismatch at {obs}")
        idx = r["dense_indices"]
        if not idx:
            continue
        frames = np.asarray(r["current_ends"])[idx]
        with np.load(obs, allow_pickle=False) as a:
            batch = states(a, frames, r["frames_total"])
        for k in ("current", "future", "tokens"):
            if _sha256(episode.directory / r[k]) != r["sha256"][k]:
                raise ValueError(f"corrupt {k} for {r['episode_id']}")
        for k in ("current", "future"):
            batch[k] = episode.array(k)[idx]
        tokens = episode.array("tokens")[idx]
        grid = spatial_bins(tokens)
        # The original means preceded FP16 serialization. Bound the resulting
        # per-coordinate rounding error by the mean absolute token magnitude.
        delta = np.abs(grid.mean(1) - batch["current"])
        strict_failures += int((delta > 1e-4 + 1e-5 * np.abs(batch["current"])).sum())
        max_delta = max(max_delta, float(delta.max()))
        bound = np.abs(tokens).mean(1, dtype=np.float32) * 0.0005 + 1e-5
        if not np.all(delta <= bound):
            raise ValueError(f"token/mean mismatch at {r['episode_id']}")
        batch["bins"] = grid.astype(np.float16)
        batch["frame"] = frames
        for k in ("split", "group_id", "episode_id"):
            batch[k] = np.repeat(r[k], len(idx))
        batches.append(batch)
        if i % 50 == 0:
            print(i, r["episode_id"], flush=True)
    data = {k: np.concatenate([batch[k] for batch in batches]) for k in batches[0]}
    counts = {}
    for split, expected in (("train", 7309), ("validation", 1485)):
        mask = data["split"] == split
        if mask.sum() != expected:
            raise ValueError("unexpected window coverage")
        counts[split] = dict(windows=expected, scenes=len(set(data["group_id"][mask])),
                             episodes=len(set(data["episode_id"][mask])),
                             **{k: int(data[k][mask].sum()) for k in ("grasped", "tipped", "supported")})
    report = dict(counts=counts, validation=diagnostics(data), identity=identity,
                  strict_component_failures=strict_failures, max_delta=max_delta)
    path = output / "aligned.npz"
    np.savez(path, **data)
    report["sha256"] = _sha256(path)
    write_json(output / "audit.json", report)
    print(counts, report["validation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "root", "output"):
        parser.add_argument(key, type=Path)
    build(**vars(parser.parse_args()))
