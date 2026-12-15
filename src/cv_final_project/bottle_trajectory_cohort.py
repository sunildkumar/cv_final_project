"""Compare within- and between-scene bottle trajectory distances at fixed times."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_physical import PLAN_SHA256, digest, read_json
from .bottle_stream import Target
from .bottle_stream_labels import _episode_map, _first_terminal, build_labels
from .bottle_trajectory import fit_pca
from .stream_tune import save_json
from .stream_tune_data import LABELS_SHA256, POOLED_INDEX_SHA256, load_data
from .video.bottle_oracle_cache import FPS, FUTURE_OFFSET

ORIGINS = np.arange(15, 56, 10)
DRAWS = 2000
SEED = 2026
OUTCOMES = {Target.COMPLETE: "success", Target.FAIL: "failure"}


def select_cohort(pooled, events, labels, rows):
    annotations = _episode_map(events)
    episodes = pooled["episodes"]
    membership = labels["episode"][rows]
    eligible = []
    inventory = []
    for index in np.unique(membership):
        episode = episodes[index]
        if episode["split"] != "validation":
            raise ValueError("selected a non-validation episode")
        event, _ = _first_terminal(annotations[episode["episode_id"]])
        outcome = OUTCOMES[event.target] if event else "censored"
        candidates = np.flatnonzero(membership == index)
        ends = labels["end"][rows[candidates]]
        by_end = dict(zip(ends, candidates, strict=True))
        if len(by_end) != len(candidates):
            raise ValueError("duplicate validation endpoint")
        reason = "eligible"
        if event is None:
            reason = "censored"
        elif event.frame <= ORIGINS[-1] + FUTURE_OFFSET:
            reason = "early_terminal"
        elif not all(end in by_end for end in ORIGINS):
            reason = "missing_origin"
        record = dict(scene=episode["group_id"], episode=episode["episode_id"],
                      outcome=outcome, outcome_frame=event.frame if event else None,
                      subtype=event.subtype if event else None, disposition=reason)
        inventory.append(record)
        if reason == "eligible":
            indices = np.asarray([by_end[end] for end in ORIGINS])
            cache_ends = np.asarray(episode["ends"])
            current = labels["current"][rows[indices]] - episode["row_start"]
            future = labels["future"][rows[indices]] - episode["row_start"]
            if (np.any(current < 0) or np.any(future >= len(cache_ends))
                    or not np.array_equal(cache_ends[current], ORIGINS)
                    or not np.array_equal(cache_ends[future], ORIGINS + FUTURE_OFFSET)
                    or int(record["scene"].rsplit("-", 1)[1]) != labels["scene"][rows[indices[0]]]):
                raise ValueError("validation identities or endpoint alignment differ")
            eligible.append((record, indices))
    selected = {}
    for record, indices in sorted(eligible, key=lambda item: item[0]["episode"]):
        if record["scene"] in selected:
            record["disposition"] = "duplicate_scene"
        else:
            record["disposition"] = "included"
            record["matched_rows"] = rows[indices].tolist()
            selected[record["scene"]] = (record, indices)
    return inventory, list(selected.values())


def distance_matrix(anchor, reference):
    difference = anchor[:, None] - reference[None, :]
    return np.sqrt(np.mean(np.square(difference), axis=-1))


def pair_weights(anchor, reference, same):
    product = anchor[:, :, None] * reference[:, None, :]
    if same:
        diagonal = np.arange(anchor.shape[1])
        product[:, diagonal, diagonal] = 0
    return product / product.sum(axis=(1, 2), keepdims=True)


def measure(paths, weights, other_paths, other_weights):
    n = len(ORIGINS)
    anchors, future = paths[:, :n], paths[:, -n:]
    same_weights = pair_weights(weights, weights, same=True)
    other_weights = pair_weights(weights, other_weights, same=False)
    normalized = weights / weights.sum(axis=1, keepdims=True)

    def compare(reference, pair):
        distances = distance_matrix(anchors, reference)
        return np.einsum("rij,ijt->rt", pair, distances)

    within = np.sqrt(np.square(anchors - future).mean(axis=-1))
    daily = {"within_2s": normalized @ within}
    for suffix, same, other in (("2s", future, other_paths[:, -n:]),
                                 ("0s", anchors, other_paths[:, :n])):
        daily[f"same_outcome_{suffix}"] = compare(same, same_weights)
        daily[f"other_outcome_{suffix}"] = compare(other, other_weights)
    daily["same_outcome_minus_within_2s"] = daily["same_outcome_2s"] - daily["within_2s"]
    for suffix in ("2s", "0s"):
        daily[f"other_minus_same_outcome_{suffix}"] = (
            daily[f"other_outcome_{suffix}"] - daily[f"same_outcome_{suffix}"])

    result = {}
    for key, estimates in daily.items():
        summary = estimates.mean(axis=1)
        result[key] = dict(point=float(summary[0]),
                           interval=np.quantile(summary[1:], [0.025, 0.975]).tolist(),
                           by_origin=estimates[0].tolist())
    return result


def run(args):
    device = torch.device("cpu")
    raw = load_data(args.pilot, args.pooled, device, spatial=False)
    pooled = read_json(args.pooled / "index.json")
    events = read_json(args.events)
    if pooled["plan_sha256"] != PLAN_SHA256:
        raise ValueError("unexpected raw plan")
    labels, _ = build_labels(events, pooled, horizon_frames=FUTURE_OFFSET)
    with np.load(args.pilot / "labels.npz", allow_pickle=False) as released:
        if any(not np.array_equal(value, released[key]) for key, value in labels.items()):
            raise ValueError("regenerated labels differ from the frozen cohort")
    mask = ~raw["train"]
    rows = raw["row"][mask].numpy()
    inventory, selected = select_cohort(pooled, events, labels, rows)
    counts = Counter(record["outcome"] for record, _ in selected)
    result = dict(
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        labels_sha256=LABELS_SHA256, pooled_index_sha256=POOLED_INDEX_SHA256,
        global_sha256=pooled["representations"]["global"]["sha256"],
        events_sha256=digest(args.events), origination_frames=ORIGINS.tolist(),
        fps=FPS, horizon_frames=FUTURE_OFFSET, bootstrap_draws=DRAWS, bootstrap_seed=SEED,
        validation_windows=len(rows), inventory=inventory, outcome_counts=dict(counts),
    )
    if min(counts[outcome] for outcome in OUTCOMES.values()) >= 2:
        current, future = raw["x"][mask].numpy(), raw["future"][mask].numpy()
        rng = np.random.default_rng(SEED)
        paths, weights = {}, {}
        center, components, explained = fit_pca(raw["x"][raw["train"]])
        with np.load(args.pca, allow_pickle=False) as pca:
            for key, value in (("center", center), ("components", components)):
                if not np.allclose(value, pca[key], rtol=1e-9, atol=1e-10):
                    raise ValueError(f"training PCA does not reproduce I8 {key}")
            center, components = pca["center"], pca["components"]
        result.update(pca_sha256=digest(args.pca), explained_variance_ratio=explained.tolist(),
                      trajectory_frames=np.union1d(ORIGINS, ORIGINS + FUTURE_OFFSET).tolist(),
                      pca_training_windows=int(raw["train"].sum()), projected={})
        for outcome in OUTCOMES.values():
            indices = np.stack([indices for record, indices in selected if record["outcome"] == outcome])
            x, y = current[indices], future[indices]
            if not np.array_equal(x[:, -1], y[:, 0]):
                raise ValueError("the shared origin/target endpoint differs")
            paths[outcome] = np.concatenate((x, y[:, 1:]), axis=1).astype(np.float64)
            weights[outcome] = np.r_[np.ones((1, len(indices))),
                                     rng.standard_exponential((DRAWS, len(indices)))]
            result["projected"][outcome] = ((paths[outcome] - center) @ components).tolist()
        result["distances"] = {
            outcome: measure(paths[outcome], weights[outcome], paths[other], weights[other])
            for outcome, other in (("success", "failure"), ("failure", "success"))
        }

    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "cohort.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "pooled", "events", "pca", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
