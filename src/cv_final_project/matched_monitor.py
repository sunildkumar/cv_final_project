"""Compare held-out monitors at identical elapsed times and initial scenes."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

BASELINES = ("clock", "reset-mlp-0", "dino-mlp-0", "vjepa-mlp-0")
MODELS = (*BASELINES, *(f"vjepa-{m}-{w}" for m in ("mlp", "rnn", "gru", "transformer")
                       for w in (0, 1) if (m, w) != ("mlp", 0)))


def ap(labels, scores):
    """Threshold-grouped AP gives tied examples identical treatment."""
    y, p = np.asarray(labels), np.asarray(scores)
    if not y.sum():
        raise ValueError("AP needs positives")
    result = 0.
    for threshold in np.unique(p[y == 1]):
        result += y[p == threshold].sum() * y[p >= threshold].mean()
    return float(result / y.sum())


def windows(manifest, annotations):
    labels = {r["episode_id"]: r for r in map(json.loads, annotations.read_text().splitlines())}
    expected = {}
    splits = {}
    for row in map(json.loads, manifest.read_text().splitlines()):
        scene = row["scene_id"]
        if splits.setdefault(scene, row["split"]) != row["split"]:
            raise ValueError("scene split overlap")
        if row["split"] != "test":
            continue
        episode = row["episode_id"]
        success = row["first_success_frame"] is not None
        onset = None
        if not success:
            label = labels[episode]
            for key in ("scene_id", "split", "video_sha256", "frames", "fps"):
                if row[key] != label[key]:
                    raise ValueError(f"annotation mismatch {episode} {key}")
            if label["onset"] is None:
                continue
            onset = int(np.ceil(label["onset"] * 20))
            if onset != label["onset_frame"]:
                raise ValueError("annotation rounding mismatch")
        for t in range(15, row["frames"] - 1, 16):
            expected[episode, t] = scene, success, int(not success and t >= onset)
    return expected


def scores(root, reset, expected):
    values, published = {}, {}
    for name in MODELS[1:]:
        directory = (reset if name == "reset-mlp-0" else root) / f"{name}-test"
        with (directory / "predictions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        lookup = {(r["episode_id"], int(r["cutoff_frame"])): r for r in rows}
        if len(rows) != len(expected) or lookup.keys() != expected.keys():
            raise ValueError(f"window mismatch for {name}")
        for k, (_, _, label) in expected.items():
            if int(lookup[k]["label"]) != label:
                raise ValueError(f"label mismatch {k}")
        for field, model in (("score", name), ("clock_score", "clock")):
            p = np.array([float(lookup[k][field]) for k in expected])
            if not np.isfinite(p).all():
                raise ValueError("invalid score")
            if model in values:
                np.testing.assert_array_equal(values[model], p)
            values[model] = p
        metrics = json.loads((directory / "metrics.json").read_text())
        published[name] = metrics["matched_time_ap"]
        published["clock"] = metrics["clock_matched_time_ap"]
    return values, published


def paired(groups, seed=2026):
    """Average pairs per scene/time, times per scene, then scenes equally."""
    per_scene = defaultdict(list)
    count = 0
    for (scene, _), (positive, negative) in groups.items():
        if not positive or not negative:
            continue
        difference = np.asarray(positive)[:, None] - np.asarray(negative)[None, :]
        count += difference.size
        per_scene[scene].append(float(((difference > 0) + .5 * (difference == 0)).mean()))
    if not per_scene:
        return None
    means = np.array([np.mean(per_scene[k]) for k in sorted(per_scene)])
    bootstrap = np.random.default_rng(seed).choice(means, (5000, len(means))).mean(1)
    return dict(accuracy=float(means.mean()), scenes=len(means), pairs=count,
                interval=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                by_scene={k: float(np.mean(v)) for k, v in per_scene.items()})


def analyze(expected, values):
    scenes, success, y = map(np.asarray, zip(*expected.values()))
    times = np.array([t for _, t in expected])
    result = {}
    for name, p in values.items():
        if name in ("reset-mlp-0", "clock"):
            keys = scenes if name == "reset-mlp-0" else times
            for key in np.unique(keys):
                if np.ptp(p[keys == key]) != 0:
                    raise ValueError(f"{name} varies within matched group {key}")
        points = {}
        groups = defaultdict(lambda: ([], []))
        for t in np.unique(times):
            mask = times == t
            if not success[mask].any() or not y[mask].any():
                continue
            points[int(t)] = dict(ap=ap(y[mask], p[mask]), active=int(mask.sum()),
                                  positive=int(y[mask].sum()))
            for scene, label, score in zip(scenes[mask], y[mask], p[mask]):
                groups[int(scene), int(t)][1-int(label)].append(score)
        if not points:
            raise ValueError("no eligible times")
        result[name] = dict(matched_ap=float(np.mean([v["ap"] for v in points.values()])),
                            points=points, paired=paired(groups))
    return result


def paired_differences(result, reference="dino-mlp-0", field="difference_vs_latest"):
    """Use identical resampled scenes for both methods in every contrast."""
    baseline = result[reference]["paired"]
    if baseline is None:
        return
    base = baseline["by_scene"]
    for row in result.values():
        other = row["paired"]["by_scene"]
        if other.keys() != base.keys():
            raise ValueError("mismatched contributing scenes")
        delta = np.array([other[k] - base[k] for k in sorted(base)])
        draws = np.random.default_rng(2026).choice(delta, (5000, len(delta))).mean(1)
        row[field] = dict(mean=float(delta.mean()),
                                           interval=np.percentile(draws, [2.5, 97.5]).tolist())


def plot(result, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    labels = ("Elapsed time", "Reset image", "Latest image", "Video MLP", "Video GRU")
    colors = ("#626973", "#bd621d", "#7055aa", "#087d79", "#bb335f")
    for i, (name, label, color) in enumerate(zip((*BASELINES, "vjepa-gru-0"), labels, colors)):
        points = result[name]["points"]
        axes[0].plot([t/20 for t in points], [v["ap"] for v in points.values()],
                     label=label, color=color, ls="--" if not i else "-", lw=2)
        match = result[name]["paired"]
        if match:
            lo, hi = match["interval"]
            axes[1].hlines(i, lo, hi, color=color, lw=3)
            axes[1].plot(match["accuracy"], i, "o", color=color)
    axes[0].set(title="Rank active clips at the same time", xlabel="Elapsed seconds",
                ylabel="Average precision", ylim=(0, 1.02))
    axes[0].legend(frameon=False)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].axvline(.5, color="#999", ls=":")
    axes[1].set(title="Also match the initial scene", yticks=range(len(labels)), yticklabels=labels,
                xlim=(0, 1), xlabel="Pair accuracy with 95% scene bootstrap interval")
    axes[1].invert_yaxis()
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"matched.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "manifest", "annotations", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--reset", type=Path)
    args = parser.parse_args()
    expected = windows(args.manifest, args.annotations)
    values, published = scores(args.root, args.reset or args.root, expected)
    result = analyze(expected, values)
    paired_differences(result)
    paired_differences(result, "vjepa-mlp-0", "difference_vs_video_mlp")
    for name, target in published.items():
        np.testing.assert_allclose(result[name]["matched_ap"], target)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "matched.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    plot(result, args.output)


if __name__ == "__main__":
    main()
