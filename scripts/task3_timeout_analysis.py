"""Audit early timeout forecasts, compare matched scenes and plot held-out curves."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cv_final_project.libero_train import average_precision
from cv_final_project.task3_data import CLIP, TIMEOUT_CUTOFFS
from task3_analysis import contrasts
from task3_matrix import variants
from task3_timeout_audit import digest, read

PRIMARY = TIMEOUT_CUTOFFS
FRAMES = tuple(range(CLIP - 1, PRIMARY[-1] + 1, CLIP))
SEED = 2026
DRAWS = 2000


def read_predictions(root, manifest):
    """Align a fixed test cohort by episode and frame across every variant."""
    episodes = [json.loads(line) for line in manifest.read_text().splitlines()]
    episodes = [row for row in episodes if row["split"] == "test"]
    scenes = np.array([row["scene_id"] for row in episodes])
    labels = np.array([int(row["first_success_frame"] is None) for row in episodes])
    keys = [(row["episode_id"], frame) for row in episodes for frame in FRAMES]
    if len(set(keys)) != len(keys) or set(labels) != {0, 1}:
        raise ValueError("need unique episodes with both outcomes")
    for row in episodes:
        success = row["first_success_frame"]
        if row["fps"] != 20 or row["frames"] <= FRAMES[-1] or (
            success is not None and success <= FRAMES[-1]
        ):
            raise ValueError("expected all test episodes active through frame 191 at 20 fps")
    scores = {}
    for encoder, backbone, auxiliary in variants():
        name = f"{encoder}-{backbone}-{auxiliary}"
        directory = root / f"{name}-test"
        with (directory / "predictions.csv").open() as stream:
            records = list(csv.DictReader(stream))
        by_key = {(r["episode_id"], int(r["cutoff_frame"])): r for r in records}
        if len(records) != len(keys) or by_key.keys() != set(keys):
            raise ValueError(f"incomplete or duplicate predictions for {name}")
        observed = [int(by_key[key]["label"]) for key in keys]
        np.testing.assert_array_equal(observed, np.repeat(labels, len(FRAMES)))
        values = np.array([float(by_key[key]["score"]) for key in keys]).reshape(len(labels), -1)
        if not np.all((0 <= values) & (values <= 1)):
            raise ValueError(f"invalid probability for {name}")
        reported = json.loads((directory / "cutoffs.json").read_text())
        for frame in PRIMARY:
            index = FRAMES.index(frame)
            np.testing.assert_allclose(average_precision(labels, values[:, index]),
                                       reported[str(frame)]["ap"])
        scores[name] = values
    # The clock has a single score at each fixed elapsed time.
    scores["clock"] = np.zeros((len(labels), len(FRAMES)))
    return scenes, labels, scores


def matched_scene(labels, scores):
    """Per-frame probability that a timeout outranks a success in one scene."""
    failures = scores[labels == 1]
    successes = scores[labels == 0]
    if not len(failures) or not len(successes):
        return np.full(scores.shape[1], np.nan)
    difference = failures[:, None, :] - successes[None, :, :]
    return ((difference > 0) + 0.5 * (difference == 0)).mean(axis=(0, 1))


def summarize(scenes, labels, scores, draws=DRAWS):
    groups = [np.flatnonzero(scenes == scene) for scene in np.unique(scenes)]
    primary = [FRAMES.index(frame) for frame in PRIMARY]
    pairs = sum(int(labels[g].sum()) * int((1 - labels[g]).sum()) for g in groups)
    if not pairs:
        raise ValueError("no scenes contain both outcomes")
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(groups), size=(draws, len(groups)))
    mixed = np.array([len(np.unique(labels[g])) == 2 for g in groups])
    samples = samples[mixed[samples].any(axis=1)]
    if not len(samples):
        raise ValueError("no bootstrap draws contain mixed scenes")
    indices = [np.concatenate([groups[i] for i in sample]) for sample in samples]
    curves = {}
    boot = {}
    for name, values in scores.items():
        ap = np.array([average_precision(labels, column) for column in values.T])
        matched = np.stack([matched_scene(labels[g], values[g]) for g in groups])
        concordance = np.nanmean(matched, axis=0)
        curves[name] = dict(
            ap=ap.tolist(), matched=concordance.tolist(),
            mean_ap=float(ap[primary].mean()), mean_matched=float(concordance[primary].mean()),
        )
        # Keep every attempt and cutoff together, including repeated sampled scenes.
        sampled_ap = [np.mean([average_precision(labels[idx], values[idx, j]) for j in primary])
                      for idx in indices]
        sampled_matched = np.nanmean(matched[:, primary].mean(axis=1)[samples], axis=1)
        boot[name] = dict(ap=np.array(sampled_ap), matched=sampled_matched)
        for metric, estimates in boot[name].items():
            curves[name][metric + "_interval"] = np.quantile(estimates, [0.025, 0.975]).tolist()
    comparisons = []
    for model, reference in contrasts():
        row = dict(model=model, reference=reference)
        for metric in ("ap", "matched"):
            key = "mean_" + metric
            delta = boot[model][metric] - boot[reference][metric]
            row[metric] = dict(delta=curves[model][key] - curves[reference][key],
                               interval=np.quantile(delta, [0.025, 0.975]).tolist())
        comparisons.append(row)
    return dict(frames=FRAMES, primary=PRIMARY, episodes=len(labels), timeouts=int(labels.sum()),
                scenes=len(groups), mixed_scenes=int(mixed.sum()), pairs_per_frame=pairs,
                prevalence=float(labels.mean()), seed=SEED, requested_draws=draws,
                valid_draws=len(samples), curves=curves, comparisons=comparisons)


def plot(report, output, metric):
    import matplotlib.pyplot as plt

    styles = [
        ("mlp", "Video MLP", "#007895", "o"),
        ("rnn", "RNN", "#ba5909", "s"),
        ("gru", "GRU", "#884bb2", "^"),
        ("transformer", "Transformer", "#238147", "D"),
    ]
    elapsed = np.array(report["frames"]) / 20
    curves = report["curves"]
    if metric == "ap":
        title = "Can we predict a timeout from the opening seconds?"
        ylabel = "Average precision for timeout"
        subtitle = f"{report['timeouts']} timeouts among {report['episodes']} held-out rollouts"
        baseline = "Timeout prevalence"
    else:
        title = "Can we distinguish outcomes from the same starting scene?"
        ylabel = "Within-scene concordance"
        subtitle = (f"{report['pairs_per_frame']} timeout–success pairs per cutoff across "
                    f"{report['mixed_scenes']} mixed scenes, weighted equally by scene")
        baseline = "Chance"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7), sharey=True)
    fig.subplots_adjust(left=.085, right=.98, top=.75, bottom=.24, wspace=.11)
    fig.text(.085, .92, title, fontsize=18, weight="bold")
    fig.text(.085, .86, subtitle, fontsize=12)
    for auxiliary, ax in enumerate(axes):
        for key, label, color, marker in styles:
            values = curves[f"vjepa-{key}-{auxiliary}"][metric]
            ax.plot(elapsed, values, color=color, marker=marker, ms=4, lw=2, label=label)
        ax.plot(elapsed, curves["dino-mlp-0"][metric], color="#252936", ls="--",
                lw=1.9, label="DINO baseline")
        ax.axhline(curves["clock"][metric][0], color="#747883", ls=":", lw=2, label=baseline)
        ax.set_title(("Video models trained on classification", "Video models also predict future embeddings")[auxiliary],
                     loc="left", fontsize=13, weight="bold")
        ax.set_xlabel("Elapsed time (s)")
        ax.set_xticks(np.array(PRIMARY) / 20)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6,
               frameon=False, bbox_to_anchor=(.5, .035))
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"timeout-{metric}.{suffix}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = read(args.root / "plan.json")
    if plan.get("target") != "timeout" or digest(args.manifest) != plan["vjepa"]["sha256"]:
        parser.error("expected the frozen timeout plan and matching video manifest")
    sealed = read(args.root / "frozen-selections.json")
    for encoder, backbone, auxiliary in variants():
        name = f"{encoder}-{backbone}-{auxiliary}"
        if digest(args.root / name / "selection.json") != sealed[name]:
            parser.error(f"selection changed for {name}")
    report = summarize(*read_predictions(args.root, args.manifest))
    args.output.mkdir(parents=True, exist_ok=True)
    for metric in ("ap", "matched"):
        plot(report, args.output, metric)
    (args.output / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
