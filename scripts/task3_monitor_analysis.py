"""Independently reconstruct Task 3 onset labels and audit rollout-level alerts."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path

import numpy as np

from cv_final_project.video.collection import digest
from task3_matrix import variants


def read_jsonl(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        episode = row["episode_id"]
        if episode in rows:
            raise ValueError(f"duplicate episode {episode}")
        rows[episode] = row
    return rows


def split(row):
    return "val" if row["split"] == "validation" else row["split"]


def check_sources(manifest, labels, partial=False):
    """Check source identity, group separation and the first non-earlier frame."""
    scenes, hashes, videos = {}, {}, {}
    failures = set()
    for episode, row in manifest.items():
        group = row["scene_id"]
        expected = "train" if group < 140 else "val" if group < 170 else "test"
        if split(row) != expected or row["fps"] != 20:
            raise ValueError(f"incorrect split or frame rate for {episode}")
        if scenes.setdefault(group, row["scene_sha256"]) != row["scene_sha256"]:
            raise ValueError("one scene ID has multiple initial states")
        if hashes.setdefault(row["scene_sha256"], group) != group:
            raise ValueError("initial state repeated across scene IDs")
        if videos.setdefault(row["video_sha256"], expected) != expected:
            raise ValueError("video repeated across splits")
        if row["first_success_frame"] is None:
            if row["frames"] != 521:
                raise ValueError(f"unverified timeout for {episode}")
            failures.add(episode)
        elif row["first_success_frame"] != row["frames"] - 1:
            raise ValueError(f"unexpected success frame for {episode}")
    if not set(labels) <= failures or (not partial and set(labels) != failures):
        raise ValueError("annotation inventory differs from timeout inventory")
    for episode, label in labels.items():
        row = manifest[episode]
        if split(label) != split(row) or any(label[key] != row[key] for key in
                                             ("scene_id", "video_sha256", "frames", "fps")):
            raise ValueError(f"annotation source mismatch for {episode}")
        if label["onset"] is None:
            if label["onset_frame"] is not None:
                raise ValueError(f"unexpected timestamp for {episode}")
            continue
        if label["outcome"] != "failure":
            raise ValueError(f"timed annotation is not a failure for {episode}")
        raw = Decimal(str(label["onset"])) * 20
        if not 0 <= raw <= row["frames"] - 1 or label["onset_frame"] != int(
            raw.to_integral_value(rounding=ROUND_CEILING)
        ):
            raise ValueError(f"incorrect onset rounding for {episode}")


def targets(manifest, labels, partition):
    """Return every eligible decision and raw onset, retaining late-onset misses."""
    expected, onsets = {}, {}
    for episode, row in manifest.items():
        if split(row) != partition:
            continue
        onset = None
        if row["first_success_frame"] is None:
            if episode not in labels or labels[episode]["onset"] is None:
                continue
            onset = labels[episode]["onset"]
        onsets[episode] = onset
        for frame in range(15, row["frames"] - 1, 16):
            expected[episode, frame] = int(onset is not None and frame / 20 >= onset)
    return expected, onsets


def read_scores(path, expected):
    model, clock = {}, {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = row["episode_id"], int(row["cutoff_frame"])
            if key in model or expected.get(key) != int(row["label"]):
                raise ValueError(f"unexpected key or label {key} in {path}")
            model[key] = float(row["score"])
            clock[key] = float(row["clock_score"])
            if not (0 <= model[key] <= 1 and 0 <= clock[key] <= 1):
                raise ValueError(f"invalid probability for {key}")
    if model.keys() != expected.keys():
        raise ValueError(f"incomplete prediction file {path}")
    return model, clock


def threshold(scores, onsets):
    """Largest permitted alarm count is floor(n/20). Exclude boundary ties."""
    maxima = {episode: -np.inf for episode, onset in onsets.items() if onset is None}
    for (episode, _), score in scores.items():
        if episode in maxima:
            maxima[episode] = max(maxima[episode], score)
    ordered = sorted(maxima.values())
    if not ordered or not np.isfinite(ordered).all():
        raise ValueError("need scores for every successful validation rollout")
    return float(np.nextafter(ordered[-1 - len(ordered) // 20], np.inf))


def ap(keys, expected, scores):
    """Integrate precision over recall increments, grouping exact score ties."""
    groups = defaultdict(list)
    for key in keys:
        groups[scores[key]].append(expected[key])
    total, positive, area = 0, 0, 0.
    for score in sorted(groups, reverse=True):
        labels = groups[score]
        added = sum(labels)
        total += len(labels)
        positive += added
        area += added * positive / total
    return area / positive if positive else None


def evaluate(expected, onsets, scores, boundary):
    alerts, cutoffs = defaultdict(list), defaultdict(list)
    for key, score in scores.items():
        episode, frame = key
        cutoffs[frame].append(key)
        if score >= boundary:
            alerts[episode].append(frame)
    events = {}
    false = 0
    early = 0
    delays, strict = [], []
    for episode, onset in onsets.items():
        fired = alerts[episode]
        first = min(fired) / 20 if fired else None
        events[episode] = dict(onset=onset, first_alert=first, first_post_onset=None,
                               premature=False, delay=None)
        if onset is None:
            false += bool(fired)
            continue
        premature = any(frame / 20 < onset for frame in fired)
        early += premature
        eligible = [frame for frame in fired if frame / 20 >= onset]
        delay = min(eligible) / 20 - onset if eligible else None
        events[episode].update(first_post_onset=min(eligible) / 20 if eligible else None,
                               premature=premature, delay=delay)
        delays.append(delay)
        strict.append(None if premature else delay)
    failures = len(delays)
    successes = len(onsets) - failures
    detected = [delay for delay in delays if delay is not None]
    valid = [delay for delay in strict if delay is not None]
    matched = [ap(keys, expected, scores) for keys in cutoffs.values()
               if any(expected[k] for k in keys) and any(onsets[k[0]] is None for k in keys)]
    return dict(
        threshold=boundary, successes=successes, failures=failures, detected=len(detected),
        missed=failures-len(detected), false_alarms=false, pre_onset_alarms=early,
        success_false_alarm_rate=false/successes, pre_onset_alarm_rate=early/failures,
        coverage=len(detected)/failures, strict_coverage=len(valid)/failures,
        within_1s=sum(d <= 1 + 1e-9 for d in detected)/failures,
        within_3s=sum(d <= 3 + 1e-9 for d in detected)/failures,
        restricted_delay_3s=sum(3 if d is None else min(3, d) for d in delays)/failures,
        median_detected_delay=float(np.median(detected)) if detected else None,
        ap=ap(scores, expected, scores),
        common_prefix_ap=ap([k for k in scores if k[1] <= 191], expected, scores),
        matched_time_ap=float(np.mean(matched)) if matched else None,
        matched_cutoffs=len(matched), events=events, delays=delays, strict_delays=strict,
    )


def pilot_groups(manifest, labels):
    scenes = sorted({r["scene_id"] for r in labels.values()})
    held_out = set(scenes[::5])
    if any(split(row) != "train" for row in labels.values()):
        raise ValueError("smoke must use training scenes only")
    return {
        episode: dict(row, split="val" if row["scene_id"] in held_out else "train")
        for episode, row in manifest.items() if row["scene_id"] in scenes
    }


def clock_lookup(training):
    bins = defaultdict(list)
    for (_, frame), label in training.items():
        bins[frame].append(label)
    return {frame: float(np.float32((1 + sum(labels)) / (2 + len(labels))))
            for frame, labels in bins.items()}


def audit_split(directory, expected, onsets, boundaries, clock):
    metrics = json.loads((directory / "metrics.json").read_text())
    events = json.loads((directory / "alerts.json").read_text())
    result = {}
    for source, scores in zip(("model", "clock"), read_scores(directory / "predictions.csv", expected)):
        if source == "clock" and any(
            score != clock.get(frame, .5) for (_, frame), score in scores.items()
        ):
            raise ValueError("clock differs from training-only elapsed-time frequencies")
        if boundaries is None:
            boundary = threshold(scores, onsets)
        else:
            boundary = boundaries[source]
        summary = evaluate(expected, onsets, scores, boundary)
        if boundaries is None and summary["success_false_alarm_rate"] > .05:
            raise ValueError("validation false alarm budget exceeded")
        if summary.pop("events") != events[source]:
            raise ValueError(f"alert timing differs in {directory} for {source}")
        for key, value in summary.items():
            if isinstance(value, (int, float)):
                field = key if source == "model" else "clock_" + key
                np.testing.assert_allclose(metrics[field], value, rtol=1e-10, atol=1e-12,
                                           err_msg=f"{directory} {field}")
        result[source] = summary
    return result


def audit(root, manifest_path, labels_path, smoke):
    manifest, labels = read_jsonl(manifest_path), read_jsonl(labels_path)
    check_sources(manifest, labels, partial=smoke)
    if smoke:
        manifest = pilot_groups(manifest, labels)
    partitions = ["train", "val"] if smoke else ["train", "val", "test"]
    samples = {part: targets(manifest, labels, part) for part in partitions}
    counts = {}
    for part, (expected, onsets) in samples.items():
        resolved = sum(t is not None for t in onsets.values())
        observable = {episode for (episode, _), value in expected.items() if value}
        counts[part] = dict(episodes=len(onsets), windows=len(expected), positives=sum(expected.values()),
                            resolved=resolved, no_post_onset_clip=resolved - len(observable))
    report = dict(counts=counts, annotation_sha256=digest(labels_path),
                  manifest_sha256=digest(manifest_path), results={})
    plan = json.loads((root / "plan.json").read_text())
    if (plan["target"] != "monitor" or plan["monitor_smoke"] != smoke
            or plan["labels_sha256"] != report["annotation_sha256"]
            or plan["vjepa"]["sha256"] != report["manifest_sha256"]):
        raise ValueError("input differs from the frozen monitor plan")
    clock = clock_lookup(samples["train"][0])
    if not smoke:
        seal = json.loads((root / "frozen-selections.json").read_text())
    for encoder, model, weight in variants():
        name = f"{encoder}-{model}-{weight}"
        fit = root / name
        selection = fit / "selection.json"
        if not smoke and seal[name] != digest(selection):
            raise ValueError(f"unsealed selection for {name}")
        validation = audit_split(fit, *samples["val"], None, clock)
        boundaries = {key: row["threshold"] for key, row in validation.items()}
        selected = json.loads(selection.read_text())
        config = selected["config"]
        if (config["git_commit"] != plan["git"] or config["labels_sha256"] != plan["labels_sha256"]
                or config["manifest_hash"] != plan[encoder]["sha256"]
                or config["train_positives"] != counts["train"]["positives"]
                or config["train_negatives"] != counts["train"]["windows"] - counts["train"]["positives"]):
            raise ValueError(f"fit input identity or training label counts differ for {name}")
        if boundaries != selected["thresholds"]:
            raise ValueError(f"validation threshold differs for {name}")
        final = validation if smoke else audit_split(root / f"{name}-test", *samples["test"], boundaries, clock)
        if "clock" in report["results"] and report["results"]["clock"] != final["clock"]:
            raise ValueError("elapsed-time baseline differs between fits")
        report["results"][name] = final["model"]
        report["results"]["clock"] = final["clock"]
    if not report["results"]:
        raise ValueError("no fitted models found")
    return report


STYLES = [
    ("mlp", "Video MLP", "#007895"),
    ("rnn", "RNN", "#bb5909"),
    ("gru", "GRU", "#8649b3"),
    ("transformer", "Transformer", "#22834e"),
]


def cumulative(delays, end):
    """Empirical detection fraction. Misses remain in the denominator forever."""
    observed = sorted(d for d in delays if d is not None)
    times = [0., *observed, end]
    return times, np.r_[0, np.arange(1, len(observed)+1), len(observed)] / len(delays)


def save_figure(fig, output, name):
    import matplotlib.pyplot as plt
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_delays(report, output, strict):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    results = report["results"]
    key = "strict_delays" if strict else "delays"
    end = max(3., np.ceil(max((d for row in results.values() for d in row[key]
                               if d is not None), default=0)))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12, 5.6))
    fig.subplots_adjust(top=.74, bottom=.24, wspace=.1)
    title = ("How often is the first alert on time?" if strict else
             "How quickly do monitors flag a breakdown?")
    rule = ("Earlier alerts count as misses." if strict else
            "A positive prediction after onset counts even if the monitor fired earlier.")
    n = results["clock"]["failures"]
    fig.text(.125, .92, title, fontsize=18, weight="bold")
    fig.text(.125, .86, f"All {n} annotated test timeouts stay in the denominator. {rule}", fontsize=11)
    for auxiliary, ax in enumerate(axes):
        lines = [(f"vjepa-{model}-{auxiliary}", label, color, "-") for model, label, color in STYLES]
        lines += [("dino-mlp-0", "DINO baseline", "#252936", "--"),
                  ("clock", "Elapsed time", "#71777c", ":")]
        for name, label, color, style in lines:
            ax.step(*cumulative(results[name][key], end), where="post", label=label,
                    color=color, linestyle=style, lw=2)
        ax.set_title(("Classification alone", "With residual future prediction")[auxiliary],
                     loc="left", fontsize=13, weight="bold")
        ax.set(xlim=(0, end), ylim=(0, 1.02), xlabel="Seconds since Gemini onset")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Fraction detected by this delay")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6,
               frameon=False, bbox_to_anchor=(.52,.04))
    save_figure(fig, output, "first-alert" if strict else "detection-delay")


def plot_operating_points(report, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    results = report["results"]
    rows = [("dino-mlp-0", "DINO baseline", "#252936")]
    for model, label, color in STYLES:
        rows.extend([(f"vjepa-{model}-0", label, color),
                     (f"vjepa-{model}-1", label + " + residual", color)])
    rows.append(("clock", "Elapsed time", "#71777c"))
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12, 6.4))
    fig.subplots_adjust(left=.23, top=.78, wspace=.23)
    fig.text(.04, .93, "Coverage, delay and false alarms", fontsize=19, weight="bold")
    fig.text(.04, .875, "Each threshold limits alarms on successful validation rollouts to 5%. "
             "All values below use held-out test rollouts.", fontsize=11)
    alarm_limit = max(.1, np.ceil(10 * max(r["success_false_alarm_rate"] for r in results.values())) / 10)
    columns = [("coverage", "Detected after onset", 1),
               ("restricted_delay_3s", "Mean capped delay (s)", 3),
               ("success_false_alarm_rate", "Successful runs flagged", alarm_limit)]
    for ax, (key, title, limit) in zip(axes, columns):
        for index, (name, _, color) in enumerate(rows):
            value = results[name][key]
            ax.barh(index, value, color=color, height=.55)
            text = f"{value:.2f}" if limit == 3 else f"{value:.1%}"
            ax.text(value+.025*limit, index, text, va="center", fontsize=10)
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_xlim(0, 1.28*limit)
        ax.set_xticks(np.linspace(0, limit, 4 if limit == 3 else 5))
        if limit != 3:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[2].axvline(.05, color="#777", lw=1, ls=":", zorder=0)
    axes[0].set_yticks(range(len(rows)), [label for _, label, _ in rows])
    axes[0].invert_yaxis()
    fig.text(.04,.025,"Delay starts at Gemini onset. Misses and delays beyond three seconds "
             "both contribute three seconds. Dotted line shows the validation cap.", fontsize=11)
    save_figure(fig, output, "monitor-operating-points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report = audit(args.root, args.manifest, args.labels, args.smoke)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        for strict in (False, True):
            plot_delays(report, args.output, strict)
        plot_operating_points(report, args.output)
    (args.output / "analysis.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["counts"]))


if __name__ == "__main__":
    main()
