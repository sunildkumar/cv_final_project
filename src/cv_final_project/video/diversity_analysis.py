"""Descriptive analysis of matched pi0 rollouts after the collection audit."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

BOUNDS = ("original", "moderate", "aggressive")
ARMS = ("0.5", "1", "1.5", "2", "1 independent")
MODES = ("Success", "Inside at cap", "Entered then left", "Lift without entry", "No 4 cm lift or entry")


def classify(success, inside, height):
    """Mutually exclusive observed events. These are not causal failure labels."""
    if success:
        return MODES[0]
    if inside[-1]:
        return MODES[1]
    if np.any(inside):
        return MODES[2]
    if np.max(height) - height[0] >= .04:
        return MODES[3]
    return MODES[4]


def matched(attempts):
    """Identify paired arms by seed, check draws, compare identical time support."""
    counts = Counter(row["seed"] for row in attempts)
    if sorted(counts.values()) != [1, 4]:
        raise ValueError("expected four paired draws and one independent replicate")
    arms = {}
    for row in attempts:
        arm = f'{row["sampling_scale"]:g}'
        if counts[row["seed"]] == 1:
            if arm != "1":
                raise ValueError("independent replicate must use scale 1")
            arm = "1 independent"
        arms[arm] = row
    if set(arms) != set(ARMS):
        raise ValueError("incomplete scale sweep")
    draws = [arms[a]["sampling_noise_sha256"] for a in ARMS[:-1]]
    longest = max(draws, key=len)
    independent = arms[ARMS[-1]]["sampling_noise_sha256"]
    if (any(not d or d != longest[:len(d)] for d in draws)
            or not independent or independent[0] == longest[0]):
        raise ValueError("unexpected draw pairing")
    controls = np.stack([arms[a]["actions"][:64, :6] for a in ARMS[:-1]])
    variance = float(np.var(controls, axis=0).mean())
    ref = arms["1"]
    for arm, row in arms.items():
        delta = row["actions"][:64, :6] - ref["actions"][:64, :6]
        if delta.shape != (64, 6):
            raise ValueError("need 64 common control steps")
        row.update(arm=arm, paired_variance=variance, rms=float(np.sqrt(np.mean(delta**2))),
                   flip=row["ever_success"] != ref["ever_success"])
    return arms


def summarize(rows):
    wins = [r["steps"] / r["fps"] for r in rows if r["ever_success"]]
    scenes = defaultdict(set)
    for r in rows:
        scenes[r["scene_id"]].add(r["ever_success"])
    return dict(n=len(rows), wins=len(wins), scenes=len(scenes),
                mixed=sum(len(s) == 2 for s in scenes.values()),
                completion_quartiles_s=np.percentile(wins, [25, 50, 75]).tolist() if wins else None,
                flips=sum(r["flip"] for r in rows),
                mean_action_rms=float(np.mean([r["rms"] for r in rows])),
                modes=dict(Counter(r["mode"] for r in rows)))


def clock(rows):
    # Among ongoing episodes, what fraction will eventually time out?
    # Descriptive only. Never fit or evaluate a predictor on these frequencies.
    points = []
    for frame in range(15, max(r["steps"] for r in rows), 16):
        active = [r for r in rows if r["steps"] > frame]
        points.append(dict(seconds=frame / 20, active=len(active),
                           timeout_fraction=sum(not r["ever_success"] for r in active) / len(active)))
    return points


def load(root):
    scenes = defaultdict(list)
    for path in sorted(root.glob("scene-*/attempt-*/receipt.json")):
        row = json.loads(path.read_text())
        if row["fps"] != 20 or row["bounds"] not in BOUNDS:
            raise ValueError(f"unexpected receipt {path}")
        with np.load(path.with_name("trajectory.npz")) as trajectory:
            actions = trajectory["actions"]
            if not np.array_equal(actions, trajectory["proposed_actions"]):
                raise ValueError(f"motor intervention at {path}")
        with np.load(path.with_name("observables.npz")) as obs:
            mode = classify(row["ever_success"], obs["bowl_in_drawer"], obs["bowl_pos"][:, 2])
        row.update(actions=actions, mode=mode, video=path.with_name("episode.mp4"))
        scenes[row["scene_id"]].append(row)
    return [r for attempts in scenes.values() for r in matched(attempts).values()]


def sheet(row, out):
    import av
    from PIL import Image

    indices = np.linspace(0, row["steps"], 6).round().astype(int).tolist()
    canvas = Image.new("RGB", (256 * 6, 256))
    found = 0
    with av.open(str(row["video"])) as video:
        for index, frame in enumerate(video.decode(video=0)):
            if index in indices:
                canvas.paste(frame.to_image().resize((256, 256)), (256 * found, 0))
                found += 1
    if found != 6:
        raise ValueError("incomplete video")
    canvas.save(out)
    return dict(video=str(row["video"]), seconds=[i / 20 for i in indices], arm=row["arm"])


def plots(summary, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    x = np.arange(len(ARMS))
    for bounds, color in zip(BOUNDS, ("#137d75", "#5354a1", "#c05a28")):
        group = summary["bounds"][bounds]
        arms = [group["arms"][a] for a in ARMS]
        label = f'{bounds.capitalize()} ({group["mixed"]}/{group["scenes"]} mixed)'
        for ax, values in zip(axes, ([a["wins"]/a["n"] for a in arms],
                                     [a["mean_action_rms"] for a in arms])):
            ax.plot(x[:-1], values[:-1], "o-", color=color, label=label)
            ax.plot(x[-1], values[-1], "D", color=color)
        axes[2].step([p["seconds"] for p in group["clock"]],
                     [p["timeout_fraction"] for p in group["clock"]], where="post", color=color)
    for ax in axes[:2]:
        ax.set_xticks(x, [".5", "1", "1.5", "2", "1*"])
        ax.set_xlabel("Flow scale  (* independent seed)")
    for ax in (axes[0], axes[2]):
        ax.set_ylim(-.03, 1.03)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_title("Simulator success")
    axes[1].set_title("Action RMS difference from scale 1")
    axes[2].set_title("Timeout fraction among active runs")
    axes[2].set_xlabel("Elapsed seconds")
    axes[0].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.2))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"diversity.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sheets-only", action="store_true")
    args = parser.parse_args()
    rows = load(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = dict(overall=summarize(rows), bounds={}, examples={})
    for bounds in BOUNDS:
        subset = [r for r in rows if r["bounds"] == bounds]
        if len(subset) != 100:
            raise ValueError(f"expected 100 attempts for {bounds}")
        group = summarize(subset)
        group["mean_paired_action_variance"] = float(np.mean([r["paired_variance"] for r in subset]))
        group["clock"] = clock(subset)
        group["arms"] = {a: summarize([r for r in subset if r["arm"] == a]) for a in ARMS}
        summary["bounds"][bounds] = group
        for i, mode in enumerate(MODES):
            example = next((r for r in subset if r["mode"] == mode), None)
            if example:
                name = f"{bounds}-{i}.png"
                summary["examples"][name] = dict(mode=mode, **sheet(example, args.output / name))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    if not args.sheets_only:
        plots(summary, args.output)


if __name__ == "__main__":
    main()
