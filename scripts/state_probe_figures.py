"""Verify state-probe alignment and render validation errors and world coordinates."""

import argparse, csv, json
from pathlib import Path
import numpy as np

FIELDS = "bx by bz gx gy gz drawer".split()
OBJECTS = ["Bowl", "Gripper", "Drawer"]
METHODS = ["copy", "forecast", "direct", "oracle"]
LABELS = [
    "Current\nfeatures",
    "Predicted\nfeatures",
    "Direct\nregression",
    "Future\nfeatures",
]
COLORS = {
    "pooled": "#2166a5",
    "grid": "#008474",
    "copy": "#858f9a",
    "forecast": "#2166a5",
    "direct": "#c55c29",
    "oracle": "#008474",
    "truth": "#182c42",
}


def load(path):
    groups = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            k = (r["episode_id"], int(r["cutoff_frame"]))
            if int(r["target_frame"]) != k[1] + 64 or int(r["scene_id"]) != int(
                k[0].split("/")[1].split("-")[1]
            ):
                raise ValueError(k)
            pair = (r["features"], r["method"])
            d = groups.setdefault(k, {})
            if pair in d:
                raise ValueError("duplicate prediction")
            d[pair] = [float(r[key]) for key in FIELDS]
    keys = sorted(groups)
    names = set(groups[keys[0]])
    if any(set(r) != names for r in groups.values()):
        raise ValueError("unmatched supports")
    values = {n: np.array([groups[k][n] for k in keys]) for n in names}
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ValueError("nonfinite state")
    return keys, values


def alignment(root, keys, values):
    truth = {}
    success = []
    for scene in range(140, 170):
        for attempt in range(5):
            d = root / f"scene-{scene:04d}" / f"attempt-{attempt}"
            r = json.loads((d / "receipt.json").read_text())
            e = r["episode_id"]
            if r["split"] != "val" or r["scene_id"] != scene or r["fps"] != 20:
                raise ValueError(e)
            if r["first_success_frame"] is not None:
                success.append(e)
            with np.load(d / "observables.npz") as z:
                state = 100 * np.column_stack(
                    [z["bowl_pos"], z["gripper_pos"], z["drawer_qpos"]]
                )
            if state.shape != (r["frames"], 7):
                raise ValueError(e)
            for f in range(15, len(state) - 64, 16):
                truth[e, f] = (state[f], state[f + 64])
    if sorted(truth) != keys or len(keys) != 3471:
        raise ValueError("unexpected support")
    expected = np.array([truth[k] for k in keys])
    for i, name in enumerate(["current_truth", "truth"]):
        np.testing.assert_allclose(
            values["control", name], expected[:, i], rtol=1e-6, atol=1e-5
        )
    return success


def errors(a, b):
    diff = a - b
    return np.column_stack(
        [
            np.linalg.norm(diff[:, :3], axis=1),
            np.linalg.norm(diff[:, 3:6], axis=1),
            abs(diff[:, 6]),
        ]
    )


def summarize(values):
    future = values["control", "truth"]
    now = values["control", "current_truth"]
    moving = errors(future, now) >= 2
    rows = []
    for (feature, method), v in sorted(values.items()):
        if method in ("truth", "current_truth"):
            continue
        loss = errors(v, now if method == "current" else future)
        for scope, mask in [("all", np.ones_like(moving)), ("moving", moving)]:
            for j, obj in enumerate(OBJECTS):
                data = loss[mask[:, j], j]
                rows.append(
                    dict(
                        features=feature,
                        method=method,
                        scope=scope,
                        object=obj,
                        n=len(data),
                        mean_cm=float(data.mean()),
                    )
                )
    return rows


def save(fig, out, name):
    import matplotlib.pyplot as plt

    for ext in ["png", "pdf"]:
        fig.savefig(out / f"{name}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def trends(rows, out, weight):
    import matplotlib.pyplot as plt

    for scope in ["all", "moving"]:
        fig, axes = plt.subplots(1, 3, figsize=(16, 7.6))
        fig.subplots_adjust(left=0.075, right=0.975, top=0.69, bottom=0.21, wspace=0.28)
        fig.text(
            0.05,
            0.90,
            "How accurately can we predict physical state 3.2 seconds ahead?",
            fontsize=26,
            weight="bold",
            color=COLORS["truth"],
        )
        note = (
            "All eligible windows"
            if scope == "all"
            else "Only windows where the indicated object moved at least 2 cm"
        )
        fig.text(
            0.05,
            0.81,
            f"VALIDATION     {note}   ·   150 rollouts   ·   λ = {weight:g}",
            fontsize=18,
            color="#536577",
        )
        for ax, obj in zip(axes, OBJECTS):
            for feature, label in [
                ("pooled", "Pooled features"),
                ("grid", "Spatial features"),
            ]:
                selected = [
                    next(
                        r
                        for r in rows
                        if (r["scope"], r["object"], r["features"], r["method"])
                        == (scope, obj, feature, m)
                    )
                    for m in METHODS
                ]
                ys = [r["mean_cm"] for r in selected]
                ax.plot(
                    range(4), ys, "o-", lw=3, ms=9, color=COLORS[feature], label=label
                )
            ax.set_title(f"{obj}   ·   n = {selected[0]['n']:,}", fontsize=20, pad=15)
            ax.set_xticks(range(4), LABELS, fontsize=14)
            ax.set_ylim(bottom=0)
            ax.margins(x=0.15)
            ax.tick_params(axis="y", labelsize=16)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Mean error (cm)   ↓", fontsize=18)
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.063),
            ncol=2,
            frameon=False,
            fontsize=17,
        )
        fig.text(
            0.5,
            0.028,
            "Current and predicted features use the same state decoder. Future features use the actual future clip as an oracle.",
            ha="center",
            fontsize=15,
            color="#536577",
        )
        save(fig, out, "state-errors-" + scope)


def trajectory(keys, values, success, out, weight):
    import matplotlib.pyplot as plt

    episodes = np.array([k[0] for k in keys])
    displacement = errors(
        values["control", "truth"], values["control", "current_truth"]
    )
    candidates = sorted((float(displacement[episodes == e].sum()), e) for e in success)
    episode = candidates[len(candidates) // 2][1]
    mask = episodes == episode
    t = np.array([(f + 64) / 20 for _, f in keys])[mask]
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    fig.subplots_adjust(
        left=0.09, right=0.97, bottom=0.14, top=0.80, wspace=0.25, hspace=0.2
    )
    fig.text(
        0.055,
        0.92,
        "Predicted and observed world coordinates",
        fontsize=27,
        weight="bold",
        color=COLORS["truth"],
    )
    fig.text(
        0.055,
        0.86,
        f"VALIDATION     {episode}   ·   Spatial features   ·   3.2 s forecast   ·   λ = {weight:g}",
        fontsize=17,
        color="#536577",
    )
    for j in range(7):
        ax = axes[j % 3, j // 3] if j < 6 else axes[1, 2]
        for m, label in [
            ("copy", "Current"),
            ("forecast", "Forecast"),
            ("direct", "Direct"),
            ("oracle", "Future clip"),
            ("truth", "Ground truth"),
        ]:
            v = values["control" if m == "truth" else "grid", m][mask, j]
            ax.plot(
                t,
                v,
                "o-" if m == "truth" else "-",
                color=COLORS[m],
                lw=2.5 if m == "truth" else 1.7,
                ms=3,
                label=label,
            )
        ax.set_ylabel(("XYZ"[j % 3] if j < 6 else "Joint") + " (cm)", fontsize=13)
        ax.grid(alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    for i, obj in enumerate(OBJECTS):
        axes[0, i].set_title(obj, fontsize=18)
    axes[0, 2].axis("off")
    axes[2, 2].axis("off")
    axes[1, 2].tick_params(labelbottom=True)
    axes[1, 2].legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        frameon=False,
        fontsize=14,
    )
    fig.text(0.36, 0.075, "Target time in rollout (s)", ha="center", fontsize=15)
    fig.text(
        0.5,
        0.025,
        "Illustrative successful rollout selected by median total displacement across forecast windows. Lines connect sampled predictions.",
        ha="center",
        fontsize=13,
    )
    save(fig, out, "world-trajectory")
    return episode


def verify(keys, values, rows, source):
    import hashlib

    report = json.loads(source.with_name("results.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["predictions_sha256"]:
        raise ValueError("prediction digest")
    for r in rows:
        if r["scope"] == "moving" and r["method"] == "current":
            continue
        ref = report["metrics"][r["features"] + "/" + r["method"]]
        k = {"Bowl": "bowl", "Gripper": "grip", "Drawer": "drawer"}[r["object"]]
        if r["scope"] == "moving":
            k += "_moving"
        np.testing.assert_allclose(r["mean_cm"], ref[k])
        assert r["n"] == ref["pairs" if r["scope"] == "all" else k + "_n"]
    scenes = np.array([int(e.split("/")[1].split("-")[1]) - 140 for e, _ in keys])
    counts = np.array(
        [
            np.bincount(x, minlength=30)
            for x in np.random.default_rng(20261209).integers(30, size=(2000, 30))
        ]
    )
    y = values["control", "truth"]
    for feature in ["pooled", "grid"]:
        np.testing.assert_array_equal(
            values[feature, "current"], values[feature, "copy"]
        )
        for method in ["copy", "direct"]:
            delta = (
                errors(values[feature, "forecast"], y)
                - errors(values[feature, method], y)
            ).mean(1)
            draws = (counts @ np.bincount(scenes, weights=delta)) / (
                counts @ np.bincount(scenes)
            )
            np.testing.assert_allclose(
                [delta.mean(), *np.quantile(draws, [0.025, 0.975])],
                report["contrasts"][feature + "/" + method],
                atol=1e-10,
            )
    for name, t in report["tuning"].items():
        best = min(t["internal_cm"], key=lambda x: (t["internal_cm"][x], -float(x)))
        if float(best) != t["alpha"]:
            raise ValueError(name)
    print("Verified means, counts, selected penalties and paired intervals")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("predictions", "root", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--weight", type=float, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    keys, values = load(a.predictions)
    success = alignment(a.root, keys, values)
    rows = summarize(values)
    verify(keys, values, rows, a.predictions)
    with (a.output / "independent.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    trends(rows, a.output, a.weight)
    print(trajectory(keys, values, success, a.output, a.weight))
