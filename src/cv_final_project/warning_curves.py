"""Validation first-alert credit at success false-alarm budgets."""

import argparse, csv, json, math
from collections import defaultdict, Counter
from pathlib import Path


ARMS = {"pooled": "Pooled MLP", "raw": "Raw tokens", "aux": "Raw + future loss"}
COLORS = {"pooled": "#7655a7", "raw": "#2364aa", "aux": "#008474"}
BUDGETS = (5, 10, 20, 30)
CATS = ("missed", "early", "timely", "late")


def threshold(peaks, allowed):
    if not 0 <= allowed <= len(peaks):
        raise ValueError("invalid count")
    return (
        0.0
        if allowed == len(peaks)
        else math.nextafter(sorted(peaks, reverse=True)[allowed], math.inf)
    )


def category(frame, onset):
    if frame is None:
        return "missed"
    if onset <= frame / 20:
        return "late"
    return "timely" if onset <= (frame + 64) / 20 else "early"


def sweep(arm, pred, hard, soft):
    from .raw_uncertainty import evaluate

    groups = defaultdict(list)
    for r in pred:
        groups[r["episode_id"]].append((int(r["cutoff_frame"]), float(r["score"])))
    if groups.keys() != hard.keys() or hard.keys() != soft.keys():
        raise ValueError("unmatched episodes")
    peaks = [max(p for _, p in groups[e]) for e, s in hard.items() if s is None]
    budgets = {len(peaks) * b // 100: b for b in BUDGETS}
    for k in range(len(peaks) + 1):
        t = threshold(peaks, k)
        stats = [evaluate(pred, a, t, False) for a in (hard, soft)]
        h, g = stats
        leads = []
        for e, s in hard.items():
            if s is None:
                continue
            f = min((f for f, p in groups[e] if p >= t), default=None)
            leads.append(
                dict(
                    arm=arm,
                    budget=budgets.get(k),
                    episode_id=e,
                    first_frame=f,
                    lead=None if f is None else s[0] - f / 20,
                    category=category(f, s[0]),
                )
            )
        counts = Counter(l["category"] for l in leads)
        if not math.isclose(counts["timely"] / len(leads), h["timely_credit"]):
            raise ValueError("credit mismatch")
        yield (
            dict(
                arm=arm,
                budget=budgets.get(k),
                allowed=k,
                threshold=t,
                false_alarms=h["false_alarms"],
                far=h["false_alarms"] / len(peaks),
                hard=h["timely_credit"],
                gaussian=g["timely_credit"],
                hard_ge08=h["timely_ge_08_credit"],
                gaussian_ge08=g["timely_ge_08_credit"],
                **{c: counts[c] for c in CATS},
            ),
            leads,
        )


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def render(rows, leads, out):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.23, top=0.72, wspace=0.14)
    fig.suptitle(
        "How many failures get a timely first warning?",
        fontsize=24,
        weight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.85,
        "Original moderate validation   /   101 failures, 44 successes   /   3.2 s horizon   /   Seed 2026",
        ha="center",
    )
    for ax, key, title in zip(
        axes,
        ["hard", "gaussian"],
        ["One onset timestamp", "Five annotations, Gaussian onset"],
    ):
        for arm, name in ARMS.items():
            r = [x for x in rows if x["arm"] == arm]
            ax.plot(
                [x["far"] for x in r],
                [x[key] for x in r],
                lw=2.4,
                color=COLORS[arm],
                label=name,
            )
            for x in r:
                if x["budget"]:
                    ax.scatter(
                        x["far"],
                        x[key],
                        color=COLORS[arm],
                        edgecolor="white",
                        s=85,
                        zorder=4,
                    )
        ax.set_title(title, pad=14)
        ax.set(
            xlim=(-0.015, 1.015),
            ylim=(0, None),
            xlabel="Successful rollouts with an alarm",
        )
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Mean timely warning credit")
    axes[0].set_ylim(0, max(max(x["hard"], x["gaussian"]) for x in rows) * 1.12)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.025,
        "Dots mark 5%, 10%, 20% and 30% budgets. Earlier alarms can lose credit by firing more than 3.2 s before onset.",
        ha="center",
        fontsize=12,
    )
    save(fig, "warning-curves")
    colors = {"early": "#d88a27", "timely": "#008474", "late": "#ae5261"}
    for budget in BUDGETS:
        fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.10, right=0.97, bottom=0.16, top=0.78, hspace=0.57)
        fig.suptitle(
            f"First warnings at a {budget}% false-alarm budget",
            fontsize=24,
            weight="bold",
            y=0.97,
        )
        fig.text(
            0.5,
            0.875,
            "Original moderate validation   /   101 failures   /   Single annotated onset   /   Seed 2026",
            ha="center",
        )
        for ax, (arm, name) in zip(axes, ARMS.items()):
            r = next(x for x in rows if x["arm"] == arm and x["budget"] == budget)
            ss = [x for x in leads if x["arm"] == arm and x["budget"] == budget]
            ax.axvspan(0, 3.2, color="#e0f2ee")
            ax.hist(
                [[x["lead"] for x in ss if x["category"] == c] for c in colors],
                bins=np.arange(-27.2, 27.3, 0.8),
                color=list(colors.values()),
                stacked=True,
            )
            ax.set_title(
                f"{name}     No alarm  {r['missed']}     Late  {r['late']}     Timely  {r['timely']}     Too early  {r['early']}",
                loc="left",
                fontsize=15,
            )
            ax.grid(axis="y", alpha=0.18)
        vals = [
            x["lead"] for x in leads if x["budget"] == budget and x["lead"] is not None
        ]
        axes[-1].set_xlim(min(-4, min(vals) - 1), max(6, max(vals) + 1))
        axes[-1].set_xlabel("Seconds before annotated onset   (negative means late)")
        axes[1].set_ylabel("Failed rollouts")
        fig.text(
            0.5,
            0.025,
            "Green marks a first alarm within 3.2 s before onset. Rollouts without alarms are counted above each histogram.",
            ha="center",
            fontsize=12,
        )
        save(fig, f"warning-leads-{budget}")


def run(root, manifest, labels, five, out):
    def indexed(p):
        a = list(map(json.loads, p.read_text().splitlines()))
        d = {r["episode_id"]: r for r in a}
        if len(a) != len(d):
            raise ValueError("duplicate episode")
        return d

    m, l, v = map(indexed, [manifest, labels, five])
    hard, soft, keys = {}, {}, set()
    for e, r in m.items():
        if r["split"] not in ("val", "validation"):
            continue
        if r["first_success_frame"] is not None:
            hard[e] = soft[e] = None
        else:
            if l[e]["onset"] is None:
                continue
            if (
                any(x[e]["video_sha256"] != r["video_sha256"] for x in [l, v])
                or len(v[e]["seconds"]) != 5
            ):
                raise ValueError("annotation mismatch")
            hard[e] = [l[e]["onset"]]
            soft[e] = v[e]["seconds"]
        keys.update((e, f) for f in range(15, r["frames"] - 1, 16))
    if len(hard) != 145 or sum(s is None for s in hard.values()) != 44:
        raise ValueError("wrong cohort")
    rows = []
    leads = []
    for arm in ARMS:
        with (root / arm / "predictions.csv").open() as f:
            pred = list(csv.DictReader(f))
        if (
            len(pred) != len(keys)
            or {(r["episode_id"], int(r["cutoff_frame"])) for r in pred} != keys
        ):
            raise ValueError("wrong active support")
        for r, ls in sweep(arm, pred, hard, soft):
            rows.append(r)
            if r["budget"]:
                leads.extend(ls)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "sweep.csv", rows)
    write(out / "operating-points.csv", [r for r in rows if r["budget"]])
    write(out / "leads.csv", leads)
    render(rows, leads, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "labels", "five", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
