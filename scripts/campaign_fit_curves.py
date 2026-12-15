"""Audit the bounded 33 training histories and plot like-for-like diagnostics."""

import argparse, csv, json, math
from pathlib import Path

METRICS = ["preonset_ap", "preonset_bce", "ap", "bce"]
KEYS = [p + "_" + k for k in METRICS for p in ("train", "val")]
SCENES = {"6bf2ad09": 140, "d94ca0ca": 190, "aa391b59": 280}
GROUPS = [
    "Pooled · scene count",
    "Pooled · training horizon",
    "Raw tokens",
    "Raw tokens + future loss",
    "Smaller heads",
]


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def collect(root, provisional):
    result = []
    for glob in (
        "production/*/metrics.jsonl",
        "followups/*/*/metrics.jsonl",
        "horizons/*/*/metrics.jsonl",
    ):
        for path in root.glob(glob):
            d = path.parent
            c = read(d / "config.json")
            arm = c["arm"]
            tag = d.parent.name
            rows = list(map(json.loads, path.read_text().splitlines()))
            if [r["epoch"] for r in rows] != list(range(1, len(rows) + 1)):
                raise ValueError(path)
            best = max(rows, key=lambda r: r["val_preonset_ap"])
            done = (d / "selection.json").exists()
            if done:
                selection = read(d / "selection.json")
                if (
                    selection["epoch"] != best["epoch"]
                    or selection["score"] != best["val_preonset_ap"]
                ):
                    raise ValueError(path)
            elif not provisional:
                raise ValueError(f"unfinished {path}")
            n = SCENES[c["manifest_sha256"][:8]]
            h = c["horizon_frames"] / 20
            group = (
                4
                if tag in ("narrow", "shallow")
                else (0 if h == 3.2 else 1)
                if arm == "pooled"
                else 2
                if arm == "raw"
                else 3
            )
            device = c["hardware"].split()[-1]
            extra = (
                f" · λ={c['coefficient']:g}"
                if arm == "aux"
                else f" · {device}"
                if arm == "raw"
                else ""
            )
            if group == 4:
                extra = " · " + tag
            title = (
                f"{n} scenes · {h:g} s · {c['seed']}"
                + extra
                + ("" if done else " · live")
            )
            summary = dict(
                group=GROUPS[group],
                run=str(d.relative_to(root)),
                title=title,
                seed=c["seed"],
                scenes=n,
                horizon=h,
                device=device,
                complete=done,
                selected=best["epoch"],
                epochs=len(rows),
                parameters=c["parameters"],
                wandb=read(d / "wandb.json")["url"],
            )
            for k in KEYS:
                summary[k] = best[k]
                summary["last_" + k] = rows[-1][k]
            summary["ap_gap"] = best["train_preonset_ap"] - best["val_preonset_ap"]
            summary["bce_gap"] = best["val_preonset_bce"] - best["train_preonset_bce"]
            result.append((group, summary, rows))
    if len(result) != 33 or len({r["wandb"] for _, r, _ in result}) != 33:
        raise ValueError("expected 33 distinct runs")
    return sorted(
        result, key=lambda x: (x[0], x[1]["scenes"], x[1]["horizon"], x[1]["title"])
    )


def verify_wandb(items, out, provisional):
    import wandb

    api = wandb.Api(timeout=60)
    checked = []
    for _, s, rows in items:
        if not s["complete"] and provisional:
            continue
        run = api.run(
            "cv-final-project/libero-forecasting/" + s["wandb"].split("/")[-1]
        )
        if run.state != "finished":
            raise ValueError((s["run"], run.state))
        # The initialization probe can appear as an all-null row.
        history = [
            row for row in run.scan_history(keys=["epoch", *KEYS], page_size=100)
            if any(row.get(k) is not None for k in ["epoch", *KEYS])
        ]
        if len(history) != len(rows):
            raise ValueError((s["run"], len(history), len(rows)))
        for a, b in zip(history, rows):
            for k in ["epoch", *KEYS]:
                if not math.isclose(a[k], b[k], rel_tol=1e-6, abs_tol=1e-7):
                    raise ValueError((s["run"], k))
        checked.append(
            dict(run=s["run"], url=s["wandb"], state=run.state, epochs=len(rows))
        )
        write(out / "wandb-audit.csv", checked)
        print("verified", s["run"], flush=True)


def plots(items, out):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D

    colors = ["#1563a4", "#ce5725"]
    legend = [
        Line2D([], [], color=c, label=k, lw=2)
        for c, k in zip(colors, ["Train", "Validation"])
    ]
    legend.append(
        Line2D(
            [], [], color="#64748b", ls=":", label="First peak validation pre-onset AP"
        )
    )
    with PdfPages(out / "all-fit-curves.pdf") as pdf:
        for g, name in enumerate(GROUPS):
            group = [x for x in items if x[0] == g]
            for offset in range(0, len(group), 3):
                part = group[offset : offset + 3]
                fig, axes = plt.subplots(
                    len(part), 4, figsize=(16, 3.1 * len(part) + 1.65), squeeze=False
                )
                fig.subplots_adjust(
                    left=0.06,
                    right=0.98,
                    bottom=0.09,
                    top=1 - 0.95 / fig.get_figheight(),
                    wspace=0.23,
                    hspace=0.45,
                )
                fig.suptitle(
                    name, fontsize=20, weight="bold", x=0.06, ha="left", y=0.975
                )
                fig.legend(
                    handles=legend,
                    loc="upper right",
                    ncol=3,
                    frameon=False,
                    bbox_to_anchor=(0.98, 0.98),
                )
                for i, (_, s, rows) in enumerate(part):
                    for j, (k, label) in enumerate(
                        zip(
                            METRICS,
                            [
                                "Pre-onset AP",
                                "Pre-onset BCE",
                                "Overall AP",
                                "Overall BCE",
                            ],
                        )
                    ):
                        ax = axes[i, j]
                        ax.axvline(s["selected"], ls=":", color="#64748b")
                        for p, c in zip(["train", "val"], colors):
                            values = [r[p + "_" + k] for r in rows]
                            ax.plot(range(1, len(rows) + 1), values, color=c, lw=2)
                            ax.scatter(
                                [s["selected"]],
                                [values[s["selected"] - 1]],
                                color=c,
                                s=24,
                                zorder=3,
                            )
                        ax.set_title(
                            label if j else s["title"] + "\n" + label,
                            fontsize=11,
                            loc="left",
                        )
                        ax.set_ylim(bottom=0, top=1.03 if k.endswith("ap") else None)
                        ax.spines[["top", "right"]].set_visible(False)
                        ax.grid(alpha=0.15)
                        if i == len(part) - 1:
                            ax.set_xlabel("Epoch")
                pdf.savefig(fig)
                fig.savefig(out / f"curves-{g + 1}-{offset // 3 + 1}.png", dpi=150)
                plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(15, 14), sharey=True)
    fig.subplots_adjust(left=0.27, right=0.97, bottom=0.065, top=0.91, wspace=0.13)
    fig.suptitle(
        "Training and validation at each selected checkpoint",
        fontsize=21,
        weight="bold",
        y=0.98,
    )
    fig.legend(
        handles=legend[:2],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        frameon=False,
    )
    labels = []
    for i, (_, s, _) in enumerate(items):
        labels.append(s["run"] + ("" if s["complete"] else "  *"))
        for ax, k in zip(axes, METRICS[:2]):
            values = [s[p + "_" + k] for p in ("train", "val")]
            ax.plot(values, [i, i], color="#bcc6d0", lw=2)
            ax.scatter(values, [i, i], color=colors, s=42, zorder=3)
    axes[0].set_yticks(range(len(items)), labels)
    axes[0].invert_yaxis()
    for ax, title in zip(
        axes, ["Pre-onset average precision", "Pre-onset binary cross-entropy"]
    ):
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.27,
        0.02,
        "Compare train and validation within each row. Horizons change the target. An asterisk marks an unfinished fit.",
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / f"selected-gaps.{ext}", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--provisional", action="store_true")
    p.add_argument("--verify-wandb", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    items = collect(a.root, a.provisional)
    write(a.out / "selected.csv", [s for _, s, _ in items])
    if a.verify_wandb:
        verify_wandb(items, a.out, a.provisional)
    else:
        plots(items, a.out)
