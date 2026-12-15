"""Held-out horizon curves and paired scene bootstrap contrasts."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

HORIZONS = (0, 16, 32, 48, 64, 96)
HEADS = ("mlp", "rnn", "gru", "transformer")
CONTROLS = ("clock", "reset-mlp-0", "dino-mlp-0")


def contrasts(h):
    yield "dino-mlp-0", "clock"
    yield "vjepa-mlp-0", "dino-mlp-0"
    for head in HEADS:
        model = f"vjepa-{head}"
        if head != "mlp":
            yield model+"-0", "vjepa-mlp-0"
            if h:
                yield model+"-1", "vjepa-mlp-1"
        if h:
            yield model+"-1", model+"-0"


def bootstrap_ap(y, scores, scene_index, weights):
    """Threshold-grouped AP with integer scene multiplicities. First row is observed."""
    order = np.argsort(-scores)
    y = y[order]
    scene_index = scene_index[order]
    starts = np.r_[0, 1+np.flatnonzero(np.diff(scores[order]))]
    result = []
    for start in range(0, len(weights), 64):
        w = weights[start:start+64, scene_index]
        n = np.add.reduceat(w, starts, axis=1).cumsum(axis=1)
        pos = np.add.reduceat(w*y, starts, axis=1)
        precision = np.divide(pos.cumsum(axis=1), n, out=np.zeros_like(n, float), where=n > 0)
        total = pos.sum(axis=1)
        result.append(np.divide((precision*pos).sum(axis=1), total,
                                out=np.full(len(total), np.nan), where=total > 0))
    return np.concatenate(result)


def interval(x):
    finite = x[np.isfinite(x)]
    if not np.isfinite(x[0]) or len(finite) < 2:
        raise ValueError("undefined AP")
    return dict(value=float(x[0]), interval=np.percentile(finite[1:], [2.5, 97.5]).tolist(),
                valid_draws=len(finite)-1)


def read(root, h, annotations):
    path = root / f"h{h}"
    keys, y, before, scenes = None, None, None, None
    scores, published = {}, {}
    names = [*CONTROLS[1:], *(f"vjepa-{head}-{w}" for head in HEADS for w in range(2 if h else 1))]
    for name in names:
        folder = path / f"{name}-test"
        metrics = json.loads((folder / "metrics.json").read_text())
        with (folder / "predictions.csv").open() as stream:
            rows = sorted(csv.DictReader(stream), key=lambda r: (r["episode_id"], int(r["cutoff_frame"])))
        ids = [(r["episode_id"], int(r["cutoff_frame"])) for r in rows]
        labels = np.array([int(r["label"]) for r in rows])
        clocks = np.array([float(r["clock_score"]) for r in rows])
        if keys is None:
            keys = ids
            if len(set(keys)) != len(keys):
                raise ValueError("duplicate windows")
            scenes = np.array([episode.rsplit("/", 1)[0] for episode, _ in keys])
            before = np.array([episode not in annotations or t < annotations[episode] for episode, t in keys])
            y = np.array([int(episode in annotations and t+h >= annotations[episode]) for episode, t in keys])
            scores["clock"] = clocks
            published["clock"] = (metrics["clock_ap"], metrics.get("clock_preonset_ap"))
        if ids != keys or not np.array_equal(y, labels) or not np.array_equal(clocks, scores["clock"]):
            raise ValueError(f"unaligned scores at {folder}")
        scores[name] = np.array([float(r["score"]) for r in rows])
        if not np.isfinite(scores[name]).all() or not np.isfinite(clocks).all():
            raise ValueError("nonfinite score")
        published[name] = (metrics["ap"], metrics.get("preonset_ap"))
    return scenes, y, before, scores, published


def analyze(root, labels, horizons=HORIZONS, draws=2000):
    annotations = {}
    for row in map(json.loads, labels.read_text().splitlines()):
        if row["onset"] is not None:
            annotations[row["episode_id"]] = Decimal(str(row["onset"])) * 20
    result = {}
    reference = None
    for h in horizons:
        scenes, y, before, scores, published = read(root, h, annotations)
        unique, indices = np.unique(scenes, return_inverse=True)
        n = len(unique)
        if reference is None:
            reference = unique
        np.testing.assert_array_equal(reference, unique)
        weights = np.vstack((np.ones(n, int), np.random.default_rng(2026).multinomial(n, [1/n]*n, draws)))
        validation = {k: json.loads((root / f"h{h}" / k / "metrics.json").read_text())["ap"]
                      for k in scores if k != "clock"}
        winner = max(validation, key=validation.get)
        # Float32 sigmoid can round one repeated logit differently at SIMD tails.
        # Keep published scores primary and measure the effect of exact scene ties.
        reset = scores["reset-mlp-0"]
        first = {}
        tied = np.array([first.setdefault(k, s) for k, s in zip(indices, reset)])
        result[h] = {}
        for i, (scope, mask) in enumerate((("overall", np.ones(len(y), bool)), ("pre", before))):
            if scope == "pre" and not h:
                if y[mask].any():
                    raise ValueError("unexpected pre-onset positive at zero horizon")
                continue
            estimates = {k: bootstrap_ap(y[mask], p[mask], indices[mask], weights) for k, p in scores.items()}
            for k, values in estimates.items():
                np.testing.assert_allclose(values[0], published[k][i], atol=1e-8)
            tied_ap = bootstrap_ap(y[mask], tied[mask], indices[mask], weights[:1])[0]
            result[h][scope] = dict(reset_exact_scene_ties_ap=float(tied_ap),
                reset_max_difference=float(np.abs(tied-reset).max()), winner=winner, validation_ap=validation[winner], windows=int(mask.sum()), positives=int(y[mask].sum()),
                prevalence=float(y[mask].mean()), scenes=n,
                ap={k: interval(v) for k, v in estimates.items()},
                selected_minus={k: interval(estimates[winner]-estimates[k]) for k in CONTROLS},
                differences={f"{a} vs {b}": interval(estimates[a]-estimates[b]) for a,b in contrasts(h)})
    return result


def plot(result, output, auxiliary):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=.08, right=.97, bottom=.24, top=.88, wspace=.13)
    series = [("prevalence", "Positive share", "#969696", ":"),
              ("clock", "Clock", "#24262a", "--"), ("reset-mlp-0", "Reset", "#b57217", "--"),
              ("dino-mlp-0", "Latest image", "#7857a6", "-")]
    for head, color in zip(HEADS, ("#00867d", "#4179bc", "#cf3752", "#8a683e")):
        series.append((f"vjepa-{head}-{int(auxiliary)}", head.upper() if head != "transformer" else "Transformer",
                       color, "-"))
    for ax, scope, title in zip(axes, ("overall", "pre"), ("All eligible observations", "Before onset, plus successes")):
        hs = sorted(h for h in result if scope in result[h] and (h or not auxiliary))
        for name, label, color, style in series:
            rows = [result[h][scope] for h in hs]
            values = [r[name] if name == "prevalence" else r["ap"][name]["value"] for r in rows]
            ax.plot(np.array(hs)/20, values, marker="o", ms=4, color=color, ls=style, label=label, lw=2)
        ax.set(title=title, xlabel="Forecast horizon (seconds)", xlim=(-.15, 4.95), ylim=(0, 1.02),
               xticks=np.array(HORIZONS)/20)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Average precision")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{'auxiliary' if auxiliary else 'classification'}.{suffix}", dpi=180)
    plt.close(fig)


def plot_effects(result, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey="col")
    fig.subplots_adjust(left=.11, right=.97, top=.93, bottom=.17, wspace=.2, hspace=.17)
    handles = {}
    for column, scope in enumerate(("overall", "pre")):
        axes[0, column].set_title(("All eligible observations", "Before onset, plus successes")[column])
        for row, ax in enumerate(axes[:, column]):
            ax.axhline(0, color="#555", lw=1, ls=":")
            for i, (head, color) in enumerate(zip(HEADS, ("#00867d", "#4179bc", "#cf3752", "#8a683e"))):
                if not row and head == "mlp":
                    continue
                pair = (f"vjepa-{head}-1 vs vjepa-{head}-0" if row
                        else f"vjepa-{head}-0 vs vjepa-mlp-0")
                hs = sorted(h for h in result if scope in result[h] and (h or not row))
                effects = [result[h][scope]["differences"][pair] for h in hs]
                x = np.asarray(hs)/20 + (i-1.5)*.08
                y = np.array([e["value"] for e in effects])*100
                label = head.upper() if head != "transformer" else "Transformer"
                line, = ax.plot(x, y, color=color, marker="o", lw=1.5, ms=4)
                handles[label] = line
                for t, effect in zip(x, effects):
                    ax.vlines(t, *np.multiply(effect["interval"], 100), color=color, lw=1.2)
            ax.set(xticks=np.array(HORIZONS)/20, xlim=(-.3, 5.1))
            ax.spines[["top", "right"]].set_visible(False)
        axes[1, column].set_xlabel("Forecast horizon (seconds)")
    axes[0, 0].set_ylabel("Stateful minus video MLP\nAP difference (points)")
    axes[1, 0].set_ylabel("Auxiliary minus classification alone\nAP difference (points)")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, .045))
    fig.text(.5, .025, "Bars show paired 95% scene bootstrap intervals. Points are offset for readability.",
             ha="center")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"effects.{suffix}", dpi=180)
    plt.close(fig)


def plot_selected(result, output):
    """Keep selection fixed by validation overall AP for both panels."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=.08, right=.98, top=.86, bottom=.23, wspace=.14)
    series = [("prevalence", "Positive share", "#92979d", ":"),
              ("clock", "Elapsed time", "#343a40", "--"),
              ("dino-mlp-0", "Latest image", "#8960b4", "-"),
              ("winner", "Validation-selected model", "#027f76", "-")]
    for ax, scope, title in zip(axes, ("overall", "pre"), ("All eligible observations", "Before onset, plus successes")):
        hs = sorted(h for h in result if scope in result[h])
        x = np.asarray(hs)/20
        rows = [result[h][scope] for h in hs]
        for key, label, color, style in series:
            if key == "prevalence":
                y = [r[key] for r in rows]
            else:
                stats = [r["ap"][r["winner"] if key == "winner" else key] for r in rows]
                y = [s["value"] for s in stats]
                if key == "winner" and stats:
                    lo, hi = np.asarray([s["interval"] for s in stats]).T
                    ax.fill_between(x, lo, hi, color=color, alpha=.12)
            ax.plot(x, y, marker="o", ms=5, color=color, ls=style, lw=2, label=label)
        ax.set_title(title, loc="left", weight="bold")
        ax.set(xlabel="Forecast horizon (seconds)", xlim=(-.12, 4.95), ylim=(0, 1.03),
               xticks=np.asarray(HORIZONS)/20)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Average precision")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5,.045))
    fig.text(.5, .025, "Shading shows 95% scene bootstrap intervals. Eligible observations change with horizon.",
             ha="center")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"selected.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "labels", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--frames", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    args = parser.parse_args()
    result = analyze(args.root, args.labels, args.frames)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    plot_selected(result, args.output)
    plot_effects(result, args.output)
    for auxiliary in (False, True):
        plot(result, args.output, auxiliary)


if __name__ == "__main__":
    main()
