"""Independent alignment and validation diagnostics for moderate h64 raw-token fits."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ("pooled", "raw", "aux")
NAMES = ("Pooled MLP", "Raw CLS", "Raw CLS + residual")
COLORS = ("#8562a5", "#087e78", "#c34b44")


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def indexed(path):
    rows = lines(path)
    lookup = {r["episode_id"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError(f"duplicate episode in {path}")
    return lookup


def support(raw, pooled, annotations, split, *, tiny=False):
    """Rebuild the 64-frame state and eligibility directly from elapsed seconds."""
    tokens, reference, labels = map(indexed, (raw, pooled, annotations))
    if tiny:
        reference = {k: v for k, v in reference.items() if k in tokens}
        if any(r["split"] != "train" for r in tokens.values()):
            raise ValueError("tiny manifest must contain only training scenes")
    if tokens.keys() != reference.keys():
        raise ValueError("raw and pooled inventories differ")
    expected = {}
    for episode, row in reference.items():
        other = tokens[episode]
        fields = ("scene_id", "scene_sha256", "split", "frames", "fps", "video_sha256",
                  "first_success_frame", "revision", "clip_frames", "stride")
        if any(row[k] != other[k] for k in fields):
            raise ValueError(f"cache identity mismatch {episode}")
        if (other.get("pooled_sha256") != row.get("sha256")
                or other.get("shape") != [row["frames"] // 16, 2048, 1024]
                or other.get("grid") != [8, 16, 16] or other.get("order") != "time,row,column"
                or other.get("dtype") != "float16"):
            raise ValueError(f"token provenance mismatch {episode}")
        scene = row["scene_id"]
        partition = "train" if scene < 140 else "val" if scene < 170 else "test"
        if row["split"] != partition or row["fps"] != 20 or row["clip_frames"] != 16 or row["stride"] != 16:
            raise ValueError(f"unexpected geometry or split {episode}")
        if partition != split:
            continue
        onset = None
        if row["first_success_frame"] is None:
            label = labels[episode]
            if any(row[k] != label[k] for k in ("scene_id", "video_sha256", "frames", "fps")):
                raise ValueError(f"annotation mismatch {episode}")
            if label["onset"] is None:
                continue
            onset = Decimal(str(label["onset"])) * 20
        elif episode in labels:
            raise ValueError(f"success has timeout annotation {episode}")
        for end in range(15, row["frames"] - 1, 16):
            target = end + 64
            expected[episode, end] = dict(scene=scene, valid=target < row["frames"],
                before=onset is None or end < onset, label=int(onset is not None and target >= onset))
    return expected


def ap_draws(labels, scores, indices, counts):
    """Threshold-grouped precision with integer scene multiplicities."""
    order = np.argsort(-scores)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    y, group = labels[order], indices[order]
    output = []
    for start in range(0, len(counts), 64):
        weights = counts[start:start+64, group]
        totals = np.add.reduceat(weights, starts, axis=1).cumsum(axis=1)
        positives = np.add.reduceat(weights*y, starts, axis=1)
        precision = np.divide(positives.cumsum(axis=1), totals,
                              out=np.zeros_like(totals, float), where=totals > 0)
        n = positives.sum(axis=1)
        output.append(np.divide((precision*positives).sum(axis=1), n,
                                out=np.full(len(n), np.nan), where=n > 0))
    return np.concatenate(output)


def interval(values):
    valid = values[1:][np.isfinite(values[1:])]
    if not len(valid) or not np.isfinite(values[0]):
        raise ValueError("undefined observed or bootstrap AP")
    return dict(value=float(values[0]), interval=np.percentile(valid, [2.5, 97.5]).tolist(),
                draws=len(valid))


def compare(expected, predictions):
    keys = [key for key, r in expected.items() if r["valid"]]
    labels = np.array([expected[k]["label"] for k in keys])
    before = np.array([expected[k]["before"] for k in keys])
    scenes, group = np.unique([expected[k]["scene"] for k in keys], return_inverse=True)
    n = len(scenes)
    counts = np.vstack((np.ones(n, int), np.random.default_rng(2026).multinomial(n, [1/n]*n, 2000)))
    result = {}
    for scope, mask in (("overall", np.ones(len(keys), bool)), ("pre", before)):
        y = labels[mask]
        draws = {}
        for arm, scores in predictions.items():
            p = np.array([scores[k] for k in keys])[mask]
            if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                raise ValueError(f"invalid probabilities for {arm}")
            draws[arm] = ap_draws(y, p, group[mask], counts)
        differences = {f"{a}_minus_{b}": interval(draws[a]-draws[b])
                       for a, b in (("raw", "pooled"), ("aux", "raw")) if a in draws and b in draws}
        result[scope] = dict(scenes=n, windows=len(y), positives=int(y.sum()),
                             ap={k: interval(v) for k, v in draws.items()}, differences=differences)
    return result


def read_scores(path, expected, *, tiny=False):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r["episode_id"], int(r["cutoff_frame"])): r for r in rows}
    if len(lookup) != len(rows) or not lookup.keys() <= expected.keys():
        raise ValueError("duplicate or unexpected observations")
    if tiny:
        if (len(rows) != 64 or sum(expected[k]["label"] for k in lookup) != 32
                or not all(expected[k]["valid"] and expected[k]["before"] for k in lookup)):
            raise ValueError("tiny subset must be balanced and strictly pre-onset")
    elif lookup.keys() != expected.keys():
        raise ValueError("missing active observations")
    counts = Counter((k[0], expected[k]["label"]) for k in lookup if expected[k]["valid"])
    episodes = Counter(y for _, y in counts)
    n = sum(counts.values())
    scores = {}
    for key, row in lookup.items():
        target = expected[key]
        label = target["label"]
        if int(row["index"]) != key[1] // 16 or int(row["label"]) != label:
            raise ValueError(f"index or label mismatch at {key}")
        for field in ("valid", "before", "pair"):
            # With aligned h64 targets, a complete observed target is a complete clip.
            if row[field].lower() != str(target["valid" if field == "pair" else field]).lower():
                raise ValueError(f"{field} mismatch at {key}")
        p, loss = float(row["score"]), float(row["bce"])
        if not (0 <= p <= 1 and np.isfinite(loss) and loss >= 0):
            raise ValueError(f"invalid prediction at {key}")
        # Sigmoid may saturate. Verify in probability space from stable logit BCE.
        np.testing.assert_allclose(np.exp(-loss), p if label else 1-p, atol=2e-6)
        weight = n / (2*episodes[label]*counts[key[0], label]) if target["valid"] else 0.
        np.testing.assert_allclose(float(row["weighted_bce"]), weight*loss, rtol=2e-6, atol=1e-7)
        scores[key] = p
    metrics = {}
    for prefix, keys in (("", [k for k in lookup if expected[k]["valid"]]),
                         ("active_", list(lookup))):
        for sub, selected in (("", keys), ("preonset_", [k for k in keys if expected[k]["before"]])):
            y = np.array([expected[k]["label"] for k in selected])
            p = np.array([scores[k] for k in selected])
            ap = ap_draws(y, p, np.zeros(len(y), int), np.ones((1, 1), int))[0]
            metrics[prefix+sub+"ap"] = ap
            metrics[prefix+sub+"windows"] = len(y)
            metrics[prefix+sub+"positives"] = int(y.sum())
            if not prefix:
                metrics[sub+"bce"] = np.mean([float(lookup[k]["bce"]) for k in selected])
        if not prefix:
            metrics["weighted_bce"] = np.mean([float(lookup[k]["weighted_bce"]) for k in keys])
    return scores, metrics


def history(folder, expected, tiny):
    records = lines(folder / "metrics.jsonl")
    split = "train_" if tiny else "val_"
    key = split+"preonset_ap"
    best = max(records, key=lambda r: r[key])
    if [r["epoch"] for r in records] != list(range(1, len(records)+1)):
        raise ValueError("noncontiguous epoch history")
    for record in records:
        if not all(np.isfinite(v) for k, v in record.items() if not k.endswith("_sha256")):
            raise ValueError("nonfinite history")
        for prefix in (("train_",) if tiny else ("train_", "val_")):
            if prefix+"skill" in record:
                skill = 1-record[prefix+"aux_mse"]/record[prefix+"persistence_mse"]
                np.testing.assert_allclose(record[prefix+"skill"], skill)
    selected = {}
    for name, filename, record in (("best", "predictions.csv", best),
                                   ("last", "last_predictions.csv", records[-1])):
        saved = json.loads((folder / f"{name}.json").read_text())
        if saved["epoch"] != record["epoch"]:
            raise ValueError("checkpoint epoch mismatch")
        scores, calculated = read_scores(folder / filename, expected, tiny=tiny)
        for metric, value in calculated.items():
            np.testing.assert_allclose(record[split+metric], value, atol=1e-7)
        selected[name] = scores
    if selected["best"].keys() != selected["last"].keys():
        raise ValueError("checkpoint supports differ")
    return records, selected["best"]


def draw_curve(ax, records, field, *, tiny=False, mark=True):
    epochs = [r["epoch"] for r in records]
    for split, color, style in (("train", "#1f6b94", "-"), ("val", "#c25532", "--")):
        if tiny and split == "val":
            continue
        ax.plot(epochs, [r[f"{split}_{field}"] for r in records], color=color,
                label="Train" if split == "train" else "Validation", ls=style, lw=2)
    if mark:
        best = max(records, key=lambda r: r["train_preonset_ap" if tiny else "val_preonset_ap"])
        ax.axvline(best["epoch"], color="#444", ls=":", lw=1)
    if field.endswith("ap"):
        ax.set_ylim(0, 1.02)
    else:
        ax.set_ylim(bottom=0)


def save(fig, output, name):
    import matplotlib.pyplot as plt

    for ax in fig.axes:
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Epoch")
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plots(histories, output, tiny, initial=None):
    import matplotlib.pyplot as plt

    if tiny:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
        for ax, field, title in zip(axes, ("train_ap", "train_bce"), ("Average precision", "Mean binary cross-entropy")):
            for arm, name, color in zip(ARMS, NAMES, COLORS):
                records = histories[arm]
                ax.plot([r["epoch"] for r in records], [r[field] for r in records], color=color, label=name)
            ax.set_title(title, loc="left")
            ax.set_ylim(bottom=0)
        axes[0].legend(frameon=False)
        fig.suptitle("Memorization check on 64 training clips", weight="bold")
        save(fig, output, "tiny")
        return
    for pre in (False, True):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained")
        for column, (arm, name) in enumerate(zip(ARMS, NAMES)):
            records = histories[arm]
            best = max(records, key=lambda r: r["val_preonset_ap"])
            axes[0, column].set_title(f"{name}   ·   selected epoch {best['epoch']}", loc="left")
            for row, field in enumerate(("ap", "bce")):
                draw_curve(axes[row, column], records, ("preonset_" if pre else "")+field)
        upper = max(ax.get_ylim()[1] for ax in axes[1])
        for ax in axes[1]:
            ax.set_ylim(0, upper)
        axes[0, 0].set_ylabel("Average precision")
        axes[1, 0].set_ylabel("Mean binary cross-entropy")
        axes[0, 0].legend(frameon=False, loc="lower right")
        scope = "Before onset, including successes" if pre else "All eligible observations"
        fig.suptitle(scope+"   ·   dotted lines mark peak validation pre-onset AP", weight="bold")
        save(fig, output, "preonset" if pre else "overall")

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained")
    for column, (arm, name) in enumerate(zip(ARMS, NAMES)):
        records = histories[arm]
        axes[0, column].set_title(name, loc="left")
        for row, field in enumerate(("weighted_bce", "loss")):
            draw_curve(axes[row, column], records, field)
    axes[0, 0].set_ylabel("Balanced classification BCE")
    axes[1, 0].set_ylabel("Arm-specific objective")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Only the auxiliary arm adds token prediction error to its objective", weight="bold")
    save(fig, output, "objectives")

    records = histories["aux"]
    epochs = [r["epoch"] for r in records]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for split, color in (("train", "#1f6b94"), ("val", "#c25532")):
        axes[0, 0].plot(epochs, [r[split+"_skill"] for r in records], color=color, label=split)
    axes[0, 0].axhline(0, color="#777", ls=":")
    axes[0, 0].set_title("Skill versus copying current tokens")
    axes[0, 0].legend(frameon=False)
    for ax, key, title in zip(axes.flat[1:], ("probe_ratio", "probe_cosine", "clipped_fraction"),
                              ("Weighted auxiliary / classification gradient norm",
                               "Gradient cosine on the shared block", "Fraction of clipped training updates")):
        if initial is not None and key in initial:
            ax.plot([0, *epochs], [initial[key], *[r[key] for r in records]], color=COLORS[2])
        else:
            ax.plot(epochs, [r[key] for r in records], color=COLORS[2])
        ax.set_title(title)
    axes[0, 1].axhline(1, color="#777", ls=":")
    axes[1, 0].axhline(0, color="#777", ls=":")
    axes[1, 1].set_ylim(0, 1.02)
    fig.suptitle("Auxiliary prediction and optimization", weight="bold")
    axes[0, 1].set_yscale("log")
    save(fig, output, "auxiliary")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for arm, name, color in zip(ARMS, NAMES, COLORS):
        records = histories[arm]
        epochs = [r["epoch"] for r in records]
        for ax, key in zip(axes, ("grad_mean", "probe_relative_update", "clipped_fraction")):
            ax.plot(epochs, [r[key] for r in records], color=color, label=name)
    for ax, title in zip(axes, ("Mean gradient norm before clipping",
                                "Relative change in first block or layer", "Fraction of clipped updates")):
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False)
    axes[2].set_ylim(0, 1.02)
    fig.suptitle("Optimizer behavior by epoch", weight="bold")
    save(fig, output, "optimizer")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root, raw, pooled, annotations, tiny):
    expected = support(raw, pooled, annotations, "train" if tiny else "val", tiny=tiny)
    histories, predictions, configs, summaries = {}, {}, {}, {}
    for arm in ARMS:
        folder = root / arm
        config = json.loads((folder / "config.json").read_text())
        configs[arm] = config
        if (config["arm"] != arm or config["tiny"] != tiny or config["seed"] != 2026
                or config["horizon_frames"] != 64 or config["effective_batch"] != 64
                or config["epochs"] != (30 if tiny else 40) or config["patience"] != 8
                or config["manifest_sha256"] != digest(raw)
                or config["labels_sha256"] != digest(annotations)):
            raise ValueError(f"unexpected configuration for {arm}")
        records, scores = history(folder, expected, tiny)
        histories[arm], predictions[arm] = records, scores
        key = "train_preonset_ap" if tiny else "val_preonset_ap"
        best = max(records, key=lambda r: r[key])
        stopping = next((i for i in range(1, len(records)+1)
                         if i-max(records[:i], key=lambda r: r[key])["epoch"] >= 8), 40)
        if len(records) != (30 if tiny else stopping):
            raise ValueError(f"stopping mismatch for {arm}")
        selection = json.loads((folder / "selection.json").read_text())
        if (selection["epoch"] != best["epoch"] or selection["score"] != best[key]
                or selection["config"] != digest(folder / "config.json")
                or selection["predictions"] != digest(folder / "predictions.csv")):
            raise ValueError(f"selection mismatch for {arm}")
        summaries[arm] = dict(parameters=config["parameters"], best=best, last=records[-1])
    if configs["raw"]["shared_sha256"] != configs["aux"]["shared_sha256"]:
        raise ValueError("unmatched shared initialization")
    for field in ("git", "batch_size", "lr", "precision", "coefficient"):
        if len({c[field] for c in configs.values()}) != 1:
            raise ValueError(f"unmatched {field}")
    for epoch in range(max(map(len, histories.values()))):
        orders = {r[epoch]["order_sha256"] for r in histories.values() if epoch < len(r)}
        if len(orders) != 1:
            raise ValueError(f"unmatched order at epoch {epoch+1}")
    for left, right in zip(histories["raw"], histories["aux"]):
        if left["rng_sha256"] != right["rng_sha256"]:
            raise ValueError("unmatched dropout RNG")
    if len({tuple(sorted(p)) for p in predictions.values()}) != 1:
        raise ValueError("different evaluation supports")
    result = dict(arms=summaries)
    if not tiny:
        result["validation"] = compare(expected, predictions)
    return histories, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "raw", "pooled", "annotations", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    histories, result = audit(args.root, args.raw, args.pooled, args.annotations, args.tiny)
    args.output.mkdir(parents=True, exist_ok=True)
    initial = None if args.tiny else json.loads((args.root / "aux/initial.json").read_text())
    plots(histories, args.output, args.tiny, initial)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
