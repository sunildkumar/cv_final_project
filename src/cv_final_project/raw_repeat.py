"""Rescore frozen validation predictions against an independent repeat annotation."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path

import numpy as np

from .libero_train import average_precision
from .raw_compare import check, deployment_threshold
from .raw_sensitivity import score, shifted
from .raw_train import write_csv
from .task3_data import inventory
from .task3_monitor import monitor_rows
from .video.collection import digest


def common_pre(predictions, primary, repeat, reference):
    labels, scores = [], []
    for row in predictions:
        e, f = row["episode_id"], int(row["cutoff_frame"])
        if any(times[e] is not None and f / 20 >= times[e] for times in (primary, repeat)):
            continue
        labels.append(int(reference[e] is not None and (f + 64) / 20 >= reference[e]))
        scores.append(float(row["score"]))
    return dict(common_pre_windows=len(labels), common_pre_positives=sum(labels),
                common_pre_ap=average_precision(np.asarray(labels), np.asarray(scores)) if any(labels) else "")


def agreement(predictions, primary, repeat, threshold):
    """Both references judge the same first crossing, including all jointly timed misses."""
    first = {}
    for r in predictions:
        if float(r["score"]) >= threshold:
            e, frame = r["episode_id"], int(r["cutoff_frame"])
            first[e] = min(first.get(e, frame), frame)
    counts = {}
    for minimum in (0, 16):
        prefix = "first_" if minimum == 0 else "first_ge_08_"
        for key in ("both", "primary_only", "repeat_only", "neither"):
            counts[prefix + key] = 0
        for e, onset in primary.items():
            if onset is None:
                continue
            def timely(value):
                if e not in first:
                    return False
                delta = Decimal(str(value)) * 20 - first[e]
                return 0 < delta <= 64 and delta >= minimum

            a, b = timely(onset), timely(repeat[e])
            key = "both" if a and b else "primary_only" if a else "repeat_only" if b else "neither"
            counts[prefix + key] += 1
    return counts


def rescore(fit, repeat_path):
    config, _, best = check(fit)
    if digest(Path(config["labels"])) != config["labels_sha256"]:
        raise ValueError("changed primary annotation file")
    rows = monitor_rows(inventory(config["manifest"]), config["labels"])
    val = [r for r in rows if r["split"] == "val"]
    repeated = monitor_rows(val, repeat_path)
    primary, _ = shifted(val, 0.)
    repeat, _ = shifted(repeated, 0.)
    common = {e: primary[e] for e in repeat}
    with (fit / "predictions.csv").open() as stream:
        predictions = [r for r in csv.DictReader(stream) if r["episode_id"] in common]
    observed = [r for r in predictions if r["valid"] == "True"]
    for mode, group, threshold in (("observed", observed, best["val_threshold"]),
                                   ("active_calibrated", predictions, deployment_threshold(fit))):
        for source, times in (("primary", common), ("repeat", repeat)):
            yield dict(fit=str(fit), mode=mode, reference=source, excluded=len(primary) - len(common),
                       repeat_sha256=digest(repeat_path), **score(group, times, threshold),
                       **agreement(group, common, repeat, threshold),
                       **common_pre(group, common, repeat, times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fits", nargs="+", type=Path)
    args = parser.parse_args()
    write_csv(args.output, [row for fit in args.fits for row in rescore(fit, args.repeat)])


if __name__ == "__main__":
    main()
