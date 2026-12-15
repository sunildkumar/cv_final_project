"""Descriptive onset shifts with sealed scores, thresholds and cohort membership."""

import argparse
import csv
from decimal import Decimal
from pathlib import Path
from statistics import median

from .raw_train import read, write_csv
from .task3_data import inventory
from .task3_monitor import forecast_metrics, monitor_rows
from .video.collection import digest


def shifted(rows, seconds):
    onsets = {}
    clipped = 0
    for r in rows:
        onset = r["onset"]
        if onset is not None:
            proposed = Decimal(str(onset)) + Decimal(str(seconds))
            bounded = min(max(proposed, Decimal(0)), Decimal(r["frames"] - 1) / 20)
            clipped += bounded != proposed
            onset = float(bounded)
        onsets[r["episode_id"]] = onset
    return onsets, clipped


def score(predictions, onsets, threshold, horizon=64):
    windows = []
    for r in predictions:
        e, f = r["episode_id"], int(r["cutoff_frame"])
        t = onsets[e]
        y = int(t is not None and Decimal(str(t)) * 20 <= f + horizon)
        windows.append((e, f, y, float(r["score"])))
    metrics, events, _ = forecast_metrics(windows, [w[-1] for w in windows], onsets, threshold, horizon)
    leads = [e["lead"] for e in events.values() if e["lead"] is not None]
    result = {k: metrics.get(k, "") for k in (
        "windows", "positives", "ap", "preonset_windows", "preonset_positives", "preonset_ap",
        "threshold", "successes", "false_alarms", "failures", "too_early", "timely", "late", "missed")}
    result["median_signed_lead_alerted_failures"] = median(leads) if leads else ""
    for frames in (16, 32, 48, 64):
        result[f"timely_ge_{frames}_frames"] = sum(frames / 20 <= lead <= horizon / 20 for lead in leads)
    return result


def analyze(fit, entry, split):
    if digest(fit / "selection.json") != entry["selection"]:
        raise ValueError("selection changed")
    selection = read(fit / "selection.json")
    config = read(fit / "config.json")
    if digest(Path(config["labels"])) != config["labels_sha256"]:
        raise ValueError("annotations changed")
    rows = monitor_rows(inventory(config["manifest"]), config["labels"])
    cohort = [r for r in rows if r["split"] == split]
    output = fit if split == "val" else fit.with_name(fit.name + "-test")
    with (output / "predictions.csv").open() as stream:
        all_rows = list(csv.DictReader(stream))
    observed = [r for r in all_rows if r["valid"] == "True"]
    for shift in (-.8, 0., .8):
        onsets, clipped = shifted(cohort, shift)
        for mode, predictions, threshold in (
                ("observed", observed, selection["threshold"]),
                ("active_historical", all_rows, selection["threshold"]),
                ("active_calibrated", all_rows, entry["deployment_threshold"])):
            yield dict(fit=str(fit), split=split, mode=mode, shift_seconds=shift, clipped=clipped,
                       horizon_frames=config["horizon_frames"],
                       **score(predictions, onsets, threshold, config["horizon_frames"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [row for fit, entry in read(args.catalog).items() for split in ("val", "test")
            for row in analyze(Path(fit), entry, split)]
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
