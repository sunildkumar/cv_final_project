"""Summarize validation diagnostics and freeze a named set of runs before test."""
import argparse
import csv
import json
from pathlib import Path


from .raw_train import read, write_csv
from .task3_monitor import alert_threshold
from .video.collection import digest


def deployment_threshold(fit):
    with (fit / "predictions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    # A resolved failure always has a positive active window in this collection.
    # Infer successful IDs independently from the immutable manifest instead.
    config = read(fit / "config.json")
    episodes = {r["episode_id"]: r["first_success_frame"]
                for r in map(json.loads, Path(config["manifest"]).read_text().splitlines())}
    onsets = {r["episode_id"]: episodes[r["episode_id"]] for r in rows}
    # alert_threshold identifies successful episodes by null onset.
    onsets = {e: None if success is not None else 0. for e, success in onsets.items()}
    windows = [(r["episode_id"], int(r["cutoff_frame"]), 0, 0.) for r in rows]
    return alert_threshold(windows, [float(r["score"]) for r in rows], onsets)


def check(fit):
    config = read(fit / "config.json")
    selection = read(fit / "selection.json")
    history = [json.loads(line) for line in (fit / "metrics.jsonl").read_text().splitlines()]
    best = max(history, key=lambda r: r["val_preonset_ap"])
    if (config["tiny"] or selection["epoch"] != best["epoch"]
            or selection["threshold"] != best["val_threshold"]
            or selection["score"] != best["val_preonset_ap"]
            or selection["checkpoint"] != digest(fit / "best.pt")
            or selection["config"] != digest(fit / "config.json")
            or selection["predictions"] != digest(fit / "predictions.csv")
            or read(fit / "last.json")["epoch"] != len(history)):
        raise ValueError(f"invalid completed selection in {fit}")
    return config, history, best


def paired(a, b):
    left, x, _ = check(a)
    right, y, _ = check(b)
    for key in ("shared_sha256", "seed", "manifest_sha256", "labels_sha256", "epochs", "batch_size",
                "lr", "dropout", "weight_decay", "patience", "horizon_frames"):
        if left[key] != right[key]:
            raise ValueError(f"unmatched {key} for {a} and {b}")
    for i, j in zip(x, y):
        if any(i[k] != j[k] for k in ("order_sha256", "rng_sha256")):
            raise ValueError(f"unmatched paired minibatches for {a} and {b}")


def summarize(fit):
    config, history, best = check(fit)
    result = dict(fit=str(fit), seed=config["seed"], best_epoch=best["epoch"], total=len(history),
                  deployment_threshold=deployment_threshold(fit))
    for stage, row in (("best", best), ("last", history[-1])):
        for field in ("train_preonset_ap", "val_preonset_ap", "val_ap", "val_active_preonset_ap",
                      "val_false_alarms", "val_active_false_alarms", "val_timely", "train_weighted_bce",
                      "val_weighted_bce", "val_skill", "probe_ratio", "probe_cosine", "clipped_fraction"):
            result[stage + "_" + field] = row.get(field, "")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path, nargs="+")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", default=[])
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    for a, b in args.pair:
        paired(a, b)
    rows = [summarize(fit) for fit in args.fits]
    write_csv(args.table, rows)
    if args.freeze:
        entries = {str(f.resolve()): dict(selection=digest(f / "selection.json"),
                                          deployment_threshold=r["deployment_threshold"])
                   for f, r in zip(args.fits, rows, strict=True)}
        with args.freeze.open("x") as stream:
            json.dump(entries, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
