"""Evaluate frozen forecasts at native and common horizons on all active windows."""

import argparse
from pathlib import Path

from .raw_sensitivity import score
from .raw_train import read, write_csv
from .raw_uncertainty import evaluate, inputs
from .video.collection import digest


def summarize(fit, path, catalog=None):
    config, cohort, annotations, excluded, predictions, threshold = inputs(fit, path, catalog)
    native = config["horizon_frames"]
    onsets = {e: r["onset"] for e, r in cohort.items()}
    selected = read(fit / "selection.json")
    for r in predictions:
        e, f = r["episode_id"], int(r["cutoff_frame"])
        row = cohort[e]
        onset = row["onset_frame"]
        if ((r["valid"] == "True") != (f + native < row["frames"])
                or int(r["label"]) != int(onset is not None and onset <= f + native)):
            raise ValueError("native support or labels changed")
    for horizon in sorted({native, 64}):
        hard = score(predictions, onsets, threshold, horizon)
        result = dict(fit=str(fit), revision=config["git"], seed=config["seed"], arm=config["arm"],
                      train_seconds=native / 20, score_seconds=horizon / 20,
                      epoch=selected["epoch"], observed_native_pre_ap=selected["score"],
                      annotations_sha256=digest(path), excluded_soft=len(excluded),
                      prevalence=hard["positives"] / hard["windows"],
                      pre_prevalence=hard["preonset_positives"] / hard["preonset_windows"], wandb=read(fit / "wandb.json")["url"], **hard)
        for empirical in (False, True):
            soft = evaluate(predictions, annotations, threshold, empirical, horizon)
            for key in ("soft_mse", "expected_binary_brier", "timely_credit", "timely_ge_08_credit"):
                result[soft["distribution"] + "_" + key] = soft[key]
        if catalog is not None:
            output = fit.with_name(fit.name + "-test")
            metrics = read(output / "metrics.json")
            result.update(test_wandb=read(output / "wandb.json")["url"],
                          test_observed_native_pre_ap=metrics["preonset_ap"],
                          test_observed_native_ap=metrics["ap"], seal=digest(catalog))
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fits", type=Path, nargs="+")
    parser.add_argument("--test-catalog", type=Path)
    args = parser.parse_args()
    write_csv(args.output, [r for fit in args.fits for r in summarize(fit, args.annotations, args.test_catalog)])


if __name__ == "__main__":
    main()
