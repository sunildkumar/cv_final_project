"""Secondary five-annotation validation sensitivity. Never changes fits or thresholds."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist, fmean, stdev

from .raw_compare import check, deployment_threshold
from .raw_train import read, write_csv
from .task3_data import inventory
from .task3_monitor import monitor_rows
from .video.collection import digest


def cdf(seconds, t, empirical=False):
    values = [x for x in seconds if x is not None]
    if not values or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("need at least one valid onset")
    if empirical or min(values) == max(values):
        return sum(x <= t for x in values) / len(values)
    return NormalDist(fmean(values), stdev(values)).cdf(t)


def evaluate(predictions, annotations, threshold, empirical, horizon=64):
    """None denotes a successful rollout. A list denotes a timed failure."""
    errors, noise, targets, first = [], [], [], {}
    for row in predictions:
        e, f, p = row["episode_id"], int(row["cutoff_frame"]), float(row["score"])
        if e not in annotations:
            continue
        if not 0 <= p <= 1:
            raise ValueError("invalid score")
        seconds = annotations[e]
        q = 0. if seconds is None else cdf(seconds, (f + horizon) / 20, empirical)
        targets.append(q)
        errors.append((p - q) ** 2)
        noise.append(q * (1 - q))
        if p >= threshold:
            first[e] = min(first.get(e, f), f)
    credit, warning, false_alarms = [], [], 0
    for e, seconds in annotations.items():
        if seconds is None:
            false_alarms += e in first
        elif e not in first:
            credit.append(0.)
            warning.append(0.)
        else:
            f = first[e]
            upper = cdf(seconds, (f + horizon) / 20, empirical)
            credit.append(upper - cdf(seconds, f / 20, empirical))
            # Include mass exactly 0.8 s ahead for point and empirical distributions.
            lower = math.nextafter((f + 16) / 20, -math.inf)
            warning.append(upper - cdf(seconds, lower, empirical))
    return dict(distribution="empirical" if empirical else "gaussian", threshold=threshold,
                windows=len(errors), mean_target=fmean(targets), soft_mse=fmean(errors),
                expected_binary_brier=fmean(errors) + fmean(noise), uncertainty=fmean(noise),
                successes=len(annotations) - len(credit), false_alarms=false_alarms,
                failures=len(credit), missed=sum(e not in first for e, s in annotations.items() if s is not None),
                timely_credit=fmean(credit), timely_ge_08_credit=fmean(warning))


def inputs(fit, path, catalog=None):
    config, _, _ = check(fit)
    for key in ("manifest", "labels"):
        if digest(Path(config[key])) != config[key + "_sha256"]:
            raise ValueError("changed primary inputs")
    threshold = deployment_threshold(fit)
    split, output = "val", fit
    if catalog is not None:
        entry = read(catalog)[str(fit.resolve())]
        if (entry["selection"] != digest(fit / "selection.json")
                or entry["deployment_threshold"] != threshold):
            raise ValueError("changed selection or threshold")
        split, output = "test", fit.with_name(fit.name + "-test")
        test = read(output / "config.json")
        if (test["catalog_sha256"] != digest(catalog) or test["deployment_threshold"] != threshold
                or test["selection"] != read(fit / "selection.json")):
            raise ValueError("test output does not match seal")
    rows = monitor_rows(inventory(config["manifest"]), config["labels"])
    cohort = {r["episode_id"]: r for r in rows if r["split"] == split}
    annotations = {e: None for e, row in cohort.items() if row["onset"] is None}
    excluded = set()
    for r in map(json.loads, path.read_text().splitlines()):
        if r["split"] != split:
            continue
        e, values = r["episode_id"], r["seconds"]
        if (e in annotations or e in excluded or len(values) != 5
                or (catalog is not None and values[0] != cohort[e]["onset"])
                or any(cohort[e][k] != r[k] for k in ("scene_id", "video_sha256"))
                or any(x is not None and not 0 <= x <= (cohort[e]["frames"] - 1) / 20 for x in values)):
            raise ValueError(f"invalid annotation identity or timestamps for {e}")
        if all(x is None for x in values):
            excluded.add(e)
        else:
            annotations[e] = values
    if set(annotations) | excluded != set(cohort):
        raise ValueError("incomplete annotation coverage")
    with (output / "predictions.csv").open() as stream:
        predictions = list(csv.DictReader(stream))
    keys = {(r["episode_id"], int(r["cutoff_frame"])) for r in predictions}
    expected = {(e, f) for e, row in cohort.items() for f in range(15, row["frames"] - 1, 16)}
    if keys != expected or len(keys) != len(predictions):
        raise ValueError("incorrect active support")
    return config, cohort, annotations, excluded, predictions, threshold


def rescore(fit, path):
    config, _, annotations, excluded, predictions, threshold = inputs(fit, path)
    if config["horizon_frames"] != 64:
        raise ValueError("use raw_horizons for nonstandard horizons")
    for empirical in (False, True):
        for support in ("active", "observed"):
            subset = [r for r in predictions if support == "active" or r["valid"] == "True"]
            yield dict(fit=str(fit), annotations_sha256=digest(path), excluded=len(excluded), support=support,
                       **evaluate(subset, annotations, threshold, empirical))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fits", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [row for fit in args.fits for row in rescore(fit, args.annotations)])


if __name__ == "__main__":
    main()
