"""Reconcile the independent two-second outputs and summarize spatial predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from cv_final_project.bottle_horizon_summary import MEMBERSHIP, summarize_predictions
from cv_final_project.bottle_physical import METHODS, SEEDS, errors, summary, unpack
from cv_final_project.bottle_spatial_probes import decode_regression


def tilt(values):
    rotations = decode_regression(values)["object_rot"]
    return np.rad2deg(np.arccos(np.clip(rotations[:, 2, 2], -1, 1)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("horizon", type=Path)
    cli.add_argument("physical", type=Path)
    cli.add_argument("spatial", type=Path)
    args = cli.parse_args()
    with np.load(args.horizon / "h40-seed2026/validation.npz") as data:
        cohort = {key: data[key] for key in MEMBERSHIP}
    expected = json.loads((args.physical / "results.json").read_text())["validation"]
    with np.load(args.physical / "validation.npz") as data:
        for field in ("row", "target", "episode", "scene"):
            np.testing.assert_array_equal(data[field], cohort[field])
        np.testing.assert_array_equal(data["frame"], cohort["end"] + 40)
        weights = np.ones((1, len(data["row"])))
        truth = data["true_physical"]
        tips = (cohort["first_terminal"] == "tip") & (cohort["target"] == 1)
        tilt_errors = {}
        for method in ("current", "true_future", "telemetry_persistence", "train_constant", *METHODS):
            names = [f"{method}/{seed}" for seed in SEEDS] if method in METHODS else [method]
            metrics, angles = [], []
            for name in names:
                pred = data[name + "/physical"]
                metrics.append(summary(errors(truth, pred), data["true_grasp"],
                                       data[name + "/grasp_score"], weights)[0])
                angles.append(np.abs(tilt(truth) - tilt(pred)))
            for key, value in unpack(np.mean(metrics, axis=0)).items():
                np.testing.assert_allclose(value, expected[method][key], atol=1e-6)
            angle = np.mean(angles, axis=0)
            tilt_errors[method] = {"all": float(angle.mean()), "tip_windows": float(angle[tips].mean())}
    results = json.loads((args.spatial / "results.json").read_text())
    fits = {}
    mapping = {"current": "current", "predicted": "forecast", "true": "oracle"}
    for seed in SEEDS:
        with np.load(args.spatial / f"s{seed}.npz") as data:
            for field in ("row", "scene", "y"):
                np.testing.assert_array_equal(data[field], cohort["target" if field == "y" else field])
            fits[seed] = {key: data[arm] for arm, key in mapping.items()}
    report = summarize_predictions(cohort, fits)
    for seed, run in zip(SEEDS, results["seeds"], strict=True):
        for arm, key in mapping.items():
            measured = report["methods"][key]["per_seed"][str(seed)]
            np.testing.assert_allclose(measured["macro_f1"], run["arms"][arm]["validation"]["macro_f1"])
    print(json.dumps({"spatial": report, "tilt_mae_deg": tilt_errors}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
