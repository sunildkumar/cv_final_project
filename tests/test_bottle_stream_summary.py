import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize-bottle-stream-seeds.py"
SUMMARIZE = runpy.run_path(str(SCRIPT))["summarize"]


def _scores(target, prediction):
    f1 = []
    recall = []
    precision = []
    for label in range(3):
        expected = target == label
        predicted = prediction == label
        correct = np.count_nonzero(expected & predicted)
        f1.append(2 * correct / (expected.sum() + predicted.sum()))
        recall.append(correct / expected.sum())
        precision.append(correct / max(1, predicted.sum()))
    return {
        "macro_f1": np.mean(f1),
        "balanced_accuracy": np.mean(recall),
        "recall": recall,
        "precision": precision,
        "class_order": ["continue", "fail", "complete"],
    }


@pytest.fixture
def results(tmp_path):
    row = np.arange(1429) * 2
    scene = np.repeat(["first", "second"], [450, 979])
    target = np.arange(1429) % 3
    failures = target == 1
    wrong = {
        "current": [failures] * 3,
        "direct": [failures & (scene == "first")] * 3,
        "transformer": [np.zeros(len(row), dtype=bool), failures & (scene == "second"),
                        failures & (scene == "first")],
    }
    runs = {}
    for method, misses in wrong.items():
        for seed, missed in zip((2026, 2027, 2028), misses, strict=True):
            directory = tmp_path / f"{method}-{seed}"
            directory.mkdir()
            prediction = target.copy()
            prediction[missed] = 0
            runs[method, seed] = prediction
            np.savez(directory / "validation.npz", row=row, scene=scene, target=target, fresh=prediction)
            scores = _scores(target, prediction)
            (directory / "results.json").write_text(json.dumps({"fresh": {"validation": scores}}))
    return scene, target, runs


def test_cli_reports_recomputed_metrics_and_seed_variation(tmp_path, results):
    _, target, predictions = results
    process = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path)], check=True, capture_output=True, text=True,
    )
    summary = json.loads(process.stdout)
    assert summary["validation_windows"] == 1429
    assert summary["validation_scenes"] == 2
    assert summary["seeds"] == [2026, 2027, 2028]
    for method in ("direct", "transformer", "current"):
        report = summary["methods"][method]
        for seed, observed in report["per_seed"].items():
            expected = _scores(target, predictions[method, int(seed)])
            assert observed == pytest.approx({
                "macro_f1": expected["macro_f1"],
                "failure_precision": expected["precision"][1],
                "failure_recall": expected["recall"][1],
                "balanced_accuracy": expected["balanced_accuracy"],
            })
        for metric in report["mean"]:
            values = [scores[metric] for scores in report["per_seed"].values()]
            assert report["mean"][metric] == pytest.approx(np.mean(values))
            assert report["sample_sd"][metric] == pytest.approx(np.std(values, ddof=1))


def test_bootstrap_reuses_whole_scene_draws_across_methods_and_seeds(tmp_path, results):
    scene, target, predictions = results
    summary = SUMMARIZE(tmp_path)
    assert summary["bootstrap"] == {"draws": 2000, "seed": 2026, "confidence_level": 0.95}
    first = np.flatnonzero(scene == "first")
    second = np.flatnonzero(scene == "second")
    # Two draws from two scenes yield three possible sets of window multiplicities.
    multiplicities = (np.tile(second, 2), np.concatenate((first, second)), np.tile(first, 2))
    draws = np.random.default_rng(2026).integers(2, size=(2000, 2))
    first_counts = (draws == 0).sum(axis=1)
    for control in ("direct", "current"):
        expected = []
        for rows in multiplicities:
            expected.append([
                _scores(target[rows], predictions["transformer", seed][rows])["macro_f1"]
                - _scores(target[rows], predictions[control, seed][rows])["macro_f1"]
                for seed in (2026, 2027, 2028)
            ])
        paired = summary["paired_macro_f1_changes"][f"transformer_vs_{control}"]
        assert list(paired["per_seed"].values()) == pytest.approx(expected[1])
        assert paired["mean"] == pytest.approx(np.mean(expected[1]))
        resampled = np.asarray(expected).mean(axis=1)[first_counts]
        assert paired["ci95"] == pytest.approx(np.percentile(resampled, [2.5, 97.5]))


@pytest.mark.parametrize("key", ["row", "scene", "target"])
def test_rejects_mismatched_ordered_membership(tmp_path, results, key):
    path = tmp_path / "transformer-2028" / "validation.npz"
    with np.load(path) as payload:
        arrays = dict(payload)
    arrays[key] = np.roll(arrays[key], 1)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=f"paired validation membership mismatch in {key}"):
        SUMMARIZE(tmp_path)


def test_rejects_logged_score_mismatch(tmp_path, results):
    path = tmp_path / "current-2027" / "results.json"
    payload = json.loads(path.read_text())
    payload["fresh"]["validation"]["recall"][1] = 0.25
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="current-2027: failure_recall mismatch"):
        SUMMARIZE(tmp_path)


def test_cli_can_compare_two_methods_without_default_forecast(tmp_path, results):
    for seed in (2026, 2027, 2028):
        (tmp_path / f"transformer-{seed}").rename(tmp_path / f"unused-{seed}")
    process = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path), "--contrast", "current", "direct"],
        check=True, capture_output=True, text=True,
    )
    summary = json.loads(process.stdout)
    assert set(summary["methods"]) == {"current", "direct"}
    assert set(summary["paired_macro_f1_changes"]) == {"current_vs_direct"}
