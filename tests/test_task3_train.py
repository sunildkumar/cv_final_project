"""Offline CPU checks for trajectory masks, validation selection and frozen evaluation."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from cv_final_project.task3_data import inventory, load_split
from cv_final_project.task3_metrics import future_errors, select_threshold
from cv_final_project.task3_train import main


def cache(root):
    rows = []
    for index, split in enumerate(("train", "validation", "test")):
        for success in (True, False):
            episode = f"{split}-{success}"
            frames = 80 if success else 96
            features = np.full((frames // 16, 1024), float(success), dtype=np.float32)
            path = root / (episode + ".npz")
            np.savez(path, embeddings=features)
            rows.append(dict(episode_id=episode, scene_id=index, split=split, frames=frames,
                             first_success_frame=frames - 1 if success else None,
                             fps=20, path=path.name))
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return manifest


def test_labels_and_group_isolation(tmp_path):
    manifest = cache(tmp_path)
    sequences, _ = load_split(inventory(manifest), "val")
    success, timeout = sequences
    assert success["y"].tolist() == [0, 1, 1, 1, 0]
    assert success["valid"].tolist() == [True] * 4 + [False]
    assert timeout["valid"].tolist() == [True, True] + [False] * 4
    rows = inventory(manifest)
    rows[0]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="checksum"):
        load_split(rows, "train")
    manifest.write_text(manifest.read_text().replace('"scene_id": 1', '"scene_id": 0'))
    with pytest.raises(ValueError, match="overlapping"):
        inventory(manifest)


def test_offset_masks_and_persistence():
    x = torch.tensor([[[0.], [2.], [99.]], [[1.], [2.], [4.]]], device="cpu")
    prediction = x.unsqueeze(2).expand(-1, -1, 3, -1)
    errors = list(future_errors(x, torch.tensor([2, 3], device="cpu"), prediction))
    assert [e.tolist() for _, e, _ in errors] == [[4, 1, 4], [9], []]
    for _, mse, (persistence, _, _) in errors:
        assert torch.equal(mse, persistence)
    assert select_threshold([1, 0, 1, 0], [.8, .7, .7, .1]) == pytest.approx(.8)


@pytest.mark.parametrize(("encoder", "backbone", "weight"), [("vjepa2", "gru", "1"), ("dinov2", "mlp", "0")])
def test_cpu_fit_then_test(tmp_path, encoder, backbone, weight):
    manifest = cache(tmp_path)
    common = ["--manifest", str(manifest), "--wandb", "disabled"]
    fit = tmp_path / "fit"
    test = tmp_path / "test"
    held_out = tmp_path / "test-True.npz"
    hidden = held_out.with_suffix(".hidden")
    held_out.rename(hidden)
    main(["fit", *common, "--output", str(fit), "--device", "cpu", "--encoder", encoder,
          "--backbone", backbone, "--weight", weight, "--width", "8", "--epochs", "1"])
    hidden.rename(held_out)
    selected = json.loads((fit / "selection.json").read_text())
    main(["test", *common, "--output", str(test), "--fit", str(fit)])
    metrics = json.loads((test / "metrics.json").read_text())
    assert metrics["windows"] == 6
    assert metrics["threshold"] == selected["thresholds"]["model"]
    assert metrics["clock_threshold"] == selected["thresholds"]["clock"]
    assert ("future_mse" in metrics) == bool(float(weight))
    assert (test / "precision_recall.csv").is_file()


def test_timeout_supervision_and_masked_future(tmp_path):
    from cv_final_project.task3_data import timeout_targets
    from cv_final_project.task3_metrics import auroc

    timeout = dict(frames=521, first_success_frame=None, ever_success=False)
    targets = timeout_targets(timeout)
    assert targets[:, 1].nonzero().flatten().tolist() == list(range(12))
    assert targets[:12, 0].sum() == 12
    with pytest.raises(ValueError, match="cap"):
        timeout_targets(dict(timeout, frames=400))
    early = timeout_targets(dict(frames=192, first_success_frame=191, ever_success=True))
    assert early[:, 0].sum() == 0 and early[:, 1].sum() == 11
    assert auroc(np.array([0, 1, 0, 1]), np.array([0, 0, 1, 2])) == 0.625

    x = torch.arange(30, device="cpu").float().reshape(2, 15, 1)
    future = x[:, :12, None, :].expand(-1, -1, 3, -1)
    errors = list(future_errors(x, torch.tensor([12, 15], device="cpu"), future, early_only=True))
    assert [len(mse) for _, mse, _ in errors] == [23, 22, 21]
    for offset, mse, _ in errors:
        assert torch.all(mse == offset ** 2)


def test_timeout_fit_uses_fixed_time_selection(tmp_path):
    manifest = cache(tmp_path)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for row in rows:
        timeout = row["first_success_frame"] is None
        row["frames"] = 521 if timeout else 200
        row["first_success_frame"] = None if timeout else 199
        np.savez(tmp_path / row["path"], embeddings=np.full(
            (row["frames"] // 16, 1024), float(timeout), dtype=np.float32))
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    common = ["--manifest", str(manifest), "--wandb", "disabled"]
    fit, test = tmp_path / "fit", tmp_path / "test"
    main(["fit", *common, "--output", str(fit), "--device", "cpu", "--encoder", "vjepa2",
          "--backbone", "gru", "--weight", "1", "--width", "8", "--epochs", "2",
          "--target", "timeout"])
    selected = json.loads((fit / "selection.json").read_text())
    assert selected["config"]["selection"] == "maximum val_mean_ap"
    assert selected["config"]["train_positives"] == selected["config"]["train_negatives"] == 12
    main(["test", *common, "--output", str(test), "--fit", str(fit)])
    cutoffs = json.loads((test / "cutoffs.json").read_text())
    assert list(cutoffs) == ["15", "63", "111", "159", "191"]
    for frame, row in cutoffs.items():
        assert row["threshold"] == selected["thresholds"]["cutoffs"][frame]["model"]
        assert row["windows"] == 2
        assert row["clock_auroc"] == row["clock_ap"] == row["prevalence"] == 0.5
    metrics = json.loads((test / "metrics.json").read_text())
    assert metrics["windows"] == 24
    assert metrics["mean_ap"] == np.mean([row["ap"] for row in cutoffs.values()])
    assert [metrics[f"future_{i}_pairs"] for i in (1, 2, 3)] == [23, 22, 21]


def test_monitor_weights_and_zero_shift():
    from cv_final_project.task3_monitor import balance, monitor_targets

    targets = monitor_targets(dict(frames=80, onset_frame=31))
    assert targets[:, 0].tolist() == [0, 1, 1, 1, 1]
    assert targets[:, 1].tolist() == [1, 1, 1, 1, 0]
    success = monitor_targets(dict(frames=48, onset_frame=None))
    sequences = [dict(y=t[:, 0], valid=t[:, 1].bool()) for t in (targets, success)]
    balance(sequences)
    assert sequences[0]["weights"].tolist() == pytest.approx([0.5, 1/3, 1/3, 1/3, 0])
    assert sequences[1]["weights"].tolist() == [0.25, 0.25, 0]


def test_monitor_tied_threshold_and_misses():
    from cv_final_project.task3_monitor import alert_threshold, monitor_metrics

    onsets = {str(i): None for i in range(20)}
    onsets.update(recovered=1.0, late=4.0)
    windows = [(str(i), 15, 0, 0.0) for i in range(20)]
    windows.extend([("recovered", 15, 0, 0.0), ("recovered", 31, 1, 0.0),
                    ("late", 15, 0, 0.0)])
    scores = np.array([0.9] + [0.5] * 19 + [0.7, 0.8, 0.1])
    threshold = alert_threshold(windows, scores, onsets)
    assert threshold > 0.5
    m, events, _ = monitor_metrics(windows, scores, onsets, threshold)
    assert m["success_false_alarm_rate"] == 0.05
    assert m["coverage"] == m["pre_onset_alarm_rate"] == 0.5
    assert m["strict_coverage"] == 0
    assert m["restricted_delay_3s"] == pytest.approx((0.55 + 3) / 2)
    assert events["late"]["delay"] is None


@pytest.mark.parametrize("horizon", [None, 32])
def test_monitor_fit_and_label_binding(tmp_path, horizon, monkeypatch):
    manifest = cache(tmp_path)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    labels = []
    for row in rows:
        row["video_sha256"] = row["episode_id"]
        if row["first_success_frame"] is None:
            labels.append(dict(row, onset=1.51, onset_frame=31, outcome="failure"))
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    annotations = tmp_path / "labels.jsonl"
    annotations.write_text("".join(json.dumps(row) + "\n" for row in labels))
    common = ["--manifest", str(manifest), "--wandb", "disabled", "--labels", str(annotations)]
    if horizon is not None:
        common.extend(["--horizon-frames", str(horizon)])
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import task3_monitor_audit as audit

    fit, test = tmp_path / "vjepa-gru-1", tmp_path / "vjepa-gru-1-test"
    main(["fit", *common, "--output", str(fit), "--device", "cpu", "--encoder", "vjepa2",
          "--backbone", "gru", "--weight", "1", "--width", "8", "--epochs", "1", "--depth", "2",
          "--target", "monitor"])
    selected = json.loads((fit / "selection.json").read_text())
    config = selected["config"]
    plan = dict(target="monitor", monitor_smoke=False, horizon_frames=horizon,
                git=config["git_commit"], vjepa=dict(sha256=config["manifest_hash"]),
                labels_sha256=config["labels_sha256"], widths={"gru": 8})
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr(audit, "variants", lambda *_: [("vjepa", "gru", 1)])
    argv = ["audit", str(tmp_path), str(manifest), str(annotations)]
    monkeypatch.setattr(sys, "argv", [*argv, "--freeze-selections"])
    audit.main()
    main(["test", *common, "--output", str(test), "--fit", str(fit)])
    monkeypatch.setattr(sys, "argv", argv)
    audit.main()
    metrics = json.loads((test / "metrics.json").read_text())
    assert metrics["threshold"] == selected["thresholds"]["model"]
    assert metrics["successes"] == metrics["failures"] == 1
    assert metrics["windows"] == (9 if horizon is None else 7)
    assert metrics["positives"] == 4
    if horizon:
        assert metrics["future_2_pairs"] == 7
        assert metrics["preonset_positives"] == 1
        assert len((test / "active_predictions.csv").read_text().splitlines()) == 10
    annotations.write_text(annotations.read_text().replace("1.51", "1.52"))
    with pytest.raises(ValueError, match="changed monitor labels"):
        main(["test", *common, "--output", str(tmp_path / "changed"), "--fit", str(fit)])


def test_monitor_excludes_unresolved_and_preserves_decimal_frame_ties(tmp_path):
    from cv_final_project.task3_monitor import monitor_rows

    rows = [dict(episode_id=str(i), scene_id=i, split="train", video_sha256=str(i),
                 frames=521, fps=20, ever_success=False) for i in range(2)]
    labels = [dict(rows[0], onset=4.15, onset_frame=83, outcome="failure"),
              dict(rows[1], onset=None, onset_frame=None, outcome="ambiguous")]
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in labels))
    assert monitor_rows(rows, path) == [dict(rows[0], onset=4.15, onset_frame=83)]
    with pytest.raises(ValueError, match="identity"):
        monitor_rows([dict(rows[0], video_sha256="wrong"), rows[1]], path)


def test_reset_monitor_reuses_one_score_even_with_dropout(tmp_path):
    from cv_final_project.task3_train import Forecaster

    rows = inventory(cache(tmp_path))
    for r in rows:
        r.update(frame_source="reset", onset_frame=None if r["ever_success"] else 31)
        np.savez(r["path"], embeddings=np.ones((1, 1024), dtype=np.float32))
    sequences, _ = load_split(rows, "train", "monitor")
    assert [len(s["x"]) for s in sequences] == [5, 6]
    model = Forecaster(dict(backbone="mlp", hidden_dim=16, dropout=.5), 1, 0, .001,
                       target="monitor", static=True).cpu()

    class Capture:
        def step(self, batch, logits, future, *args, **kwargs):
            assert future is None
            return logits

    torch.manual_seed(2026)
    x = torch.randn(3, 6, 1024, device="cpu")
    scores = model.step({"x": x}, Capture())
    assert scores.shape == (3, 6)
    assert torch.equal(scores, scores[:, :1].expand_as(scores))
    np.savez(rows[0]["path"], embeddings=x[0].numpy())
    with pytest.raises(ValueError, match="one reset"):
        load_split(rows, "train", "monitor")


def test_forecast_boundary_and_lead():
    from cv_final_project.task3_monitor import forecast_metrics, monitor_targets

    target = monitor_targets(dict(frames=64, onset_frame=31, horizon_frames=16))
    assert target.tolist() == [[1, 1], [1, 1], [1, 1], [1, 0]]
    onsets = {"success": None, "early": 1.551, "exact": 1.55, "late": .75, "miss": 1.0}
    windows = [(e, 15, int(t is not None and t <= 1.55), 0.) for e, t in onsets.items()]
    metrics, events, _ = forecast_metrics(windows, [0., 1., 1., 1., 0.], onsets, .5, 16)
    assert [metrics[k] for k in ("too_early", "timely", "late", "missed")] == [1] * 4
    assert events["exact"]["lead"] == .8
    assert metrics["preonset_windows"] == 4
    assert metrics["preonset_positives"] == 2


def test_static_rounding_cannot_change_alarm(monkeypatch):
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from task3_monitor_audit import check_static

    windows = [("episode", 15, 0, .4473113715648651), ("episode", 31, 0, .44731131196022034)]
    check_static(windows, .45237)
    with pytest.raises(ValueError, match="alarm"):
        check_static(windows, .44731135)
    with pytest.raises(ValueError, match="alarm"):
        check_static(windows + [("episode", 47, 0, .4473)], .45237)
