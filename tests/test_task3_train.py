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
