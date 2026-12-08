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
