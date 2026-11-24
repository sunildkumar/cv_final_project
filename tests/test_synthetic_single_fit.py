import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project import synthetic_single_fit


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def manifests(tmp_path):
    source, cache = ({"schema_version": 1, "records": []} for _ in range(2))
    for index, split in enumerate(("train", "train", "test")):
        sample_id = f"{split}/{index}"
        identity = {"sample_id": sample_id, "trajectory_id": f"trajectory-{index}", "split": split}
        timing = {"observed_clip_ranges": [[0, 63], [9, 72]], "cutoff_frame": 72}
        geometry = {"fps": 9, "width": 81, "height": 41}
        observed_sha = _digest(f"observed-{index}")
        future_sha = _digest(f"future-{index}")
        source["records"].append({
            **identity, **timing, "target_frame": 99, "target_xy": [20.0 + index, 30.0 - index],
            "observed": {
                **geometry, "sha256": observed_sha, "path": f"{split}/observed/{index}.mkv",
                "frame_offset": 0, "frame_count": 73,
            },
            "future": {
                **geometry, "sha256": future_sha, "path": f"{split}/future/{index}.mkv",
                "frame_offset": 73, "frame_count": 64,
            },
        })
        filename = f"{index}.npz"
        cache["records"].append({
            **identity, **timing, "file": filename, "observed_sha256": observed_sha,
            "future_sha256": future_sha, "observed_window_sha256": _digest(f"window-{index}"),
            "latest_clip_sha256": _digest(f"clip-{index}"),
        })
        # Full-split metadata must validate, but S4 must never open the held-out payload.
        if split == "train":
            np.savez(
                tmp_path / filename,
                observed_embeddings=np.asarray([[-0.2, 0.3, 0.4], [0.2, -0.4, 0.6]], np.float32),
                future_embeddings=np.asarray([[0.1, -0.3, 0.8]], np.float32),
                future_mask=np.asarray([True]),
                future_clip_ranges=np.asarray([[73, 136]]),
                sample_id=np.asarray(sample_id),
                observed_clip_ranges=np.asarray(timing["observed_clip_ranges"]),
                cutoff_frame=np.asarray(timing["cutoff_frame"]),
            )
    source_path, cache_path = tmp_path / "source.json", tmp_path / "cache.json"
    source_path.write_text(json.dumps(source))
    cache["source_manifest_sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    cache_path.write_text(json.dumps(cache))
    return source_path, cache_path


def _cli(manifests, output, *flags):
    source, cache = manifests
    return synthetic_single_fit.main([
        "--source-manifest", str(source), "--cache-manifest", str(cache), "--output", str(output),
        *flags,
    ])


def test_all_models_fit_same_train_example_and_reload(tmp_path, manifests):
    output = tmp_path / "fit"
    assert _cli(manifests, output, "--train-index", "1") == 0
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "passed"
    assert report["sample"]["sample_id"] == "train/1"
    assert report["target_xy_px"] == pytest.approx([21.0, 29.0])
    assert report["observed_shape"] == [1, 2, 3]
    assert report["future_shape"] == [1, 1, 3]
    assert report["source_manifest_sha256"] == hashlib.sha256(manifests[0].read_bytes()).hexdigest()
    assert report["cache_manifest_sha256"] == hashlib.sha256(manifests[1].read_bytes()).hexdigest()
    assert len(report["models"]) == 4
    for result in report["models"].values():
        assert result["status"] == "passed"
        assert result["final"]["xy_error_px"] <= report["config"]["tolerance_px"]
        assert 1 <= result["steps"] <= report["config"]["max_steps"]
        assert result["steps"] == result["finite_gradient_steps"]
        assert result["reload_exact"] and (output / result["checkpoint"]).is_file()
    joint = report["models"]["future_embedding_gru"]
    gru = report["models"]["causal_gru"]
    assert joint["initial"]["prediction_xy_normalized"] == gru["initial"]["prediction_xy_normalized"]
    assert joint["final"]["aux_mse"] < joint["initial"]["aux_mse"]
    assert sorted(joint["aux_gradient_norms"]) == ["backbone", "head"]
    assert all(value > 0 for value in joint["aux_gradient_norms"].values())


def test_step_cap_failure_retains_diagnostics_and_returns_nonzero(tmp_path, manifests):
    output = tmp_path / "fit"
    options = ("--max-steps", "1", "--tolerance-px", "1e-12")
    assert _cli(manifests, output, *options) == 1
    report_path = output / "report.json"
    original = report_path.read_bytes()
    report = json.loads(original)
    assert report["status"] == "failed"
    assert len(report["models"]) == 4
    for result in report["models"].values():
        assert result["status"] == "failed"
        assert "step cap" in result["failure"]
        assert result["steps"] == result["finite_gradient_steps"] == 1
        assert result["final"]["xy_error_px"] > report["config"]["tolerance_px"]
        assert not result["reload_exact"]
    assert list(output.glob("*.pt")) == []
    with pytest.raises(SystemExit) as error:
        _cli(manifests, output, *options)
    assert error.value.code == 2
    assert report_path.read_bytes() == original


def test_unavailable_train_index_reports_failure(tmp_path, manifests):
    output = tmp_path / "fit"
    assert _cli(manifests, output, "--train-index", "2") == 1
    report = json.loads((output / "report.json").read_text())
    assert "outside the 2 eligible examples" in report["failure"]
    assert report["models"] == {}


def test_future_loss_excludes_padded_pairs():
    prediction = torch.tensor([[[1.0, 3.0], [50.0, 50.0]]], device="cpu", requires_grad=True)
    target = torch.tensor([[[2.0, 5.0], [float("nan"), float("nan")]]], device="cpu")
    mask = torch.tensor([[True, False]], device="cpu")
    loss = synthetic_single_fit._masked_future_mse(prediction, target, mask)
    assert loss.item() == 2.5
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[[-1.0, -2.0], [0.0, 0.0]]], device="cpu"))
