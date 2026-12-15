"""Actual CPU optimizer/checkpoint contracts; fake features are not model evidence."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.libero_event_data import EventDataset
from cv_final_project.libero_protocol import MODELS, bind, read_json
from cv_final_project.libero_train import (
    average_precision, event_metrics, fit_all, fit_one, losses, new_model, seal, single_video,
    test_all as evaluate_selections,
)
from cv_final_project.video.collection import write_json


@pytest.fixture(autouse=True)
def cpu_execution():
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    with torch.device("cpu"):
        yield
    torch.set_num_threads(previous_threads)
    torch.use_deterministic_algorithms(previous_determinism)


def test_ap_groups_ties_and_macro_weights_tasks_equally():
    assert average_precision([1, 0, 1], [1, 1, 1]) == pytest.approx(2/3)
    assert average_precision([1, 0, 1], [3, 2, 1]) == pytest.approx(5/6)
    m = event_metrics([1, 0, 1, 0, 0], [2, 1, 0, 0, 0], [0, 0, 1, 1, 1])
    assert m["macro_task_average_precision"] == pytest.approx((1 + 1/3)/2)
    with pytest.raises(ValueError, match="positive and negative"):
        event_metrics([0, 0], [1, 2], [0, 0])


def test_masked_labels_do_not_affect_loss_or_gradients():
    model = torch.nn.Linear(2, 1)
    class Adapter(torch.nn.Module):
        def forward(self, x):
            return model(x[:, -1]).squeeze(-1)
    batch = {"observed_embeddings": torch.randn(3, 1, 2, device="cpu"),
             "label": torch.tensor([1., 0., 0.]), "supervised": torch.tensor([True, False, False]),
             "future_mask": torch.zeros(3, 1, dtype=torch.bool)}
    _, before, _, n, _ = losses(Adapter(), batch, False)
    before_grad = torch.autograd.grad(before, model.weight)[0]
    batch["label"][1:] = 1
    _, after, _, _, _ = losses(Adapter(), batch, False)
    after_grad = torch.autograd.grad(after, model.weight)[0]
    assert n == 1 and torch.equal(before, after) and torch.equal(before_grad, after_grad)


def test_budget_only_masks_primary_training_labels(event_bundles):
    _, bundle = event_bundles
    small, full = EventDataset(bundle, "train", "10"), EventDataset(bundle, "train", "100")
    assert len(small) == len(full)
    assert sum(bool(x["supervised"]) for x in small) < sum(bool(x["supervised"]) for x in full)
    for a, b in zip(small, full):
        assert torch.equal(a["observed_embeddings"], b["observed_embeddings"])
        assert torch.equal(a["future_embeddings"], b["future_embeddings"])
        assert torch.equal(a["future_mask"], b["future_mask"])


def test_validated_cpu_features_are_read_once_per_fit(event_bundles):
    _, bundle = event_bundles
    data = EventDataset(bundle, "train")
    calls = []
    original = data.base._arrays
    def counted(row):
        calls.append(row)
        return original(row)
    data.base._arrays = counted
    first, second = data[0], data[0]
    assert len(calls) == 1 and first is second
    assert first["observed_embeddings"].device.type == "cpu"


def test_auxiliary_only_batch_does_not_update_event_head_or_use_labels(release_protocol):
    _, path, _ = release_protocol
    protocol = read_json(path)
    torch.manual_seed(2026)
    baseline = new_model("causal_gru", protocol, 8, 2)
    torch.manual_seed(2026)
    joint = new_model("future_embedding_gru", protocol, 8, 2)
    assert all(torch.equal(v, joint.baseline.state_dict()[k]) for k, v in baseline.state_dict().items())
    batch = {"observed_embeddings": torch.randn(3, 2, 8), "label": torch.ones(3),
             "supervised": torch.zeros(3, dtype=torch.bool), "future_mask": torch.ones(3, 2, dtype=torch.bool),
             "future_embeddings": torch.randn(3, 2, 8)}
    _, primary, auxiliary, nl, nf = losses(joint, batch, True)
    assert nl == 0 and nf == 6 and primary.item() == 0
    (primary + .1 * auxiliary).backward()
    assert all(p.grad is None for p in joint.baseline.event_head.parameters())
    assert sum(p.grad.abs().sum().item() for p in joint.baseline.gru.parameters()) > 0
    batch["future_mask"][:] = False
    _, primary, auxiliary, nl, nf = losses(joint, batch, True)
    assert nl == nf == 0 and primary.item() == auxiliary.item() == 0


def test_final_synthetic_sizes_support_real_embedding_contract():
    protocol = read_json(Path(__file__).resolve().parents[1] / "configs/libero-grouped-v1.json")
    for name in MODELS:
        torch.manual_seed(2026)
        model = new_model(name, protocol, 1024, 3).to("cpu")
        batch = {"observed_embeddings": torch.randn(2, 2, 1024), "label": torch.tensor([0., 1.]),
                 "supervised": torch.ones(2, dtype=torch.bool), "future_mask": torch.ones(2, 3, dtype=torch.bool),
                 "future_embeddings": torch.randn(2, 3, 1024)}
        logits, primary, auxiliary, nl, _ = losses(model, batch, name == "future_embedding_gru")
        assert logits.shape == (2,) and nl == 2
        (primary + .1 * auxiliary).backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_actual_cpu_gate_twelve_fits_sealed_test_and_resume(event_bundles, tmp_path):
    gate_bundle, full_bundle = event_bundles
    gate_root = tmp_path / "single-fit"
    report = single_video(gate_bundle, gate_root, tracking="disabled")
    assert report["passed"] and all(r["exact_reload"] for r in report["results"])
    assert all(r["max_probability_error"] <= .1 for r in report["results"])
    assert all(r["bce"] < r["initial_bce"] for r in report["results"])
    joint = next(r for r in report["results"] if r["model"] == "future_embedding_gru")
    assert joint["future_mse"] < joint["initial_future_mse"]
    assert all(joint["auxiliary_gradient_checks"].values())
    fits = tmp_path / "fits"
    selection = fit_all(full_bundle, gate_root / "report.json", fits, tracking="disabled")
    assert len(selection["rows"]) == 12
    assert fit_all(full_bundle, gate_root / "report.json", fits, tracking="disabled", resume=True) == selection
    # Change valid-shaped embeddings without editing their cache manifest.
    for split in ("train", "validation", "test"):
        dataset = EventDataset(full_bundle, split)
        payload = dataset.base._rows[-1]["file"]
        original = payload.read_bytes()
        with np.load(payload, allow_pickle=False) as archive:
            arrays = dict(archive.items())
        arrays["observed_embeddings"] = arrays["observed_embeddings"] + 1
        np.savez_compressed(payload, **arrays)
        with pytest.raises(ValueError, match="payload checksum mismatch"):
            dataset[len(dataset) - 1]
        with pytest.raises(ValueError, match="payload checksum mismatch"):
            if split == "test":
                evaluate_selections(full_bundle, fits / "selection.json",
                                    tmp_path / "corrupt-test", tracking="disabled")
            else:
                fit_all(full_bundle, gate_root / "report.json", fits, tracking="disabled", resume=True)
        assert not (tmp_path / "corrupt-test").exists()
        payload.write_bytes(original)
    result = evaluate_selections(full_bundle, fits / "selection.json", tmp_path / "evaluation", tracking="disabled")
    assert len(result["comparisons"]) == 12 and set(result["task_prior_baselines"]) == {"10", "25", "100"}
    assert all(np.isfinite(r["metrics"]["macro_task_average_precision"]) for r in result["comparisons"])
    assert (tmp_path / "evaluation/comparison.md").exists()
    # Alter one already-selected checkpoint: fail before any test dataset opens.
    (fits / selection["rows"][0]["checkpoint"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after binding"):
        evaluate_selections(full_bundle, fits / "selection.json", tmp_path / "must-not-exist", tracking="disabled")
    assert not (tmp_path / "must-not-exist").exists()


def test_partial_cache_is_rejected_before_training(event_bundles, tmp_path):
    _, full = event_bundles
    bundle = read_json(full)
    path = Path(bundle["caches"][0])
    report = read_json(path)
    report["windows"].pop()
    report["cached_windows"] -= 1
    write_json(path, report)
    with pytest.raises(ValueError, match="partial"):
        bind(Path(bundle["source"]).parent, bundle["caches"], tmp_path / "bad")
    with pytest.raises(ValueError, match="changed"):
        EventDataset(full, "train")


def test_parallel_fit_resume_cannot_rename_an_active_attempt(tmp_path):
    root = tmp_path / "fits"
    (root / ".fit.lock").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        fit_all(tmp_path / "unused-bundle", tmp_path / "unused-gate", root, resume=True, tracking="disabled")



def test_independent_fits_seal_before_test_cache_is_present(event_bundles, tmp_path):
    gate_bundle, full_bundle = event_bundles
    report_dir = tmp_path / "fit-gate"
    single_video(gate_bundle, report_dir, tracking="disabled")
    gate = report_dir / "report.json"
    full = read_json(full_bundle)
    train, validation, held_out = map(Path, full["caches"])
    fit_root = tmp_path / "train-bound"
    # Hide the held-out features entirely while fitting and sealing.
    hidden = held_out.parent.with_name("hidden-test")
    held_out.parent.rename(hidden)
    bind(tmp_path / "full-stage", [train, validation], fit_root, fit_only=True, portable=True)
    fit_bundle = fit_root / "bundle.json"
    # Relocating the bundle and its referenced files as a directory tree keeps it valid.
    from shutil import copytree
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    for path in (tmp_path / "full-stage", train.parent, validation.parent, fit_root):
        copytree(path, relocated / path.name)
    (relocated / "protocol.json").write_bytes((tmp_path / "protocol.json").read_bytes())
    worker_bundle = relocated / fit_root.name / "bundle.json"
    assert worker_bundle.read_bytes() == fit_bundle.read_bytes()
    assert len(EventDataset(worker_bundle, "train")) == len(EventDataset(fit_bundle, "train"))
    distributed = tmp_path / "distributed-fits"
    for budget in ("10", "25", "100"):
        for model in MODELS:
            worker_root = relocated / "fits"
            fit_one(worker_bundle, gate, worker_root, model, budget, tracking="disabled")
    worker_root.rename(distributed)
    selection_path = distributed / "sealed.json"
    opened = seal(fit_bundle, distributed, selection_path)
    assert len(opened["rows"]) == 12
    with pytest.raises(FileNotFoundError):
        evaluate_selections(full_bundle, selection_path, tmp_path / "too-soon",
                            tracking="disabled", fit_bundle_path=fit_bundle)
    hidden.rename(held_out.parent)
    with pytest.raises(ValueError, match="complete twelve-fit frozen selection"):
        evaluate_selections(full_bundle, selection_path, tmp_path / "wrong-identity", tracking="disabled")
    results = evaluate_selections(full_bundle, selection_path, tmp_path / "held-out",
                                  tracking="disabled", fit_bundle_path=fit_bundle)
    assert len(results["comparisons"]) == 12
