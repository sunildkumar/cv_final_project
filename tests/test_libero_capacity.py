"""Validation-only capacity plans and comparable fit monitoring on CPU."""

import json
from pathlib import Path

import pytest

from cv_final_project.libero_capacity import capacity_root, read_capacity_plan
from cv_final_project.libero_protocol import bind, read_json
from cv_final_project.video.collection import digest, write_json


def plan_for(path, protocol_path, *, sizes="current", monitor_every=3):
    write_json(path, {"schema_version": 1, "variant": "monitored-current",
                      "protocol_sha256": digest(protocol_path), "basis": "Matched current-size control.",
                      "model_sizes": sizes, "monitor_every": monitor_every})
    return path


def test_capacity_plan_pins_existing_protocol_and_matched_gru_shapes(release_protocol, tmp_path):
    _, protocol_path, _ = release_protocol
    protocol = read_json(protocol_path)
    path = plan_for(tmp_path / "capacity.json", protocol_path)
    plan = read_capacity_plan(path, protocol, digest(protocol_path))
    assert plan["model_sizes"] == protocol["model_sizes"]
    assert plan["sha256"] == digest(path)
    assert capacity_root(tmp_path, plan).name.startswith("monitored-current-")
    with pytest.raises(ValueError, match="frozen dataset protocol"):
        read_capacity_plan(path, protocol, "bad-checksum")

    mismatched = {**protocol["model_sizes"], "causal_gru": [12, 2]}
    plan_for(path, protocol_path, sizes=mismatched)
    with pytest.raises(ValueError, match="GRUs must share"):
        read_capacity_plan(path, protocol, digest(protocol_path))
    plan_for(path, protocol_path, monitor_every=True)
    with pytest.raises(ValueError, match="cadence"):
        read_capacity_plan(path, protocol, digest(protocol_path))


@pytest.mark.parametrize(("sizes", "parameters", "auxiliary"), [
    ([[312, 4], [448, 4], [448, 4], [224, 6]],
     [615129, 5602241, 6056001, 2667841], 453760),
    ([[432, 5], [592, 5], [592, 5], [296, 7]],
     [1193505, 11299505, 11771697, 5252521], 472192),
])
def test_proposed_production_sizes_increase_both_width_and_depth(sizes, parameters, auxiliary):
    torch = pytest.importorskip("torch")
    from cv_final_project.libero_train import MODELS, new_model

    path = Path(__file__).resolve().parents[1] / "configs/libero-grouped-v1.json"
    protocol = read_json(path)
    plan = {"model_sizes": dict(zip(MODELS, sizes, strict=True))}
    with torch.device("cpu"):
        built = [new_model(name, protocol, 1024, 3, capacity=plan) for name in MODELS]
    assert [sum(p.numel() for p in model.parameters()) for model in built] == parameters
    assert parameters[2] - parameters[1] == auxiliary
    for name, (width, depth) in plan["model_sizes"].items():
        baseline_width, baseline_depth = protocol["model_sizes"][name]
        assert width > baseline_width and depth > baseline_depth


@pytest.mark.parametrize("expand", [False, True], ids=["current-control", "joint-expansion"])
def test_capacity_fit_reuses_caches_and_monitors_without_held_out_access(event_bundles, tmp_path, expand):
    torch = pytest.importorskip("torch")
    from cv_final_project.libero_train import fit_one, restore, seal, single_video

    gate_bundle, full_bundle = event_bundles
    full = read_json(full_bundle)
    train, validation, held_out = map(Path, full["caches"])
    fit_root = tmp_path / "fit-bound"
    bind(tmp_path / "full-stage", [train, validation], fit_root, fit_only=True)
    protocol = read_json(full["protocol"])
    sizes = ({name: [width + 4, depth + 1] for name, (width, depth) in protocol["model_sizes"].items()}
             if expand else "current")
    path = plan_for(tmp_path / "capacity.json", Path(full["protocol"]), sizes=sizes)
    identity = read_capacity_plan(path, protocol, full["protocol_sha256"])
    epochs = read_json(full["protocol"])["training"]["epochs"]
    assert epochs == 2
    gate_dir = tmp_path / "qualified"
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    try:
        with torch.device("cpu"):
            gate = single_video(gate_bundle, gate_dir, tracking="disabled", capacity_plan=path)
            assert gate["passed"] and gate["capacity"] == identity
            gate_path = gate_dir / "report.json"
            fits = tmp_path / "fits"
            with pytest.raises(ValueError, match="train/validation-only bundle"):
                fit_one(full_bundle, gate_path, fits, "future_embedding_gru", "10",
                        tracking="disabled", capacity_plan=path)
            # Simulate a still-running test encode worker.
            held_out.parent.rename(tmp_path / "hidden-test")
            fit_bundle = fit_root / "bundle.json"
            with pytest.raises(ValueError, match="differs from the qualified"):
                fit_one(fit_bundle, gate_path, fits, "current_clip_mlp", "10", tracking="disabled")
            report = fit_one(fit_bundle, gate_path, fits, "current_clip_mlp", "10",
                             tracking="disabled", capacity_plan=path)
            assert fit_one(fit_bundle, gate_path, fits, "current_clip_mlp", "10",
                           tracking="disabled", capacity_plan=path, resume=True) == report
            location = capacity_root(fits, identity) / "labels-10/current_clip_mlp"
            with pytest.raises(ValueError, match="validation-only"):
                seal(fit_bundle, capacity_root(fits, identity), tmp_path / "selection.json")
            _, checkpoint = restore(location / report["checkpoint"], "cpu")
            assert checkpoint["capacity"] == report["capacity"] == identity
            assert report["auxiliary_parameters"] == 0
            assert report["primary_parameters"] == report["parameters"]
            curve = location / report["monitoring"]["curve"]
            steps = [json.loads(line) for line in curve.read_text().splitlines()]
            assert [step["step"] for step in steps] == [1, 2]
            assert "train_eval/macro_task_ap" not in steps[0]
            assert "train_eval/macro_task_ap" in steps[-1]
            expected = min(steps, key=lambda r: (-r["validation/macro_task_ap"], r["validation/macro_task_bce"]))
            assert report["best_epoch"] == expected["step"] == checkpoint["epoch"]
            selected = report["monitoring"]["selected"]
            assert selected["train"]["windows"] == report["training_labelled_windows"] < report["training_windows"]
            assert selected["validation"]["windows"] == report["validation_supervised_windows"]
            for split in ("train", "validation"):
                assert all(0 < task["positives"] < task["windows"] for task in selected[split]["per_task"].values())
            curve.write_text(curve.read_text() + "{}\n")
            with pytest.raises(ValueError, match="curve has changed"):
                fit_one(fit_bundle, gate_path, fits, "current_clip_mlp", "10",
                        tracking="disabled", capacity_plan=path, resume=True)
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)


def test_each_capacity_model_uses_its_own_gate(event_bundles, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from cv_final_project import libero_train as training

    gate_bundle, full_bundle = event_bundles
    full = read_json(full_bundle)
    train, validation, _ = map(Path, full["caches"])
    fit_root = tmp_path / "fit-bound"
    bind(tmp_path / "full-stage", [train, validation], fit_root, fit_only=True)
    fit_bundle = fit_root / "bundle.json"
    plan = plan_for(tmp_path / "capacity.json", Path(full["protocol"]))
    fit_output = tmp_path / "fits"
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    try:
        with torch.device("cpu"):
            original = training._qualify_single_video_model
            seen = []

            def model_gate(bundle, output, name, *args):
                seen.append(name)
                if name == "causal_transformer":
                    raise FloatingPointError("fixture failure for one architecture")
                return original(bundle, output, name, *args)

            monkeypatch.setattr(training, "_qualify_single_video_model", model_gate)
            failed_dir = tmp_path / "gate-transformer"
            with pytest.raises(FloatingPointError, match="fixture failure"):
                training.single_video(gate_bundle, failed_dir, tracking="disabled",
                                      model="causal_transformer", capacity_plan=plan)
            failed_report = read_json(failed_dir / "report.json")
            assert failed_report["qualified_model"] == "causal_transformer"
            assert failed_report["passed"] is False
            assert failed_report["results"][0]["error"]["type"] == "FloatingPointError"
            assert read_json(failed_dir / "causal_transformer/report.json") == failed_report["results"][0]
            with pytest.raises(ValueError, match="passing, matching"):
                training.fit_one(fit_bundle, failed_dir / "report.json", fit_output, "causal_transformer", "10",
                                 tracking="disabled", capacity_plan=plan)

            mlp_dir = tmp_path / "gate-mlp"
            training.main(["single-video", "--bundle", str(gate_bundle), "--output", str(mlp_dir),
                           "--tracking", "disabled", "--capacity-plan", str(plan), "--model", "current_clip_mlp"])
            mlp_report = mlp_dir / "report.json"
            mlp = read_json(mlp_report)
            assert mlp["passed"] and mlp["qualified_model"] == "current_clip_mlp"
            assert [r["model"] for r in mlp["results"]] == ["current_clip_mlp"]
            assert set(p.name for p in mlp_dir.iterdir()) == {"report.json", "current_clip_mlp"}
            assert seen == ["causal_transformer", "current_clip_mlp"]
            with pytest.raises(ValueError, match="does not qualify the requested model"):
                training.fit_one(fit_bundle, mlp_report, fit_output, "future_embedding_gru", "10",
                                 tracking="disabled", capacity_plan=plan)

            invalid_gate = tmp_path / "invalid-gate.json"
            write_json(invalid_gate, {**mlp, "identity": {**mlp["identity"], "git_commit": "different"}})
            with pytest.raises(ValueError, match="code changed since qualification"):
                training.fit_one(fit_bundle, invalid_gate, fit_output, "current_clip_mlp", "10",
                                 tracking="disabled", capacity_plan=plan)
            write_json(invalid_gate, {**mlp, "results": [{**mlp["results"][0], "bce": 1.0}]})
            with pytest.raises(ValueError, match="does not meet the fit and reload checks"):
                training.fit_one(fit_bundle, invalid_gate, fit_output, "current_clip_mlp", "10",
                                 tracking="disabled", capacity_plan=plan)
            different_plan = plan_for(tmp_path / "other-capacity.json", Path(full["protocol"]), monitor_every=4)
            with pytest.raises(ValueError, match="differs from the qualified"):
                training.fit_one(fit_bundle, mlp_report, fit_output, "current_clip_mlp", "10",
                                 tracking="disabled", capacity_plan=different_plan)
            result = training.fit_one(fit_bundle, mlp_report, fit_output, "current_clip_mlp", "10",
                                      tracking="disabled", capacity_plan=plan)
            assert result["gate_report_sha256"] == digest(mlp_report)

            future_dir = tmp_path / "gate-auxiliary"
            gate = training.single_video(gate_bundle, future_dir, tracking="disabled",
                                         model="future_embedding_gru", capacity_plan=plan)
            assert gate["passed"] and gate["results"][0]["auxiliary_gradient_checks"] == {
                "backbone": True, "future_head": True}
            assert seen == ["causal_transformer", "current_clip_mlp", "future_embedding_gru"]
            write_json(invalid_gate, {**gate, "results": [{**gate["results"][0],
                                                           "auxiliary_gradient_checks": {"backbone": True}}]})
            with pytest.raises(ValueError, match="does not meet the auxiliary checks"):
                training.fit_one(fit_bundle, invalid_gate, fit_output, "future_embedding_gru", "10",
                                 tracking="disabled", capacity_plan=plan)
            result = training.fit_one(fit_bundle, future_dir / "report.json", fit_output, "future_embedding_gru", "10",
                                      tracking="disabled", capacity_plan=plan)
            assert result["auxiliary_parameters"] > 0
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)
