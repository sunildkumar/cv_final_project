import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matching_rgb_endpoints_and_exact_label_parser():
    script = load_script("bottle-qwen")
    frames = np.zeros((16, 256, 256, 3), dtype=np.uint8)
    frames[:, 0, 0, 0] = np.arange(16)
    video = script.input_for("same prompt", "video", frames)
    image = script.input_for("same prompt", "image", frames)
    pixels, metadata = video["multi_modal_data"]["video"]
    assert video["prompt"] == image["prompt"] == "same prompt"
    assert pixels[:, 0, 0, 0].tolist() == list(range(16))
    np.testing.assert_array_equal(image["multi_modal_data"]["image"], pixels[-1])
    assert metadata["fps"] == 20
    assert metadata["frames_indices"] == list(range(16))
    assert metadata["do_sample_frames"] is False
    assert script.parse("fail") == "fail"
    assert script.parse(" fail") is None
    assert script.parse("Fail") is None
    with pytest.raises(ValueError, match="16 exact"):
        script.input_for("same prompt", "video", frames[:-1])


def test_invalid_and_timeout_stay_in_primary_denominator(tmp_path):
    script = load_script("summarize-bottle-qwen")
    rows = [{"position": position} for position in range(3)]
    responses = [
        {
            "status": "valid", "raw": "continue", "prediction": "continue", "finish_reason": "stop",
            "completion_token_ids": [9252, 248046], "visual_tokens": 512, "prompt_tokens": 686,
        },
        {"status": "invalid", "raw": "", "prediction": None, "visual_tokens": 512, "prompt_tokens": 686},
        {"status": "timeout", "raw": None, "prediction": None},
    ]
    (tmp_path / "responses.jsonl").write_text(
        "".join(json.dumps({**row, **response, "latency_seconds": 1}) + "\n"
                for row, response in zip(rows, responses, strict=True))
    )
    (tmp_path / "finish.json").write_text(json.dumps(
        {"valid": 1, "invalid": 1, "timeout": 1, "elapsed_seconds": 3}
    ))
    prediction, audit, _ = script.read_ledger(tmp_path, rows, "video")
    assert audit["prediction_counts"] == {"continue": 1}
    assert audit["visual_and_total_prompt_token_counts"] == {"512/686": 1}
    assert audit["valid_responses_with_atypical_token_termination"] == 0
    assert prediction.tolist() == [0, 3, 3]
    matrix = script.scene_confusion(prediction, np.array([0, 1, 2]), np.array([0, 0, 0]), 1)
    _, recall, f1 = script.ratios(matrix.sum(axis=0))
    assert recall.tolist() == [1, 0, 0]
    assert f1 == pytest.approx(1 / 3)
    rows[0]["position"] = 99
    with pytest.raises(ValueError, match="membership mismatch"):
        script.read_ledger(tmp_path, rows, "video")



@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"status": "invalid", "prediction": None}, "Inconsistent raw and parsed response"),
        ({"visual_tokens": 64}, "mismatch for visual_tokens"),
        ({"completion_token_ids": [17854, 248046]}, "mismatch for completion_token_ids"),
    ],
)
def test_ledger_rejects_status_or_token_inconsistency(tmp_path, overrides, error):
    script = load_script("summarize-bottle-qwen")
    row = {"position": 0}
    ledger = {
        **row, "status": "valid", "prediction": "continue", "raw": "continue",
        "completion_token_ids": [9252, 248046], "finish_reason": "stop",
        "visual_tokens": 512, "prompt_tokens": 686, "latency_seconds": 1,
        **overrides,
    }
    (tmp_path / "responses.jsonl").write_text(json.dumps(ledger) + "\n")
    (tmp_path / "finish.json").write_text(json.dumps(
        {"valid": 1, "invalid": 0, "timeout": 0, "elapsed_seconds": 1}
    ))
    with pytest.raises(ValueError, match=error):
        script.read_ledger(tmp_path, [row], "video")


def test_scoring_rejects_same_cohort_arm_and_runtime_relabel(tmp_path):
    script = load_script("summarize-bottle-qwen")
    result = tmp_path / "result"
    result.mkdir()
    revision = script.REVISIONS["4B"]
    (result / "provenance.json").write_text(json.dumps(
        {
            "phase": "validation", "checkpoint": "Qwen/Qwen3.5-4B", "revision": revision,
            "mode": "video", "manifest_sha256": "manifest", "source": "source", "gpu": "GPU-123",
            "prompt_sha256": "a3a70ea7fe5cfcb334e67d7767168b97c268439f99650608e7976ea6d147bd2b",
            "dtype": "torch.bfloat16", "tp": 1, "batch_concurrency": 8, "timeout_s": 180,
            "seed": 2026, "temperature": 0, "max_tokens": 8, "retried_requests": 0,
            "processor_proof": {
                "visual_tokens": 512, "all_prompt_tokens": 686,
                "prompt_sha256": script.RENDERED_PROMPTS["video"],
            },
        }
    ))
    (tmp_path / "worker.start").write_text(
        "phase=validation\nsize=4B\nmode=video\nmanifest_sha256=manifest\nsource=source\n"
        f"runtime_sha256=runtime\nuuid=GPU-123\nmodel_snapshot=/model/{revision}\n"
    )
    (tmp_path / "worker.finish").write_text("exit=0\n")
    assert script.verify_provenance(result, "4B-video", "manifest", "source", "runtime") == "video"
    with pytest.raises(ValueError, match="mismatch for mode"):
        script.verify_provenance(result, "4B-image", "manifest", "source", "runtime")
    with pytest.raises(ValueError, match="mismatch for checkpoint"):
        script.verify_provenance(result, "9B-video", "manifest", "source", "runtime")
    with pytest.raises(ValueError, match="mismatch for runtime_sha256"):
        script.verify_provenance(result, "4B-video", "manifest", "source", "different")


def test_scoring_rejects_manifest_and_derived_control_changes(tmp_path):
    script = load_script("summarize-bottle-qwen")
    manifest = {"rows": [{"pilot_row": 7, "scene": 3, "end": 15, "truth": "fail"}], "sources": {}}

    def archive(name, **arrays):
        path = tmp_path / f"{name}.npz"
        np.savez(path, **arrays)
        manifest["sources"][name] = {"path": str(path), "sha256": script.digest(path)}

    archive("pilot_predictions", row=[7], scene=[3], end=[15], target=[1],
            D1_prediction=[0], D2_prediction=[1], D7_prediction=[1])
    controls = {"majority": [0], "elapsed": [1], "actual-future-oracle": [1]}
    for method in ("current", "mlp"):
        for seed in (2026, 2027, 2028):
            name = f"{method}-seed{seed}"
            archive(name, row=[7], scene=[3], y=[1], standard=[[0.1, 0.8, 0.1]])
            controls[name] = [1]
    controls_path = tmp_path / "controls.json"
    controls_path.write_text(json.dumps(controls))
    assert script.verify_controls(tmp_path, manifest) == controls
    controls_path.write_text(json.dumps({**controls, "elapsed": [0]}))
    with pytest.raises(ValueError, match="Derived controls"):
        script.verify_controls(tmp_path, manifest)
    np.savez(tmp_path / "pilot_predictions.npz", row=[7])
    with pytest.raises(ValueError, match="Archived control digest mismatch"):
        script.verify_controls(tmp_path, manifest)
    (tmp_path / "validation.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Pinned validation manifest digest mismatch"):
        script.summarize(tmp_path, {}, tmp_path / "out", "wrong", "source", "runtime")


def test_assessment_roster_checks_identity_order_and_membership(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    script = load_script("bottle-qwen-assessment")
    row = {
        "scene": 760, "attempt": 0, "end": 15, "target": 2,
        "episode_id": "goal2-scene-0760-attempt-0", "video_path": "/tmp/clip.mp4",
        "video_sha256": "digest", "frames_total": 60,
    }
    rows, _ = script.roster_rows([row, {**row, "end": 25}], "assessment")
    assert [r["start"] for r in rows] == [0, 10]
    assert [r["truth"] for r in rows] == ["complete", "complete"]
    for bad in ({**row, "scene": 759}, {**row, "attempt": 2},
                {**row, "target": -1}, {**row, "end": 16}):
        with pytest.raises(ValueError):
            script.roster_rows([bad], "assessment")
    with pytest.raises(ValueError):
        script.roster_rows([{**row, "end": 25}, row], "assessment")
    with pytest.raises(ValueError):
        script.roster_rows([row], "development", {})


def test_assessment_audit_needs_explicit_and_exact_missing_arms(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    script = load_script("bottle-qwen-assessment")
    manifest = tmp_path / "assessment.json"
    manifest.write_text(json.dumps({"roster_sha256": "roster", "rows": [{"scene": 760, "target": 0}]}))
    manifest_hash = script.media.digest(manifest)
    arms = {"4B-video": tmp_path / "4b"}
    with pytest.raises(ValueError, match="excluding only declared missing arms"):
        script.audit(tmp_path, manifest_hash, "source", tmp_path / "audit.json", arms)
    with pytest.raises(ValueError, match="Invalid declared missing"):
        script.audit(tmp_path, manifest_hash, "source", tmp_path / "audit.json", arms, ["bogus"])
    with pytest.raises(ValueError, match="excluding only declared missing arms"):
        script.audit(tmp_path, manifest_hash, "source", tmp_path / "audit.json", arms, ["27B-video"])
    assert not (tmp_path / "audit.json").exists()
