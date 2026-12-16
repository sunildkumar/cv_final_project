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
        {"status": "invalid", "raw": "", "prediction": None},
        {"status": "timeout", "raw": None, "prediction": None},
    ]
    (tmp_path / "responses.jsonl").write_text(
        "".join(json.dumps({**row, **response, "latency_seconds": 1}) + "\n"
                for row, response in zip(rows, responses, strict=True))
    )
    (tmp_path / "finish.json").write_text(json.dumps(
        {"valid": 1, "invalid": 1, "timeout": 1, "elapsed_seconds": 3}
    ))
    prediction, audit, _ = script.read_ledger(tmp_path, rows)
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
        script.read_ledger(tmp_path, rows)
