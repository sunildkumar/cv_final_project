import base64
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_openrouter_s5.py"
    spec = importlib.util.spec_from_file_location("run_openrouter_s5", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inference_sends_only_observed_video_and_scores_locally(runner, monkeypatch, tmp_path):
    clip = tmp_path / "000000.mp4"
    clip.write_bytes(b"observed video")
    response = {
        "choices": [{"message": {"content": '{"x":3,"y":4}'}, "finish_reason": "stop"}]
    }

    def fake_urlopen(request, *, timeout):
        assert request.full_url == runner.API + "/chat/completions"
        body = json.loads(request.data)
        assert set(body) == {
            "model", "max_tokens", "reasoning", "provider", "store", "stream", "messages"
        }
        assert body["max_tokens"] == 8192
        assert body["reasoning"] == {"max_tokens": 4096}
        assert body["provider"] == {"allow_fallbacks": False}
        video = base64.b64encode(clip.read_bytes()).decode()
        assert body["messages"] == [{"role": "user", "content": [
            {"type": "text", "text": runner.PROMPT},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + video}},
        ]}]

        class Reply:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def read(self):
                return json.dumps(response).encode()

        return Reply()

    monkeypatch.setattr(runner, "urlopen", fake_urlopen)
    record = {"sample_id": "test/000000", "target_xy": [0, 0]}
    assert runner.infer("fake", runner.MODELS["super-vl"], clip, record)["error_px"] == 5
    response["choices"][0]["message"]["content"] = '{"x":true,"y":4}'
    assert runner.infer("fake", runner.MODELS["super-vl"], clip, record)["error_px"] is None


def test_resume_skips_saved_request_and_retains_unscored_outcome(runner, monkeypatch, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    record = {"sample_id": "test/000000", "target_xy": [0, 0]}
    saved = results / "000000-super-vl.json"
    saved.write_text(json.dumps({**record, "error_px": 5}))
    sent = []

    def infer(key, model, path, record):
        sent.append(model)
        return {**record, "response": {"model": model, "usage": {"cost": 0}},
                "status": 200, "finish_reason": "length", "error_px": None}

    monkeypatch.setattr(runner, "REQUEST_INTERVAL", 0)
    monkeypatch.setattr(runner, "free_quota", lambda key: 1)
    monkeypatch.setattr(runner, "prepare_clip", lambda *_: record)
    monkeypatch.setattr(runner, "infer", infer)
    runner.run(tmp_path, [SimpleNamespace()], "fake")

    assert sent == [runner.MODELS["nano-omni"]]
    assert json.loads(saved.read_text())["error_px"] == 5
    summary = json.loads((tmp_path / "summary-nano-omni.json").read_text())
    assert summary["completed_requests"] == 1
    assert summary["scored_predictions"] == 0
    assert summary["mean_error_px"] is None
