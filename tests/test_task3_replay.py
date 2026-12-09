from pathlib import Path
import runpy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")
from cv_final_project.models.streaming import StreamingForecaster

replay = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/task3_replay.py"))


def test_stream_and_overlay_visibility():
    torch.manual_seed(7)
    model = StreamingForecaster("gru", input_dim=8, hidden_dim=12, num_future_offsets=1).cpu().eval()
    x = torch.randn(5, 8)
    scores = replay["stream"](model, x, 80)
    assert list(scores) == [15, 31, 47, 63]
    assert list(scores.values()) == pytest.approx(model(x[None])[0][0, :4].sigmoid().tolist())
    visible = replay["visible"]
    scores = {15: .1, 31: .8, 47: .2}
    assert visible(14, scores, .8, 2.) == ([], None, None)
    assert visible(39, scores, .8, 2.) == ([(15, .1), (31, .8)], 1.55, None)
    assert visible(47, scores, .8, 2.)[1:] == (1.55, 2.)
