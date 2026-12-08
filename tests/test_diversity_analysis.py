import numpy as np
import pytest

from cv_final_project.video.diversity_analysis import MODES, classify, clock, matched, summarize


def test_event_categories():
    assert classify(True, [True], [0]) == MODES[0]
    assert classify(False, [False, True], [0, 0]) == MODES[1]
    assert classify(False, [True, False], [0, .1]) == MODES[2]
    assert classify(False, [False, False], [0, .04]) == MODES[3]
    assert classify(False, [False, False], [0, .039]) == MODES[4]


def test_pairing_and_active_clock():
    rows = [dict(seed=int(i == 4), sampling_scale=s, scene_id=0, fps=20,
                 sampling_noise_sha256=["b"] if i == 4 else ["a"] + ["c"]*(i != 0),
                 actions=np.full((64, 7), s), ever_success=i == 0,
                 mode=MODES[int(i != 0)], steps=79 if i == 0 else 100)
            for i, s in enumerate([.5, 1., 1.5, 2., 1.])]
    arms = matched(rows)
    assert arms["2"]["rms"] == 1
    assert summarize(rows)["mixed"] == summarize(rows)["flips"] == 1
    assert clock(rows)[0]["timeout_fraction"] == .8
    assert clock(rows)[4]["active"] == 4
    rows[3]["sampling_noise_sha256"][1] = "bad"
    with pytest.raises(ValueError, match="pairing"):
        matched(rows)
