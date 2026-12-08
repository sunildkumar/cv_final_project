"""Check equal scene weighting, ties, and paired resampling on CPU fixtures."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")


def test_matched_discrimination_and_bootstrap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import task3_timeout_analysis as analysis

    # Scene A has two pairs (one win and one tie), B one loss, C no successes.
    # Equal scene weighting gives (0.75 + 0) / 2 = 0.375.
    scenes = np.array([0, 0, 0, 1, 1, 2, 2])
    labels = np.array([1, 0, 0, 1, 0, 1, 1])
    scores = np.repeat(np.array([.8, .8, .1, .1, .9, .7, .6])[:, None],
                       len(analysis.FRAMES), axis=1)
    monkeypatch.setattr(analysis, "contrasts", lambda: [("a", "b")])
    report = analysis.summarize(scenes, labels, {"a": scores, "b": scores.copy()}, draws=50)
    assert report["pairs_per_frame"] == 3
    assert report["mixed_scenes"] == 2
    assert report["curves"]["a"]["mean_matched"] == pytest.approx(.375)
    for metric in ("ap", "matched"):
        assert report["comparisons"][0][metric] == dict(delta=0., interval=[0., 0.])
    with pytest.raises(ValueError, match="no scenes"):
        analysis.summarize(labels, labels, {"a": scores})
