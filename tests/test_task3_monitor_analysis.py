"""Independent onset-mask and operating-point checks with small CPU fixtures."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import task3_monitor_analysis

    return task3_monitor_analysis


def test_source_rounding_terminal_exclusion_and_unresolved_mask(audit):
    row = dict(scene_id=0, split="train", fps=20, video_sha256="v", scene_sha256="s",
               frames=521, first_success_frame=None)
    success = dict(row, video_sha256="other", frames=48, first_success_frame=47)
    manifest = {"failure": row, "success": success}
    labels = {"failure": dict(row, onset=.751, onset_frame=16, outcome="failure")}
    audit.check_sources(manifest, labels)
    targets, onsets = audit.targets(manifest, labels, "train")
    assert targets["failure", 15] == 0
    assert targets["failure", 31] == 1
    assert ("success", 47) not in targets
    assert onsets == {"failure": .751, "success": None}
    labels["failure"]["onset_frame"] = 15
    with pytest.raises(ValueError, match="rounding"):
        audit.check_sources(manifest, labels)
    labels["failure"].update(onset=None, onset_frame=None)
    assert audit.targets(manifest, labels, "train")[1] == {"success": None}


def test_boundary_excludes_ties_at_alarm_cap(audit):
    onsets = {i: None for i in range(20)}
    scores = {(i, 15): .2 for i in onsets}
    scores[0, 31] = .9
    boundary = audit.threshold(scores, onsets)
    assert boundary == np.nextafter(.2, np.inf)
    assert sum(s >= boundary for s in scores.values()) == 1


def test_premature_alert_late_miss_and_capped_latency(audit):
    onsets = {"ok": None, "early": 1., "clean": 1., "late": 26.}
    scores = {("ok", 15): .1, ("ok", 31): .1, ("early", 15): .7, ("early", 31): .8,
              ("clean", 15): .1, ("clean", 31): .5, ("late", 15): .2, ("late", 31): .2}
    targets = {key: int(key[0] in ("early", "clean") and key[1] == 31) for key in scores}
    result = audit.evaluate(targets, onsets, scores, .5)
    assert result["coverage"] == pytest.approx(2/3)
    assert result["strict_coverage"] == pytest.approx(1/3)
    assert result["restricted_delay_3s"] == pytest.approx((.55 + .55 + 3)/3)
    assert result["matched_time_ap"] == 1.
    assert audit.cumulative(result["strict_delays"], 3)[1][-1] == pytest.approx(1/3)
