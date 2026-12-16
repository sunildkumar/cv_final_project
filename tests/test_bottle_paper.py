"""CPU fixtures for warning boundaries, landmark support, and case selection."""

from zipfile import ZipFile

import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_paper_cases import choose, package_blind_packet
from cv_final_project.bottle_paper_metrics import (
    SceneSummary, first_alerts, landmark_table, warning_replay,
)


def test_first_alert_requires_consecutive_endpoints_and_reports_issue_frame():
    ends = np.array([15, 25, 45, 55, 65])
    scores = np.array([.8, .6, .8, .7, .9])
    np.testing.assert_array_equal(first_alerts(ends, scores, np.array([.6, .7, .8, 2])),
                                  [25, 55, -1, -1])


def fixture():
    rows = dict(episode=np.repeat([1, 2, 3, 4], 2), end=np.tile([15, 25], 4),
                scene=np.repeat([81, 82, 83, 84], 2), target=np.array([0, 1, 0, 0, 0, 2, -1, -1]))
    episodes = [
        dict(index=i, scene_id=80 + i, terminal_frame=terminal, subtype=subtype, native_end=25)
        for i, terminal, subtype in [(1, 65, "tip"), (2, 66, "tip"),
                                     (3, 50, "stable_upright"), (4, -1, "censored")]
    ]
    return rows, episodes


def test_warning_math_keeps_2s_boundary_and_censoring_separate():
    rows, episodes = fixture()
    probabilities = np.array([.7, .7, .7, .7, .3, .3, .7, .7])
    arms = {name: probabilities for name in ("current", "forecast", "clock")}
    results, ledger, _ = warning_replay(rows, episodes, arms, SceneSummary(rows["scene"]))
    op = results["arms"]["forecast"]["operating_points"]["0.1"]
    assert op["timely"]["value"] == .5
    assert op["false_alarm"]["value"] == 0
    assert op["censored_alert"]["value"] == 1
    assert op["too_early"] == 1
    assert op["missed"] == 0
    assert op["threshold"] == .7
    rows = [row for row in ledger if row["arm"] == "forecast" and row["budget"] == .1]
    assert rows[0]["lead_seconds"] == 2
    assert rows[0]["status"] == "timely"
    assert rows[1]["status"] == "too_early"
    assert rows[3]["lead_seconds"] is None


def test_landmark_never_substitutes_later_endpoint():
    rows, episodes = fixture()
    decisions = {name: np.maximum(0, rows["target"])[None] for name in ("current", "forecast", "clock")}
    results = landmark_table(rows, episodes, decisions, SceneSummary(rows["scene"]))
    assert results["1s"]["endpoint"] == 25
    assert results["1s"]["class_counts"] == [1, 1, 1]
    assert results["1s"]["excluded"]["unknown"] == 1
    assert results["2s"]["support"]["windows"] == 0
    assert results["3s"]["excluded"]["terminal"] == 2


def test_case_selector_prefers_unused_scenes_and_does_not_repeat_rows():
    used_scenes, used_rows = {1}, {"a"}
    chosen = choose(["a", "b", "c", "d"], {"a": 1, "b": 1, "c": 2, "d": 2}.__getitem__,
                    used_scenes, used_rows, 3, np.random.default_rng(2026))
    assert set(chosen) in ({"b", "c"}, {"b", "d"})
    assert chosen[-1] == "b"
    assert "a" not in chosen


def test_packet_excludes_analyst_files_and_preserves_reproducible_zip_bytes(tmp_path):
    expected = {"instructions.md", "return-instructions.md", "review-a.csv",
                "review-b.csv", "onset-01.mp4"}
    archives = []
    for name in ("first", "second"):
        packet = tmp_path / name / "reviewer-packet"
        packet.mkdir(parents=True)
        for filename in expected | {"analyst-unblinding.json"}:
            (packet / filename).write_text(filename)
        package_blind_packet(packet, ["onset-01"])
        archive = packet.parent / "blinded-onset-review.zip"
        with ZipFile(archive) as contents:
            assert set(contents.namelist()) == {f"reviewer-packet/{filename}" for filename in expected}
        archives.append(archive.read_bytes())
    assert archives[0] == archives[1]
