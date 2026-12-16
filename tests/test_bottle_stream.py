from types import SimpleNamespace

import numpy as np
import pytest

from cv_final_project.bottle_stream import (
    StreamEpisode,
    Target,
    TerminalEvent,
    dense_cache_clips,
    stream_classification_metrics,
    stream_coverage,
    stream_features,
    stream_windows,
)


def test_fixed_grid_terminal_interval_and_overlap():
    episode = StreamEpisode("a", "one", 28, None, TerminalEvent(19, Target.COMPLETE))
    windows = stream_windows([episode], {"train": ["one"]}, horizon_frames=10, stride_frames=1)
    assert [window.current_clip for window in windows] == [
        ("a", 0, 15), ("a", 1, 16), ("a", 2, 17), ("a", 3, 18),
    ]
    assert windows[0].future_clip == ("a", 10, 25)
    assert windows[0].overlaps
    assert all(window.target == Target.COMPLETE for window in windows)
    boundary = stream_windows([episode], {"train": ["one"]}, horizon_frames=3, stride_frames=1)
    assert [window.target for window in boundary] == [Target.CONTINUE] + [Target.COMPLETE] * 3


def test_censoring_and_known_event_beyond_footage():
    episodes = [
        StreamEpisode("censored", "one", 30, 26),
        StreamEpisode("known", "one", 27, None, TerminalEvent(33, Target.FAIL, "tips")),
        StreamEpisode("unreviewed", "one", 18, None),
    ]
    windows = stream_windows(episodes, {"validation": ["one"]}, clip_frames=4,
                             stride_frames=6, horizon_frames=5)
    by_episode = {episode.episode_id: [w for w in windows if w.episode_id == episode.episode_id]
                  for episode in episodes}
    assert [w.target for w in by_episode["censored"]] == [Target.CONTINUE] * 4 + [None]
    assert [w.target for w in by_episode["known"]] == [Target.CONTINUE] * 4
    assert all(w.target is None for w in by_episode["unreviewed"])

    windows = stream_windows(episodes, {"validation": ["one"]}, clip_frames=4,
                             stride_frames=6, horizon_frames=6)
    last_current = [w for w in windows if w.episode_id == "known"][-1]
    assert last_current.current_clip == ("known", 18, 21)
    assert not last_current.overlaps
    # At 27 the clip is unavailable, so use a wider horizon with the same current.
    windows = stream_windows(episodes, {"validation": ["one"]}, clip_frames=4,
                             stride_frames=6, horizon_frames=12)
    last_current = [w for w in windows if w.episode_id == "known"][-1]
    assert last_current.target == Target.FAIL
    assert last_current.failure_subtype == "tips"
    assert last_current.future_clip == ("known", 30, 33)
    clips = {last_current.current_clip: np.array([1.0, 2.0])}
    coverage = stream_coverage(windows, clips)["validation"]
    assert coverage["fail"] == {"both": 0, "current_only": 1, "future_only": 0, "neither": 0}
    assert coverage["unknown"]["neither"] > 0


def test_scene_leakage_duplicate_episode_and_invalid_terminal_fail_closed():
    episode = StreamEpisode("a", "one", 40, 39)
    with pytest.raises(ValueError, match="scene registered more than once"):
        stream_windows([episode], {"train": ["one"], "test": ["one"]})
    with pytest.raises(ValueError, match="unregistered scene"):
        stream_windows([episode], {"train": ["two"]})
    with pytest.raises(ValueError, match="duplicate episode ID"):
        stream_windows([episode, episode], {"train": ["one"]})
    invalid = StreamEpisode("b", "one", 40, 39, TerminalEvent(30, Target.CONTINUE))
    with pytest.raises(ValueError, match="invalid terminal event"):
        stream_windows([invalid], {"train": ["one"]})


def _cached_episode():
    row = {
        "episode_id": "a", "group_id": "one", "split": "train",
        "video_sha256": "digest", "frames_total": 100,
        "current_ends": [15, 34, 35, 55], "future_ends": [55, 74, 75, 95],
        "dense_indices": [0, 2, 3],
    }
    vectors = {
        "current": np.asarray([[0, 1], [8, 9], [2, 3], [4, 5]], dtype=np.float32),
        "future": np.asarray([[4, 5], [10, 11], [6, 7], [8, 9]], dtype=np.float32),
    }
    return SimpleNamespace(row=row, array=vectors.__getitem__)


def test_dense_cache_and_matched_features_at_exact_endpoints():
    episode = StreamEpisode("a", "one", 100, 99, TerminalEvent(95, Target.FAIL), "digest")
    scenes = {"train": ["one"]}
    clips = dense_cache_clips([_cached_episode()], [episode], scenes)
    windows = stream_windows([episode], scenes)
    assert ("a", 19, 34) not in clips
    coverage = stream_coverage(windows, clips)["train"]
    assert coverage["continue"]["both"] == 2
    assert coverage["fail"]["both"] == 1
    assert coverage["fail"]["current_only"] == 1
    current = stream_features(windows, clips, "train", "current")
    persistence = stream_features(windows, clips, "train", "persistence")
    oracle = stream_features(windows, clips, "train", "oracle")
    future = stream_features(windows, clips, "train", "future")
    assert current.windows == persistence.windows == oracle.windows == future.windows
    assert [window.current_clip[2] for window in oracle.windows] == [15, 35, 55]
    np.testing.assert_array_equal(oracle.targets, [Target.CONTINUE, Target.CONTINUE, Target.FAIL])
    np.testing.assert_array_equal(current.features, [[0, 1], [2, 3], [4, 5]])
    np.testing.assert_array_equal(persistence.features, [[0, 1, 0, 1], [2, 3, 2, 3], [4, 5, 4, 5]])
    np.testing.assert_array_equal(oracle.features[:, :2], current.features)
    np.testing.assert_array_equal(oracle.features[:, 2:], [[4, 5], [6, 7], [8, 9]])
    np.testing.assert_array_equal(future.features, oracle.features[:, 2:])
    full = stream_features(windows, clips, "train", "current", matched=False)
    assert [window.current_clip[2] for window in full.windows] == [15, 35, 55, 75]
    with pytest.raises(ValueError, match="no eligible labeled stream windows"):
        stream_features(windows, clips, "validation", "oracle")


def test_dense_cache_rejects_wrong_provenance_and_off_by_one_pairs():
    cached = _cached_episode()
    wrong = StreamEpisode("a", "one", 100, 99, video_sha256="other")
    with pytest.raises(ValueError, match="cache episode and reviewed footage differ"):
        dense_cache_clips([cached], [wrong], {"train": ["one"]})
    episode = StreamEpisode("a", "one", 100, 99, video_sha256="digest")
    cached.row["future_ends"][0] += 1
    with pytest.raises(ValueError, match="invalid cached pair alignment"):
        dense_cache_clips([cached], [episode], {"train": ["one"]})


def test_stream_metrics_expose_missing_class_and_confusion():
    metrics = stream_classification_metrics([0, 0, 1], [0, 1, 1])
    assert metrics["support"] == [2, 1, 0]
    assert metrics["confusion"] == [[1, 1, 0], [0, 1, 0], [0, 0, 0]]
    assert metrics["precision"] == [1.0, 0.5, 0.0]
    assert metrics["recall"] == [0.5, 1.0, 0.0]
    assert metrics["balanced_accuracy"] == 0.75
    assert metrics["macro_f1"] == pytest.approx(4 / 9)
    with pytest.raises(ValueError, match="integer arrays"):
        stream_classification_metrics([0, 3], [0, 1])
