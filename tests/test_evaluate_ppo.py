"""Check that transient success does not hide end-of-episode failure."""

from cv_final_project.evaluate_ppo import summarize


def test_summary_distinguishes_never_succeeded_from_lost_success():
    records = [
        {"seed": 0, "success_ever": True, "success_final": True, "video": None},
        {"seed": 1, "success_ever": False, "success_final": False, "video": "failed_seed_001.mp4"},
        {"seed": 2, "success_ever": True, "success_final": False, "video": None},
    ]
    summary = summarize(records)
    assert summary["success_rate_final"] == 1 / 3
    assert summary["success_rate_ever"] == 2 / 3
    assert summary["failed_seeds"] == [1]
    assert summary["final_failure_seeds"] == [1, 2]
    assert summary["never_success_seeds"] == [1]
    assert summary["lost_success_seeds"] == [2]
    assert summary["saved_videos"] == ["failed_seed_001.mp4"]
