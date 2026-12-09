import pytest

from cv_final_project.matched_monitor import ap, paired


def test_tied_scores_receive_prevalence():
    assert ap([1, 0, 0], [.5, .5, .5]) == pytest.approx(1/3)
    assert ap([1, 0, 0], [1, .5, .5]) == 1


def test_pairs_weight_scenes_equally_and_ignore_unmatched_times():
    result = paired({(1, 1): ([1], [0, 0]), (1, 2): ([1], [0]),
                     (2, 1): ([.2], [.2]), (3, 1): ([], [0])})
    assert result["accuracy"] == .75
    assert result["scenes"] == 2
    assert result["pairs"] == 4
