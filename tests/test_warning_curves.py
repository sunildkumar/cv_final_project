import math

from cv_final_project.warning_curves import category, threshold


def test_no_later_than_onset_and_horizon_boundary():
    assert category(None, 4) == "missed"
    assert category(80, 4) == "late"
    assert category(16, 4) == "timely"
    assert category(15, 4) == "early"


def test_tied_success_peaks_never_exceed_budget():
    peaks = [0.7, 0.7, 0.4]
    assert threshold(peaks, 1) == math.nextafter(0.7, math.inf)
    assert threshold(peaks, 3) == 0
