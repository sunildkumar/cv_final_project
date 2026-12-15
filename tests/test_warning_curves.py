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


def test_independent_holdout_credit_and_tied_precision():
    import runpy
    from pathlib import Path

    audit = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/audit_pooled_holdout.py")
    )
    assert audit["ap"]([(0.9, False), (0.9, True)]) == 0.5
    assert audit["credit"]([4], 80, 64, 0, True) == 0
    assert audit["credit"]([4], 16, 64, 0, True) == 1
    assert audit["credit"]([4], 64, 64, 16, False) == 1
    assert audit["credit"]([4], None, 64, 0, False) == 0
