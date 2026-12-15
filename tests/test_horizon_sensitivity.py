import runpy
from pathlib import Path

audit = runpy.run_path(str(Path(__file__).parents[1]/"scripts/horizon_sensitivity.py"))


def test_terminal_and_partial_support():
    episodes = {"success": (31, None), "break": (40, 1.55)}
    observed = audit["support"](episodes, 16, "observed")
    assert observed == {("success", 15): 0, ("break", 15): 1}
    assert audit["support"](episodes, 16, "active") == {**observed, ("break", 31): 1}
    assert not audit["support"](episodes, 16, "fixed")
    assert audit["counts"](episodes, observed)["pre_n"] == 2


def test_lead_boundaries_and_ties():
    episodes = {"success": (63, None), "break": (63, 1.55), "miss": (63, .75)}
    labels = audit["support"](episodes, 16, "observed")
    values = {k: float(k[0] == "break") for k in labels}
    result, _ = audit["summary"](episodes, 16, labels, values, .5)
    assert result["timely_16"] == result["eligible_16"] == result["timely"] == 1
    assert result["windows_16"] == result["hits_16"] == 1
    assert result["missed"] == 1 and result["failures"] == 2
    assert audit["ap"]([(1, 1), (1, 0)]) == .5
    assert audit["ap"]([(1, 0)]) is None
