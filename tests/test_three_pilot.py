import numpy as np
import pytest

from cv_final_project.video.three_pilot import descendants, validate_observables


def test_contact_descendants_exclude_siblings():
    assert descendants([0, 0, 1, 1, 2, 0], 2) == {2, 4}


def telemetry():
    return dict(
        success=np.array([False, True]),
        predicates=np.array([[False], [True]]),
        contact_offsets=[0, 1, 1],
        contact_body=np.array([[2, 3]]),
        qpos=np.zeros((2, 7)),
    )


def test_native_and_extension_have_distinct_boundaries():
    a = telemetry()
    validate_observables(a, [True])
    a["success"] = ~a["success"]
    a["predicates"] = ~a["predicates"]
    validate_observables(a, [False], initial=True)
    with pytest.raises(ValueError, match="predicate"):
        validate_observables(a, [False])


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("contact_offsets", [0, 2, 1]),
        ("qpos", np.array([[np.nan], [0.0]])),
        ("qpos", np.zeros((1, 7))),
    ],
)
def test_invalid_telemetry(key, bad):
    a = telemetry()
    a[key] = bad
    with pytest.raises(ValueError):
        validate_observables(a, [True])
