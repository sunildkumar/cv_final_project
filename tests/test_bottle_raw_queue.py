import pytest

from cv_final_project.video.bottle_raw_queue import approved, read_plan


def test_hardware_gate_requires_all_checks():
    result = dict(all_finite=True, clips=[{}] * 4, min_cosine=1.,
                  max_relative_l2=0., cuda_peak_allocated_bytes=2**30)
    assert approved(result)
    for field, invalid in (("clips", []), ("max_relative_l2", .07), ("min_cosine", .998),
                           ("all_finite", False), ("cuda_peak_allocated_bytes", 24 * 2**30)):
        assert not approved({**result, field: invalid})


def test_plan_digest_checked_before_loading(tmp_path):
    (tmp_path / "plan.json").write_text("corrupt")
    with pytest.raises(ValueError, match="digest"):
        read_plan(tmp_path, "0" * 64)
