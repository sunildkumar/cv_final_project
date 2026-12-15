from collections import Counter
from pathlib import Path
import runpy

import pytest

from cv_final_project.video.bottle_data import expected_identity, make_plan


@pytest.fixture
def scale3(monkeypatch):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts / "bottle-scale3.py"))


def test_scale3_fixes_additional_development_roles_before_rollouts(scale3):
    roles = scale3["membership"]()
    assert Counter(roles.values()) == {"train": 2300, "validation": 270}
    parts = scale3["batches"](roles)
    assert sorted(scene for part in parts for scene in part) == list(range(1000, 3570))
    assert all(3 <= sum(roles[scene] == "validation" for scene in part) <= 4 for part in parts)

    plan = make_plan(False, scene_count=3580)
    prior = make_plan(False, scene_count=913)
    new = {expected_identity(plan, scene, 0)["scene_seed"] for scene in range(1000, 3580)}
    old = {expected_identity(prior, scene, 0)["scene_seed"] for scene in range(913)}
    assert len(new) == 2580 and new.isdisjoint(old)
    assert plan.noise_sds == prior.noise_sds == (0., 0., .05, .12, .20)
    for scene in (1000, 3569, 3570, 3579):
        rows = [expected_identity(plan, scene, attempt) for attempt in range(5)]
        assert len({row["group_id"] for row in rows}) == 1
        assert len({row["episode_id"] for row in rows}) == 5
        assert len({row["noise_seed"] for row in rows}) == 5


def test_scale3_campaign_rejects_source_change(scale3, tmp_path):
    bind = scale3["bind_campaign"]
    roles = scale3["membership"]()
    campaign = bind(tmp_path, "first", roles)
    assert bind(tmp_path, "first", roles) == campaign
    with pytest.raises(ValueError, match="source or membership differs"):
        bind(tmp_path, "second", roles)


def test_scale3_qualification_rejects_changed_manifest_or_board(scale3, tmp_path):
    pilot = tmp_path / "qualification" / "slot-00"
    pilot.mkdir(parents=True)
    manifest = pilot / "manifest.jsonl"
    manifest.write_text("example\n")
    (pilot / "lease-GPU-abc-stamp-finished.json").touch()
    seal = dict(admission={"host": "bumbershoot1", "index": 0}, campaign="campaign",
                scenes=[3570], source="head", uuid="GPU-abc",
                manifest_sha256=scale3["digest"](manifest), counts={"attempts": 5})
    scale3["write_json"](pilot / "seal.json", seal)
    gate = scale3["check_pilot"]
    gate(tmp_path, 0, "head", "campaign", "bumbershoot1", 0, "GPU-abc")
    with pytest.raises(ValueError, match="qualification proof"):
        gate(tmp_path, 0, "head", "campaign", "bumbershoot1", 1, "GPU-abc")
    manifest.write_text("changed\n")
    with pytest.raises(ValueError, match="qualification proof"):
        gate(tmp_path, 0, "head", "campaign", "bumbershoot1", 0, "GPU-abc")
