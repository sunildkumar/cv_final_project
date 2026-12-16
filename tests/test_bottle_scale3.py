from collections import Counter
from hashlib import sha256
import json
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
    historical = json.dumps({"roles": roles, "batches": parts}, sort_keys=True)
    assert sha256(historical.encode()).hexdigest() == (
        "7fcb587fea49b4374f51a12e24f02179f71be6c8ae8daba88d59c4c2aebbbd09"
    )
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


def test_scale3_publisher_requires_finished_part_receipt(monkeypatch, tmp_path):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    publisher = runpy.run_path(str(scripts / "publish-bottle-scale3.py"))
    write = publisher["scale3"].write_json
    digest = publisher["digest"]

    import json
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(
        json.dumps({"scene_id": 1000, "attempt": attempt}) + "\n" for attempt in range(5)
    ))
    owner = dict(pid=7, boot="boot")
    write(tmp_path / "owner.json", owner)
    write(tmp_path / "seal.json", dict(scenes=[1000], source="head", campaign="campaign",
                                     manifest_sha256=digest(manifest), counts={"attempts": 5},
                                     uuid="GPU-abc", admission=owner))
    finish = tmp_path / "lease-GPU-abc-stamp-finished.json"
    with pytest.raises(ValueError):
        publisher["sealed_part"](tmp_path, [1000], "head", "campaign")
    lease = dict(scenes=[1000], source="head", gpu="GPU-abc", pid=7, boot_id="boot",
                 host="bumbershoot1", process_start_ticks=1, plan_sha256="plan")
    write(finish, dict(**lease, timestamp="2026-12-15T16:00:02+00:00", status="finished"))
    write(tmp_path / "lease-GPU-abc-stamp.json",
          dict(**lease, timestamp="2026-12-15T16:00:00+00:00", status="admitted"))
    _, rows, elapsed = publisher["sealed_part"](tmp_path, [1000], "head", "campaign")
    assert len(rows) == 5 and elapsed == 2
