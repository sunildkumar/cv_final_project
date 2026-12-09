from pathlib import Path
import runpy

import pytest

from cv_final_project.video.bottle_data import expected_identity, make_plan


@pytest.fixture
def scale(monkeypatch):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts / "bottle-scale.py"))


def test_frozen_dispatch_covers_each_new_scene_once(scale):
    dispatch = scale["read"](scale["PLAN_FILE"])
    sizes = {"train": (5, 8, 560), "test": (3, 4, 150), "smoke": (3, 1, 3)}
    legacy = make_plan(False)
    expanded = make_plan(False, scene_count=dispatch["scene_count"])
    identity = set(expected_identity(legacy, scene, 0)["scene_seed"] for scene in range(200))
    for split, (worker_count, parts_per_worker, scene_count) in sizes.items():
        start, end, workers, _ = dispatch["allocation"][split]
        assert len(workers) == worker_count
        shards = [scale["list_parts"](dispatch, split, worker) for worker in workers]
        assert all(len(parts) == parts_per_worker for parts in shards)
        scenes = [scene for parts in shards for part in parts for scene in part]
        assert len(scenes) == scene_count
        assert sorted(scenes) == list(range(start, end))
        for scene in scenes:
            rows = [expected_identity(expanded, scene, attempt) for attempt in range(5)]
            assert rows[0]["scene_seed"] not in identity
            identity.add(rows[0]["scene_seed"])
            assert rows[0]["seed"] == rows[2]["seed"] == rows[3]["seed"] == rows[4]["seed"]
            assert rows[1]["seed"] == rows[0]["seed"] + 1
            assert len({row["noise_seed"] for row in rows}) == 5


@pytest.mark.parametrize("duplicate", ["group_ids", "scene_seeds", "initial_state_sha256s",
                                       "physical_reset_sha256s"])
def test_separation_rejects_aliases_across_sealed_shards(scale, duplicate):
    old = dict(group_ids=["old"], scene_seeds=[7], initial_state_sha256s=["state-old"],
               physical_reset_sha256s=["reset-old"])
    new = dict(group_ids=["new"], scene_seeds=[8], initial_state_sha256s=["state-new"],
               physical_reset_sha256s=["reset-new"])
    scale["verify_separation"]([old, new])
    new[duplicate] = old[duplicate]
    with pytest.raises(ValueError, match=f"duplicate {duplicate}"):
        scale["verify_separation"]([old, new])
