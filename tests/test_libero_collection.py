"""CPU collection/release contracts; never download a policy or start a simulator."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cv_final_project.video.collection import (
    CollectionPlan, ReleaseScope, collect_task, digest, intervention, labels, load_release,
    perturb_action, prepare_release, read_receipt, save_episode, select_episodes,
    upload_release, validate_hf_release, validate_video, verify_release,
)
from cv_final_project.video.data import VideoWindowDataset, WindowConfig, read_manifest
from cv_final_project.video.encoder import cache_features


@pytest.fixture
def plan():
    return CollectionPlan(1, "libero_10", [0], 4, 2, 6, 1, 1, 8, 4, 2026,
                          "lerobot/pi0_libero_finetuned", "a" * 40, "b" * 40,
                          "owner/dataset", True, 0.35, 0.25)


def rollout(success=True):
    n = 8
    return {"frames": np.stack([np.full((16, 16, 3), i * 20, np.uint8) for i in range(n + 1)]),
            "actions": np.zeros((n, 7), np.float32), "proposed_actions": np.ones((n, 7), np.float32),
            "success": np.array([False] * (n - 1) + [success]), "rewards": np.zeros(n),
            "terminated": [False] * (n - 1) + [success], "truncated": [False] * n}


class FakeRuntime:
    task = "put object into container"
    provenance = {"git_commit": "c" * 40, "scope": "CPU fake; not simulator evidence"}

    def __init__(self, always_success=False):
        self.calls = []
        self.skips = []
        self.always_success = always_success

    def run(self, seed, mode, start):
        self.calls.append((seed, mode, start))
        return rollout(self.always_success or mode == "none")

    def skip_reset(self, seed):
        self.skips.append(seed)

    def init_state_index(self, attempt):
        return {"index": attempt % 2, "count": 2, "task_bddl_sha256": "d" * 40}


@pytest.fixture
def release(tmp_path, plan):
    collection = tmp_path / "collection"
    runtime = FakeRuntime()
    report = collect_task(plan, collection, 0, runtime)
    root = tmp_path / "release"
    rows = prepare_release(plan, collection, root)
    return root, collection, report, rows


@pytest.mark.parametrize("updates", [
    {"task_ids": [0, 0]}, {"task_ids": [10]}, {"max_steps": 0}, {"fps": True},
    {"min_failures_per_task": 4, "min_successes_per_task": 1}, {"policy_revision": "main"},
    {"assets_revision": "../asset"}, {"max_attempts_per_task": 3},
    {"noise_std": float("nan")}, {"intervention_start_fraction": 1}, {"repo_id": "../x"},
])
def test_plan_rejects_invalid_protocol(plan, updates):
    with pytest.raises(ValueError):
        replace(plan, **updates)


def test_attempts_use_observed_outcomes_and_quota_selection(plan, release):
    _, _, report, rows = release
    assert len(rows) == 4
    assert [r["intervention"] for r in rows] == ["none", "none", "action_noise", "none"]
    assert sum(not r["ever_success"] for r in rows) == 1
    assert rows[0]["first_success_frame"] == 8
    assert rows[2]["first_success_frame"] is None
    assert rows[2]["stop_reason"] == "collection_step_cap"
    assert report["complete"]
    assert select_episodes(report["attempts"][:2], plan) is None
    # An induced attempt can succeed; the quota still requires an actual failure.
    modified = [dict(r, ever_success=True) for r in report["attempts"]]
    assert select_episodes(modified, plan) is None


def test_resume_checks_hashes_and_replays_initialization(plan, release):
    _, collection, report, _ = release
    runtime = FakeRuntime()
    assert collect_task(plan, collection, 0, runtime, resume=True) == report
    assert runtime.calls == []
    assert len(runtime.skips) == 4
    with pytest.raises(FileExistsError):
        collect_task(plan, collection, 0, FakeRuntime())
    video = collection / "task-00/attempt-0000/episode.mp4"
    video.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        collect_task(plan, collection, 0, FakeRuntime(), resume=True)


def test_exhausted_budget_is_incomplete_not_fake_failure(plan, tmp_path):
    runtime = FakeRuntime(always_success=True)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        collect_task(plan, tmp_path, 0, runtime)
    report = json.loads((tmp_path / "task-00/task-report.json").read_text())
    assert len(report["attempts"]) == plan.max_attempts_per_task
    assert not report["complete"] and report["selected_ids"] == []
    assert all(r["ever_success"] for r in report["attempts"])
    assert runtime.calls[2][2] == 2 and runtime.calls[3][2] == 0
    with pytest.raises(ValueError, match="incomplete"):
        prepare_release(plan, tmp_path, tmp_path / "release")


def test_crash_is_not_a_negative_and_partial_output_is_preserved(plan, tmp_path):
    runtime = FakeRuntime()
    runtime.run = lambda *args: (_ for _ in ()).throw(RuntimeError("private error details"))
    with pytest.raises(RuntimeError):
        collect_task(plan, tmp_path, 0, runtime)
    error = json.loads((tmp_path / "task-00/error.json").read_text())
    assert error["error_type"] == "RuntimeError"
    assert "private" not in json.dumps(error)
    assert len(list((tmp_path / "task-00").glob("error-*.json"))) == 1
    assert not list(tmp_path.rglob("receipt.json"))
    partial = tmp_path / "task-00/attempt-0000"
    partial.mkdir()
    (partial / "partial.mp4").write_bytes(b"unfinished")
    collect_task(plan, tmp_path, 0, FakeRuntime(), resume=True)
    assert list((tmp_path / "task-00").glob("abandoned-*/partial.mp4"))


def test_resume_rejects_new_plan_and_concurrent_writer(plan, release):
    _, collection, _, _ = release
    with pytest.raises(ValueError, match="identical"):
        collect_task(replace(plan, seed=9), collection, 0, FakeRuntime(), resume=True)
    (collection / "task-00.lock").mkdir()
    with pytest.raises(FileExistsError):
        collect_task(plan, collection, 0, FakeRuntime(), resume=True)


def test_receipt_cannot_relabel_a_success_as_failure(plan, release):
    _, collection, _, _ = release
    directory = collection / "task-00/attempt-0000"
    receipt = json.loads((directory / "receipt.json").read_text())
    receipt["ever_success"] = False
    (directory / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="outcome/geometry"):
        read_receipt(directory, plan)


def test_receipt_cannot_move_an_episode_to_another_task(plan, release):
    _, collection, _, _ = release
    directory = collection / "task-00/attempt-0000"
    receipt = json.loads((directory / "receipt.json").read_text())
    receipt["episode_id"] = "libero_10/task-01/attempt-0000"
    (directory / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="identity"):
        read_receipt(directory, plan)


def test_interventions_are_seeded_and_do_not_modify_past_actions(plan):
    original = np.ones((1, 7), np.float32) * 0.5
    def act(step, mode):
        return perturb_action(original, mode=mode, step=step, start_step=2,
                              noise_std=0.35, rng=np.random.default_rng(2026))
    np.testing.assert_array_equal(act(1, "action_noise"), original)
    np.testing.assert_array_equal(act(3, "none"), original)
    np.testing.assert_array_equal(act(3, "action_noise"), act(3, "action_noise"))
    assert not np.array_equal(act(3, "action_noise"), original)
    np.testing.assert_array_equal(act(2, "hold_open"), [[0, 0, 0, 0, 0, 0, -1]])
    np.testing.assert_array_equal(original, np.full((1, 7), 0.5))


def test_release_has_native_manifest_and_verified_final_frames(plan, release):
    root, _, _, rows = release
    episodes, source = read_manifest(root / "episodes.json")
    assert len(episodes) == 4 and all(e.split == "unassigned" for e in episodes)
    assert source["plan_sha256"] == plan.sha256
    verify_release(root)
    validate_video(episodes[0].video_path, 9, 4)
    with pytest.raises(ValueError, match="frame count"):
        validate_video(episodes[0].video_path, 8, 4)
    assert len(json.loads((root / "attempt-ledger.json").read_text())) == 4
    config = WindowConfig(frames_per_clip=2, context_clips=2, context_stride=1,
                          window_stride=1, future_offsets_seconds=(0.25,))
    dataset = VideoWindowDataset(root / "episodes.json", config, "unassigned")
    assert len(dataset) == 4 * 7
    assert dataset[0]["cutoff_seconds"] == 0.5
    assert rows[0]["duration_seconds"] == 2


def test_upload_inventory_blocks_extra_files_and_mutations(plan, release):
    root, _, _, _ = release
    (root / ".env").write_text("secret fixture")
    with pytest.raises(ValueError, match="inventory"):
        upload_release(plan, root, api=SimpleNamespace())
    (root / ".env").unlink()
    (root / "README.md").write_text("modified")
    with pytest.raises(ValueError, match="checksum"):
        verify_release(root)


def test_upload_only_uses_complete_release_and_publishes_card_last(plan, release):
    root, _, _, _ = release
    calls = []
    class API:
        def create_repo(self, *args, **kwargs):
            calls.append(("create", args, kwargs))
        def upload_folder(self, **kwargs):
            calls.append(("folder", kwargs))
            return SimpleNamespace(oid="release-commit")
        def upload_file(self, **kwargs):
            calls.append(("card", kwargs))
            return SimpleNamespace(oid="card-commit")
    result = upload_release(plan, root, api=API())
    assert result["commit"] == "card-commit"
    assert calls[0][2]["private"] is False
    assert calls[1][1]["folder_path"] == str(root)
    assert calls[1][1]["path_in_repo"] == f"releases/{plan.sha256}"
    assert calls[2][1]["parent_commit"] == "release-commit"


def test_native_huggingface_dataset_is_distinct_from_torch(release):
    datasets = pytest.importorskip("datasets")
    root, _, _, _ = release
    ds = load_release(root, cache_dir=str(root.parent / "hf-cache"))
    assert isinstance(ds, datasets.Dataset) and len(ds) == 4
    assert isinstance(ds.features["video"], datasets.Video)
    assert ds.features["video"].decode is False
    assert Path(ds[0]["video"]["path"]).is_file()


def test_release_scope_keeps_original_receipts_and_seals_the_selected_tasks(tmp_path, plan):
    plan = replace(plan, task_ids=[0, 1, 2])
    collection, root = tmp_path / "collection", tmp_path / "partial"
    for task in (0, 2):
        collect_task(plan, collection, task, FakeRuntime())
    with pytest.raises(FileNotFoundError, match="task-01"):
        prepare_release(plan, collection, root)
    assert not root.exists()

    scope_path = tmp_path / "scope.json"
    scope_path.write_text(json.dumps({"schema_version": 1, "collection_plan_sha256": plan.sha256,
                                     "task_ids": [0, 2]}))
    scope = ReleaseScope.read(scope_path)
    rows = prepare_release(plan, collection, root, scope=scope)
    episodes, source = read_manifest(root / "episodes.json")
    assert len(episodes) == len(rows) == 8
    assert {r["task_id"] for r in rows} == {0, 2}
    assert {r["plan_sha256"] for r in rows} == {plan.sha256}
    assert source["plan_sha256"] == plan.sha256
    assert source["release_scope_sha256"] == scope.sha256
    assert ReleaseScope.read(root / "release-scope.json") == scope
    assert f"releases/{scope.sha256}/videos" in (root / "README.md").read_text()
    assert "release-scope.json" in verify_release(root)
    with pytest.raises(ValueError, match="sealed release scope differs"):
        upload_release(plan, root, api=SimpleNamespace())
    calls = []
    api = SimpleNamespace(
        create_repo=lambda *args, **kwargs: None,
        upload_folder=lambda **kwargs: calls.append(kwargs) or SimpleNamespace(oid="folder"),
        upload_file=lambda **kwargs: SimpleNamespace(oid="card"),
    )
    result = upload_release(plan, root, scope=scope, api=api)
    assert result["release_path"] == calls[0]["path_in_repo"] == f"releases/{scope.sha256}"
    with pytest.raises(ValueError, match="sealed release scope differs"):
        validate_hf_release(plan, root)
    pytest.importorskip("datasets")
    report = validate_hf_release(plan, root, scope=scope)
    assert report["rows"] == 8
    assert report["tasks"] == {0: {"successes": 3, "failures": 1}, 2: {"successes": 3, "failures": 1}}


@pytest.mark.parametrize("tasks", [(), (2, 0), (0, 0), (3,), (False,), (0, 1, 2)])
def test_release_scope_rejects_invalid_task_membership(plan, tasks):
    plan = replace(plan, task_ids=[0, 1, 2])
    with pytest.raises(ValueError, match="proper subset"):
        ReleaseScope(1, plan.sha256, tasks).validate(plan)


def test_release_scope_must_reference_the_exact_original_plan(plan):
    with pytest.raises(ValueError, match="different collection plan"):
        ReleaseScope(1, "a" * 64, (0,)).validate(plan)


def test_all_attempts_includes_a_quota_miss_and_preserves_outcomes(tmp_path, plan):
    plan = replace(plan, task_ids=[0, 1])
    collection, root = tmp_path / "collection", tmp_path / "inventory"
    collect_task(plan, collection, 0, FakeRuntime())
    with pytest.raises(RuntimeError, match="budget exhausted"):
        collect_task(plan, collection, 1, FakeRuntime(always_success=True))
    scope = ReleaseScope(1, plan.sha256, (0, 1), selection="all-attempts")
    rows = prepare_release(plan, collection, root, scope=scope)
    assert len(rows) == 10 and all(r["plan_sha256"] == plan.sha256 for r in rows)
    assert ReleaseScope.read(root / "release-scope.json") == scope
    assert read_manifest(root / "episodes.json")[1]["release_scope"]["selection"] == "all-attempts"
    assert sum(r["ever_success"] for r in rows) == 9
    pytest.importorskip("datasets")
    report = validate_hf_release(plan, root, scope=scope)
    assert report["rows"] == 10
    assert report["tasks"][1] == {"successes": 6, "failures": 0}


def test_publish_reads_back_the_pinned_commit_and_resumes_verification(tmp_path, monkeypatch, plan, release):
    datasets = pytest.importorskip("datasets")
    import huggingface_hub
    from cv_final_project.video import publish_libero

    root, _, _, rows = release
    receipt_path = tmp_path / "receipt.json"
    revision = "c" * 40
    remote = SimpleNamespace(repo_id=plan.repo_id, path=f"releases/{plan.sha256}", downloads=[])
    uploads = []

    def upload(plan, release, *, scope, api):
        uploads.append(release)
        return {"repo_id": plan.repo_id, "release_path": remote.path, "commit": revision}

    def readback(repo_id, *, split, revision, token):
        assert (repo_id, split, revision, token) == (remote.repo_id, "train", "c" * 40, "fake-token")
        return datasets.Dataset.from_list(rows)

    def download(repo_id, name, *, token, revision, repo_type):
        assert (repo_id, token, revision, repo_type) == (remote.repo_id, "fake-token", "c" * 40, "dataset")
        remote.downloads.append(name)
        if len(remote.downloads) == 1:
            return root / "README.md"  # Simulate a checksum mismatch during readback.
        return root / name.removeprefix(remote.path + "/")

    monkeypatch.setattr(publish_libero, "upload_release", upload)
    monkeypatch.setattr(datasets, "load_dataset", readback)
    monkeypatch.setattr(publish_libero, "validate_hf_release", lambda *a, **kw: {"tasks": {0: {"successes": 3, "failures": 1}}})
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "fake-token")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)

    with pytest.raises(ValueError, match="checksum mismatch"):
        publish_libero.publish(plan, root, receipt_path)
    pending = json.loads(receipt_path.read_text())
    assert pending["verification"] == "pending" and pending["commit"] == revision

    verified = publish_libero.publish(plan, root, receipt_path)
    assert uploads == [root]
    assert verified["verification"] == {"rows": 4, "sampled_videos": 2, "sampled_trajectories": 2}


def test_labels_bind_real_writer_and_censor_tails(release, tmp_path):
    root, _, _, _ = release
    config = WindowConfig(frames_per_clip=2, context_clips=2, context_stride=1,
                          window_stride=1, future_offsets_seconds=(0.25,))
    class Encoder:
        device = "cpu"
        def encode(self, clips):
            return np.ones((len(clips), 5), np.float32)
    cache = tmp_path / "cache"
    cache_features(root / "episodes.json", config, "unassigned", Encoder(), cache)
    target = tmp_path / "targets.json"
    counts = labels(root / "episodes.json", cache / "manifest.json", target, 0.5)
    report = json.loads(target.read_text())
    assert report["cache_manifest_sha256s"] == [digest(cache / "manifest.json")]
    assert counts == {"windows": 28, "supervised": 23.0, "positive": 6.0}
    by_id = {r["sample_id"]: r["target"] for r in report["records"]}
    assert by_id["libero_10/task-00/attempt-0000/window-00000004"] == [1.0, 1.0]
    assert by_id["libero_10/task-00/attempt-0000/window-00000006"] == [0.0, 0.0]  # already successful
    assert by_id["libero_10/task-00/attempt-0002/window-00000005"] == [0.0, 0.0]  # censored failure tail
    assert by_id["libero_10/task-00/attempt-0002/window-00000000"] == [0.0, 1.0]
    pytest.importorskip("torch")
    from cv_final_project.libero_embedding_data import LiberoEmbeddingDataset
    ds = LiberoEmbeddingDataset(root / "episodes.json", cache / "manifest.json",
                                split="unassigned", target_manifest=target)
    assert tuple(ds[0]["target"].shape) == (2,)


def test_labels_reject_an_unrelated_cache(release, tmp_path):
    root, _, _, _ = release
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"manifest_sha256": "0" * 64, "windows": []}))
    with pytest.raises(ValueError, match="exact source"):
        labels(root / "episodes.json", cache, tmp_path / "targets.json", 3)


@pytest.mark.parametrize("change", ["success_length", "nan_action", "early_terminal", "frames", "short"])
def test_invalid_rollouts_cannot_get_success_receipts(plan, tmp_path, change):
    result = rollout()
    if change == "success_length":
        result["success"] = np.zeros(7, bool)
    elif change == "nan_action":
        result["actions"][0, 0] = np.nan
    elif change == "early_terminal":
        result["terminated"][1] = True
    elif change == "short":
        result = {k: v[:-1] for k, v in result.items()}
    else:
        result["frames"] = np.zeros((2,), np.uint8)
    with pytest.raises(ValueError):
        save_episode(tmp_path / "episode", result, {}, plan)
    assert not (tmp_path / "episode/receipt.json").exists()
