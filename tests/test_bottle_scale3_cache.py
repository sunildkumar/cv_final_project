from types import SimpleNamespace

import pytest

from cv_final_project.video import bottle_scale3_cache as cache


def test_cache_membership_rejects_same_content_across_splits():
    rows = [
        dict(group_id=group, split=split, video_sha256="same-content")
        for group, split in (("scene-1", "train"), ("scene-2", "validation"))
        for _ in range(5)
    ]
    with pytest.raises(ValueError, match="video hash crosses roles"):
        cache.role_counts(rows)


def test_scale3_rejects_roles_and_paths_outside_frozen_campaign():
    roles = {f"goal2-scene-{scene:04d}": split for scene, split in cache.membership().items()}
    group = "goal2-scene-1000"
    row = dict(group_id=group, split=roles[group], episode_id=f"{group}-attempt-0",
               video_path="/archive/parts/part-00/scene-1000/attempt-0/full.mp4")
    cache.verify_scale3_row(row, roles)
    wrong_split = "validation" if roles[group] == "train" else "train"
    for invalid in (
        dict(row, split=wrong_split),
        dict(row, video_path="/archive/scene-0760/attempt-0/full.mp4"),
        dict(row, group_id="goal2-scene-0760", episode_id="goal2-scene-0760-attempt-0",
             video_path="/archive/scene-0760/attempt-0/full.mp4"),
        dict(row, group_id="goal2-scene-3570", episode_id="goal2-scene-3570-attempt-0",
             video_path="/archive/scene-3570/attempt-0/full.mp4"),
    ):
        with pytest.raises(ValueError, match="frozen development assignment differs"):
            cache.verify_scale3_row(invalid, roles)


def test_cache_capacity_checks_bytes_and_inodes(monkeypatch, tmp_path):
    plan = {"payload_budget": {"new_raw_bytes": 10, "pooled_bytes": 10, "conservative_new_inodes": 8}}
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda _: SimpleNamespace(free=21))
    monkeypatch.setattr(cache.os, "statvfs", lambda _: SimpleNamespace(f_files=10, f_favail=9))
    with pytest.raises(ValueError, match="free bytes"):
        cache.require_capacity(tmp_path, plan)
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**40))
    monkeypatch.setattr(cache.os, "statvfs", lambda _: SimpleNamespace(f_files=10, f_favail=7))
    with pytest.raises(ValueError, match="free inodes"):
        cache.require_capacity(tmp_path, plan)


def test_legacy_payload_alias_preserves_source_and_rejects_changes(tmp_path):
    token_file = tmp_path / "v1.npy"
    token_file.write_bytes(b"immutable raw token bytes")
    video = tmp_path / "full.mp4"
    video.write_bytes(b"immutable video bytes")
    stage = tmp_path / "stage"
    stage.mkdir()
    row = dict(episode_id="scene-attempt-0", group_id="scene", split="train", frames_total=16,
               ends=[15], video_path=str(video), video_sha256=cache.digest(video),
               tokens_path=str(token_file), tokens_sha256=cache.digest(token_file),
               tokens_identity=cache.source_identity(token_file))
    record = cache.reuse_episode(stage, row)
    assert (stage / record["path"]).samefile(token_file)
    assert token_file.read_bytes() == b"immutable raw token bytes"

    token_file.write_bytes(b"modified token payload")
    with pytest.raises(ValueError, match="legacy array or shared filesystem changed"):
        cache.verify_legacy(row, stage, verify_hashes=True)


def test_interrupted_worker_requires_hashed_reconciliation(tmp_path):
    run = tmp_path / "floodcity-2-build.example"
    run.mkdir()
    (run / "start").write_text(
        "mode=build\nplan=sha\nsource=head\nhost=floodcity\nuuid=GPU-abc\n"
    )
    (run / "finish").write_text("exit=1 utc=when\n")
    folder = tmp_path / "episodes" / "scene-123-attempt-0"
    folder.mkdir(parents=True)
    record = dict(run=run.name, source="head", host="floodcity", gpu="GPU-abc",
                  runtime={}, plan_sha256="sha")
    cache.write_json(folder / "owner.json", record)
    cache.write_json(folder / "receipt.json", record)
    with pytest.raises(FileNotFoundError):
        cache.verify_worker(tmp_path, folder, "sha", "head")
    cache.write_json(run / "reconciled.json", dict(start_sha256=cache.digest(run / "start"),
        finish_sha256=cache.digest(run / "finish"), retained={folder.name: cache.digest(folder / "receipt.json")}))
    assert cache.verify_worker(tmp_path, folder, "sha", "head") == run.name
    cache.write_json(folder / "receipt.json", dict(**record, unexpected=True))
    with pytest.raises(ValueError, match="not retained"):
        cache.verify_worker(tmp_path, folder, "sha", "head")
    with pytest.raises(ValueError, match="launch identity"):
        cache.verify_worker(tmp_path, folder, "sha", "another-source")


def test_recovery_keeps_valid_payloads_and_preserves_failed_evidence(monkeypatch, tmp_path):
    run = tmp_path / "floodcity-2-build.example"
    run.mkdir()
    (run / "start").write_text("start evidence\n")
    (run / "finish").write_text("exit=1 utc=when\n")
    start = dict(host="floodcity", uuid="GPU-abc", source="head", plan="sha")
    episodes = []
    for name in ("valid", "partial"):
        episodes.append(dict(episode_id=name, cohort="scale3"))
        folder = tmp_path / "episodes" / name
        folder.mkdir(parents=True)
        owner = dict(run=run.name, plan_sha256="sha", source="head", host="floodcity",
                     gpu="GPU-abc", runtime={})
        cache.write_json(folder / "owner.json", owner)
        (folder / "tokens.npy").write_bytes(name.encode())
        if name == "valid":
            cache.write_json(folder / "receipt.json", owner)
    monkeypatch.setattr(cache, "audit_episode", lambda stage, row, sha: None)
    cache.recover_claims(tmp_path, "sha", {"episodes": episodes}, run, start)
    receipt = cache.read(run / "reconciled.json")
    assert set(receipt["retained"]) == {"valid"}
    assert set(receipt["archived"]) == {"partial"}
    assert (tmp_path / "episodes/valid/tokens.npy").read_bytes() == b"valid"
    assert not (tmp_path / "episodes/partial").exists()
    archive = tmp_path / "failed-claims" / run.name / "partial"
    assert (archive / "tokens.npy").read_bytes() == b"partial"
    assert cache.read(archive / "owner.json")["run"] == run.name


def test_claim_publication_is_atomic_and_cannot_replace_an_owner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    episodes = tmp_path / "episodes"
    episodes.mkdir()
    final = episodes / "episode"
    with ThreadPoolExecutor(max_workers=2) as pool:
        writers = list(pool.map(lambda owner: cache.prepare_claim(tmp_path, final, dict(owner=owner)),
                                ("first", "second")))
    assert writers.count(True) == 1
    winning_owner = ("first", "second")[writers.index(True)]
    assert cache.read(final / "owner.json") == {"owner": winning_owner}
    assert not cache.prepare_claim(tmp_path, final, dict(owner="replacement"))
    assert cache.read(final / "owner.json") == {"owner": winning_owner}


def test_claim_interruption_before_owner_publish_leaves_no_final_claim(monkeypatch, tmp_path):
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    final = episodes / "episode"

    def interrupt(*_):
        raise RuntimeError("interrupted preparing owner")

    monkeypatch.setattr(cache, "write_json", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        cache.prepare_claim(tmp_path, final, dict(owner="first"))
    assert not final.exists()


def test_recovery_can_resume_between_failure_record_and_archive(monkeypatch, tmp_path):
    from pathlib import Path

    run = tmp_path / "floodcity-2-build.example"
    run.mkdir()
    (run / "start").write_text("evidence")
    folder = tmp_path / "episodes/partial"
    folder.mkdir(parents=True)
    cache.write_json(folder / "owner.json", dict(run=run.name))
    plan = {"episodes": [dict(episode_id="partial", cohort="scale3")]}
    rename = Path.rename

    def interrupt_once(path, target):
        if path == folder:
            raise RuntimeError("stopped after writing failure record")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", interrupt_once)
    with pytest.raises(RuntimeError, match="stopped"):
        cache.recover_claims(tmp_path, "sha", plan, run, {})
    evidence_sha = cache.digest(folder / "failure.json")
    monkeypatch.setattr(Path, "rename", rename)
    cache.recover_claims(tmp_path, "sha", plan, run, {})
    cache.recover_claims(tmp_path, "sha", plan, run, {})
    assert cache.digest(tmp_path / "failed-claims" / run.name / "partial/failure.json") == evidence_sha
    assert cache.read(run / "reconciled.json")["archived"]["partial"] == evidence_sha
