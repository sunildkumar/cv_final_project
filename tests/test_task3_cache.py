import argparse
import json

import numpy as np
import pytest

from cv_final_project import task3_cache as cache
from cv_final_project.video.server import write_rgb_video


def test_distributed_cache_alignment_resume_and_integrity(tmp_path, monkeypatch):
    root = tmp_path / "episodes"
    output = tmp_path / "cache"
    for scene in range(2):
        directory = root / f"scene-{scene:04d}" / "attempt-0"
        directory.mkdir(parents=True)
        video = directory / "episode.mp4"
        frames = [np.full((16, 16, 3), 4 * i, np.uint8) for i in range(35)]
        write_rgb_video(video, frames, 20)
        receipt = dict(
            episode_id=str(scene), scene_id=scene, split="validation", frames=35,
            fps=20, first_success_frame=None, video_sha256=cache.digest(video),
            scene_sha256=str(scene), noise_std=0., plan_sha256="plan",
        )
        (directory / "receipt.json").write_text(json.dumps(receipt))

    calls = []

    def encode(clips):
        calls.append(clips.shape)
        values = clips[:, 0, -1, 0, 0].astype(np.float32)
        return np.repeat(values[:, None], 1024, axis=1)

    monkeypatch.setattr(cache, "load_encoder", lambda *args: encode)
    args = argparse.Namespace(root=root, output=output, encoder="vjepa", expected=2,
                              follow=False, qualify=False, merge=False, shards=2, shard=0, device="cpu", batch_size=1)
    waiting = root / "scene-0001" / "attempt-0" / "receipt.json"
    staged = waiting.rename(waiting.with_suffix(".pending"))
    monkeypatch.setattr(cache.time, "sleep", lambda seconds: staged.rename(waiting))
    args.follow = True
    cache.run(args)
    args.follow = False
    cache.run(args)
    assert calls == [(1, 3, 16, 16, 16)] * 2
    manifest = output / "vjepa" / "manifest.jsonl"
    with pytest.raises(FileNotFoundError):
        cache.run(argparse.Namespace(**(vars(args) | dict(merge=True, shards=1))))
    assert not manifest.exists()

    args.shard = 1
    cache.run(args)
    args.merge, args.shards, args.shard = True, 1, 0
    cache.run(args)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert [row["scene_id"] for row in rows] == [0, 1]
    assert rows[0]["split"] == "val"
    target = manifest.parent / rows[0]["path"]
    assert cache.digest(target) == rows[0]["sha256"]
    with np.load(target) as payload:
        arrays = dict(payload)
    np.testing.assert_allclose(arrays["embeddings"][:, 0], [60, 124], atol=4)
    arrays["embeddings"][0, 0] += 1
    np.savez(target, **arrays)
    with pytest.raises(ValueError, match="corrupt"):
        cache.run(args)


def test_reset_uses_only_verified_shared_image(tmp_path):
    import hashlib

    image = np.full((16, 16, 3), 71, np.uint8)
    row = dict(episode_id="task3-moderate/scene-0000/attempt-1",
               initial_frame_sha256=hashlib.sha256(image.tobytes()).hexdigest())
    with pytest.raises(FileNotFoundError):
        cache.reset_image(tmp_path, row)
    np.save(tmp_path / "reset.npy", image)
    decoded, metadata = cache.reset_image(tmp_path, row)
    np.testing.assert_array_equal(decoded, image)
    assert metadata["reset_rgb_sha256"] == row["initial_frame_sha256"]
    np.save(tmp_path / "reset.npy", image + 1)
    with pytest.raises(ValueError, match="hash mismatch"):
        cache.reset_image(tmp_path, row)


def test_legacy_reset_uses_canonical_first_video(tmp_path):
    first = tmp_path / "attempt-0"
    first.mkdir()
    frames = [np.full((16, 16, 3), v, np.uint8) for v in (20, 200)]
    video = first / "episode.mp4"
    write_rgb_video(video, frames, 20)
    row = dict(episode_id="task3/scene-0000/attempt-4", initial_frame_sha256="shared")
    (first / "receipt.json").write_text(json.dumps(dict(row, video_sha256=cache.digest(video))))
    image, metadata = cache.reset_image(tmp_path, row)
    np.testing.assert_allclose(image, 20, atol=4)
    assert metadata["reset_source"] == "attempt-0 decoded frame 0"
    cache.validate(np.zeros((1, 1024), np.float32), dict(row, frame_source="reset"))


def test_reset_merge_rejects_attempt_specific_features(tmp_path, monkeypatch):
    import hashlib

    scene = tmp_path / "scene-0000"
    scene.mkdir()
    image = np.full((16, 16, 3), 71, np.uint8)
    np.save(scene / "reset.npy", image)
    for attempt in range(2):
        directory = scene / f"attempt-{attempt}"
        directory.mkdir()
        video = directory / "episode.mp4"
        video.write_bytes(b"unused by raw reset")
        receipt = dict(episode_id=f"episode-{attempt}", scene_id=0, split="test", frames=65,
                       fps=20, first_success_frame=None, video_sha256=cache.digest(video),
                       initial_frame_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                       scene_sha256="scene", noise_std=0., plan_sha256="plan")
        (directory / "receipt.json").write_text(json.dumps(receipt))
    calls = []

    def encode(clips):
        assert clips.shape == (1, 3, 1, 16, 16)
        assert np.all(clips == 71)
        calls.append(1)
        return np.full((1, 1024), len(calls), np.float32)

    monkeypatch.setattr(cache, "load_encoder", lambda *args: encode)
    args = argparse.Namespace(root=tmp_path, output=tmp_path / "cache", encoder="reset",
                              expected=2, follow=False, qualify=False, merge=False, shards=1,
                              shard=0, device="cpu", batch_size=1)
    with pytest.raises(ValueError, match="differ within scene"):
        cache.run(args)
    assert not (args.output / "reset/manifest.jsonl").exists()
