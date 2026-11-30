"""Tiny real video/Parquet CPU fixtures; no network or pretrained weights."""
from dataclasses import replace
from fractions import Fraction
import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cv_final_project.video.data import (
    Episode, VideoWindowDataset, WindowConfig, collate_windows, decode_rgb,
    iter_batches, make_torch_dataloader, read_manifest, write_manifest,
)
from cv_final_project.video.encoder import cache_features
from cv_final_project.video.lerobot import import_lerobot
from cv_final_project.video.server import policy_command, write_rgb_video


def write_lossless(path, count=12, fps=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = np.stack([np.full((16, 16, 3), i * 10, dtype=np.uint8) for i in range(count)])
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=fps)
        stream.width = stream.height = 16
        stream.pix_fmt = "bgr0"
        for i, image in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return frames


@pytest.fixture
def recording(tmp_path):
    video = tmp_path / "shared.mkv"
    frames = write_lossless(video)
    episodes = [Episode("first", "train", "task a", "external", "shared.mkv", tuple(np.arange(6) / 10), 10),
                Episode("second", "test", "task b", "external", "shared.mkv", tuple(np.arange(6) / 10), 10, 0.6)]
    manifest = tmp_path / "episodes.json"
    write_manifest(manifest, episodes, {"kind": "local-test"})
    return manifest, episodes, frames


def small_config(**values):
    return WindowConfig(**(dict(frames_per_clip=2, context_clips=2, context_stride=1,
                                window_stride=1, future_offsets_seconds=(0.1, 0.2)) | values))


def test_shared_video_offsets_causality_and_future_mask(recording):
    manifest, _, _ = recording
    train = VideoWindowDataset(manifest, small_config(), "train")
    test = VideoWindowDataset(manifest, small_config(), "test")
    assert len(train) == 4
    first = train[0]
    assert first["observed"].shape == (2, 3, 2, 16, 16)
    np.testing.assert_array_equal(first["observed"][:, 0, :, 0, 0], [[0, 10], [10, 20]])
    np.testing.assert_array_equal(test[0]["observed"][:, 0, :, 0, 0], [[60, 70], [70, 80]])
    np.testing.assert_array_equal(first["future"][:, 0, :, 0, 0], [[30, 40], [40, 50]])
    assert np.all(first["future_times"][:, 0] > first["cutoff_seconds"])
    second = train[1]
    np.testing.assert_array_equal(second["future_mask"], [True, False])
    assert not second["future"][1].any()
    assert np.isnan(second["future_times"][1]).all()
    last = train[3]
    assert not last["future_mask"].any() and not last["future"].any()
    assert last["observed"].max() == 50
    assert test[0]["cutoff_seconds"] == pytest.approx(0.2)


def test_decoder_order_duplicates_seek_and_no_future_selection(recording):
    manifest, _, frames = recording
    actual = decode_rgb(manifest.parent / "shared.mkv", np.array([0.9, 0.4, 0.9, 0.05]), 0.06)
    np.testing.assert_array_equal(actual, frames[[9, 4, 9, 0]])
    with pytest.raises(ValueError, match="ended"):
        decode_rgb(manifest.parent / "shared.mkv", np.array([5.0]), 0.05)
    with pytest.raises(ValueError):
        decode_rgb(manifest.parent / "shared.mkv", np.array([np.nan]), 0.05)


def test_batching_resize_shuffle_and_episode_identity(recording):
    manifest, _, _ = recording
    dataset = VideoWindowDataset(manifest, small_config(resize=(8, 12)), "train")
    batches = list(iter_batches(dataset, 3))
    assert batches[0]["observed"].shape == (3, 2, 3, 2, 8, 12)
    assert batches[1]["observed"].shape[0] == 1
    assert len(list(iter_batches(dataset, 3, drop_last=True))) == 1
    first = [b["window_start_frame"].tolist() for b in iter_batches(dataset, 2, True, 9)]
    second = [b["window_start_frame"].tolist() for b in iter_batches(dataset, 2, True, 9)]
    assert first == second and batches[0]["episode_id"] == ["first"] * 3
    with pytest.raises(ValueError):
        collate_windows([])
    with pytest.raises(ValueError, match="shapes differ"):
        collate_windows([{"x": np.zeros((2,))}, {"x": np.zeros((3,))}])


@pytest.mark.parametrize("values", [
    {"fps": 0}, {"fps": float("nan")}, {"timestamps": ()},
    {"timestamps": (0, 0)}, {"timestamps": (0, 0.2)},
    {"video_offset_seconds": -1}, {"split": ""},
])
def test_invalid_episodes(recording, values):
    with pytest.raises(ValueError):
        replace(recording[1][0], **values)


@pytest.mark.parametrize("values", [
    {"frames_per_clip": 0}, {"context_clips": 1.5}, {"window_stride": 0},
    {"future_offsets_seconds": ()}, {"future_offsets_seconds": (0,)},
    {"future_offsets_seconds": (0.2, 0.1)}, {"future_offsets_seconds": (0.1, 0.1)},
    {"future_offsets_seconds": (float("inf"),)}, {"resize": (1,)}, {"resize": (0, 2)},
])
def test_invalid_window_config(values):
    with pytest.raises(ValueError):
        small_config(**values)


def test_bad_manifest_splits_and_indices(recording):
    manifest, episodes, _ = recording
    with pytest.raises(FileExistsError):
        write_manifest(manifest, episodes, {})
    with pytest.raises(ValueError, match="unique"):
        write_manifest(manifest.parent / "duplicate.json", [episodes[0], replace(episodes[0], split="test")], {})
    with pytest.raises(ValueError, match="no episodes"):
        VideoWindowDataset(manifest, small_config(), "absent")
    with pytest.raises(ValueError, match="no complete"):
        VideoWindowDataset(manifest, WindowConfig(), "train")
    with pytest.raises(ValueError, match="align"):
        VideoWindowDataset(manifest, small_config(future_offsets_seconds=(0.15,)), "train")
    dataset = VideoWindowDataset(manifest, small_config(), "train")
    for index in (-1, len(dataset), 0.5):
        with pytest.raises(IndexError):
            dataset[index]
    contents = json.loads(manifest.read_text())
    contents["episodes"].append(contents["episodes"][0] | {"split": "test"})
    corrupt = manifest.parent / "corrupt.json"
    corrupt.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="duplicate"):
        read_manifest(corrupt)


@pytest.fixture
def lerobot_fixture(tmp_path):
    root = tmp_path / "lerobot"
    camera = "observation.images.image"
    write_lossless(root / f"videos/{camera}/chunk-000/file-000.mkv")
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    info = {"codebase_version": "v3.0", "fps": 10,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mkv",
            "features": {camera: {"dtype": "video"}}}
    (root / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(pa.Table.from_pylist([
        {"task_index": 0, "__index_level_0__": "microwave"},
        {"task_index": 1, "__index_level_0__": "stove"},
    ]), root / "meta/tasks.parquet")
    rows = [{"episode_index": e, "length": 6, "data/chunk_index": 0, "data/file_index": 0,
             f"videos/{camera}/chunk_index": 0, f"videos/{camera}/file_index": 0,
             f"videos/{camera}/from_timestamp": e * 0.6,
             f"videos/{camera}/to_timestamp": (e + 1) * 0.6} for e in (0, 1)]
    pq.write_table(pa.Table.from_pylist(rows), root / "meta/episodes/chunk-000/file-000.parquet")
    (root / "data/chunk-000").mkdir(parents=True)
    frames = [{"episode_index": e, "frame_index": i, "timestamp": i / 10, "task_index": e}
              for e in (0, 1) for i in range(6)]
    pq.write_table(pa.Table.from_pylist(frames), root / "data/chunk-000/file-000.parquet")
    return root


def test_actual_v3_schema_import_and_decode(lerobot_fixture, tmp_path):
    manifest = tmp_path / "imported.json"
    episodes = import_lerobot(lerobot_fixture, manifest, [1], split="validation", repo_id="test/source", revision="abc")
    assert episodes[0].task == "stove" and episodes[0].video_offset_seconds == pytest.approx(0.6)
    assert episodes[0].episode_id == "test/source@abc/1"
    sample = VideoWindowDataset(manifest, small_config(), "validation")[0]
    assert sample["observed"].min() == 60 and sample["observed"].max() == 80
    with pytest.raises(FileExistsError):
        import_lerobot(lerobot_fixture, manifest, [1])
    with pytest.raises(ValueError, match="missing"):
        import_lerobot(lerobot_fixture, tmp_path / "missing.json", [99])
    with pytest.raises(ValueError, match="camera"):
        import_lerobot(lerobot_fixture, tmp_path / "camera.json", [0], camera="nope")
    path = lerobot_fixture / "meta/info.json"
    info = json.loads(path.read_text())
    info["data_path"] = "../../outside.parquet"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="escapes"):
        import_lerobot(lerobot_fixture, tmp_path / "escape.json", [0])


def test_import_rejects_missing_episode_frames(lerobot_fixture, tmp_path):
    path = lerobot_fixture / "data/chunk-000/file-000.parquet"
    pq.write_table(pq.read_table(path).slice(1), path)
    with pytest.raises(ValueError, match="incomplete"):
        import_lerobot(lerobot_fixture, tmp_path / "bad.json", [0])


class MeanTestEncoder:
    device = "cpu"
    def __init__(self):
        self.calls = []
    def encode(self, clips):
        self.calls.append(len(clips))
        return clips.mean(axis=(2, 3, 4)).astype(np.float32)


def test_cache_excludes_invalid_future_targets(recording, tmp_path):
    manifest, _, _ = recording
    encoder, root = MeanTestEncoder(), tmp_path / "features"
    report = cache_features(manifest, small_config(), "train", encoder, root)
    assert report["cached_windows"] == 4
    with np.load(root / "00000000.npz", allow_pickle=False) as sample:
        np.testing.assert_array_equal(sample["observed_embeddings"][:, 0], [5, 15])
        np.testing.assert_array_equal(sample["future_embeddings"][:, 0], [35, 45])
    with np.load(root / "00000001.npz", allow_pickle=False) as sample:
        assert not sample["future_mask"][1] and not sample["future_embeddings"][1].any()
    assert encoder.calls == [2, 2, 2, 1, 2, 2]
    with pytest.raises(FileExistsError):
        cache_features(manifest, small_config(), "train", encoder, root)


def test_cli_import_inspect_and_no_overwrite(lerobot_fixture, tmp_path):
    from cv_final_project.video.__main__ import main
    manifest, config, output = tmp_path / "manifest.json", tmp_path / "config.json", tmp_path / "inspection"
    config.write_text(json.dumps(dict(frames_per_clip=2, context_clips=2, context_stride=1,
                                     window_stride=1, future_offsets_seconds=[0.1, 0.2])))
    assert main(["import", "--root", str(lerobot_fixture), "--output", str(manifest), "--episode-ids", "0"]) == 0
    assert main(["inspect", "--manifest", str(manifest), "--config", str(config), "--output", str(output)]) == 0
    assert (output / "observed-preview.png").is_file()
    assert json.loads((output / "report.json").read_text())["windows"] == 4
    with pytest.raises(SystemExit) as exc:
        main(["inspect", "--manifest", str(manifest), "--config", str(config), "--output", str(output)])
    assert exc.value.code == 2


def test_server_video_writer_and_policy_command(tmp_path):
    rgb = np.full((4, 16, 16, 3), 100, dtype=np.uint8)
    path = tmp_path / "recorded.mp4"
    write_rgb_video(path, rgb, 10)
    np.testing.assert_allclose(decode_rgb(path, np.arange(4) / 10, 0.051), rgb, atol=3)
    command = policy_command("/checkpoint", "/run", "libero_10", 3, 7, 12, {"a": "b"})
    assert "--eval.n_episodes=1" in command and "--eval.recording=true" in command
    assert "--eval.recording_repo_id" not in " ".join(command)
    assert "--env.task_ids=[3]" in command and "--eval.max_episode_steps=12" in command


def test_optional_torch_dataloader(recording):
    torch = pytest.importorskip("torch")
    loader = make_torch_dataloader(VideoWindowDataset(recording[0], small_config(), "train"), batch_size=2)
    batch = next(iter(loader))
    assert batch["observed"].device.type == "cpu" and batch["observed"].dtype == torch.uint8
    assert batch["observed"].shape == (2, 2, 3, 2, 16, 16)


def test_fetch_is_revision_pinned_bounded_and_selects_files(lerobot_fixture, tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace
    import cv_final_project.video.lerobot as adapter
    files = {str(p.relative_to(lerobot_fixture)): p for p in lerobot_fixture.rglob('*') if p.is_file()}
    sha = 'a' * 40
    requested = []
    class API:
        def dataset_info(self, repo_id, revision, files_metadata):
            assert files_metadata and revision == 'tag'
            return SimpleNamespace(sha=sha, siblings=[SimpleNamespace(rfilename=f, size=p.stat().st_size) for f, p in files.items()])
    def download(repo_id, relative, repo_type, revision, local_dir):
        assert revision == sha and repo_type == 'dataset'
        requested.append(relative)
        target = local_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(files[relative], target)
    monkeypatch.setattr(adapter, 'HfApi', API)
    monkeypatch.setattr(adapter, 'hf_hub_download', download)
    result = adapter.fetch_lerobot(tmp_path / 'download', tmp_path / 'fetched.json', [0], revision='tag', max_download_mb=1)
    assert len(result) == 1 and f'@{sha}/0' in result[0].episode_id
    assert len([f for f in requested if f.startswith('videos/')]) == 1
    assert json.loads((tmp_path / 'fetched.json').read_text())['source']['revision'] == sha
    with pytest.raises(ValueError, match='budget'):
        adapter.fetch_lerobot(tmp_path / 'limited', tmp_path / 'limited.json', [0], revision='tag', max_download_mb=0.00001)
    marker = tmp_path / 'download/source-revision.json'
    marker.write_text(json.dumps({'repo_id': 'other', 'revision': sha}))
    with pytest.raises(ValueError, match='another'):
        adapter.fetch_lerobot(tmp_path / 'download', tmp_path / 'changed.json', [0], revision='tag')


def test_server_lock_selects_cuda_and_cpu_extra_is_separate():
    from pathlib import Path
    import tomllib
    root = Path(__file__).resolve().parents[1]
    server = tomllib.loads((root / 'server/uv.lock').read_text())
    packages = {package['name']: package for package in server['package']}
    for name in ('torch', 'torchvision'):
        assert packages[name]['source']['registry'] == 'https://download.pytorch.org/whl/cu128'
        assert packages[name]['version'].endswith('+cu128')
    assert packages['nvidia-cuda-runtime-cu12']['version'].startswith('12.8.')
    assert packages['torchcodec']['source']['registry'] == 'https://download.pytorch.org/whl/cpu'
    assert packages['torchcodec']['version'].endswith('+cpu')
    config = tomllib.loads((root / 'pyproject.toml').read_text())
    assert config['tool']['uv']['sources']['torch'][0]['extra'] == 'encoder-cpu'


def test_server_refuses_unsupported_platform_without_sim_import(tmp_path, monkeypatch):
    import cv_final_project.video.server as server
    with monkeypatch.context() as patch:
        patch.setattr(server.sys, 'platform', 'darwin')
        with pytest.raises(RuntimeError, match='Linux'):
            server.preflight()


def test_policy_subprocess_binds_only_resolved_assets(tmp_path):
    from types import SimpleNamespace
    from cv_final_project.video.policy_eval import bind_assets
    module = SimpleNamespace(_assets_path_cache=None)
    bind_assets(module, str(tmp_path))
    assert module._assets_path_cache == str(tmp_path.resolve())
    with pytest.raises(RuntimeError, match='run via'):
        bind_assets(module, None)
    with pytest.raises(RuntimeError, match='changed'):
        bind_assets(SimpleNamespace(), str(tmp_path))


def test_server_assets_are_pinned_and_external_config_is_not_overwritten(tmp_path, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    import huggingface_hub
    import yaml
    from cv_final_project.video.server import ensure_assets
    assets = tmp_path / 'snapshot'
    for name in ('articulated_objects', 'stable_scanned_objects', 'turbosquid_objects', 'stable_hope_objects'):
        (assets / name).mkdir(parents=True)
    config = tmp_path / 'external-config.yaml'
    original = yaml.safe_dump({'assets': '/old/assets', 'bddl_files': '/keep/bddl'})
    config.write_text(original)
    inner, outer = ModuleType('libero.libero'), ModuleType('libero')
    inner._assets_path_cache, inner.config_file = None, str(config)
    outer.libero = inner
    monkeypatch.setitem(sys.modules, 'libero', outer)
    monkeypatch.setitem(sys.modules, 'libero.libero', inner)
    monkeypatch.setenv('LIBERO_CONFIG_PATH', str(tmp_path / 'original'))
    monkeypatch.setenv('CV_LIBERO_ASSETS_PATH', '')
    sha = 'b' * 40
    class API:
        def dataset_info(self, repo_id, revision):
            assert repo_id == 'lerobot/libero-assets' and revision == 'tag'
            return SimpleNamespace(sha=sha)
    def snapshot(repo_id, repo_type, revision):
        assert repo_type == 'dataset' and revision == sha
        return str(assets)
    monkeypatch.setattr(huggingface_hub, 'HfApi', API)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot)
    run = tmp_path / 'run'
    run.mkdir()
    report = ensure_assets(run, 'tag')
    assert report['revision'] == sha
    assert inner._assets_path_cache == str(assets)
    assert config.read_text() == original
    resolved = yaml.safe_load((run / 'resolved-libero-config/config.yaml').read_text())
    assert resolved['assets'] == str(assets) and resolved['bddl_files'] == '/keep/bddl'
