"""Small offline LIBERO protocol fixtures; no simulator or pretrained encoder."""

import json

import numpy as np
import pytest

from cv_final_project.libero_protocol import bind, freeze, stage
from cv_final_project.video.collection import digest, write_json
from cv_final_project.video.data import Episode, WindowConfig, write_manifest
from cv_final_project.video.server import write_rgb_video


@pytest.fixture
def release_protocol(tmp_path):
    root = tmp_path / "release"
    (root / "videos").mkdir(parents=True)
    episodes, rows = [], []
    for task in (0, 1, 4):
        for group in range(6):
            for repeat in range(2):
                success = repeat == 0
                frames = 15 if success else 21
                eid = f"libero_10/task-{task:02d}/attempt-{2*group+repeat:04d}"
                name = f"task-{task}-{group}-{repeat}.mp4"
                pixels = np.stack([np.full((16, 16, 3), i * 8, np.uint8) for i in range(frames)])
                write_rgb_video(root / "videos" / name, pixels, 2)
                episodes.append(Episode(eid, "unassigned", f"task {task}", "external", f"videos/{name}",
                                        tuple(np.arange(frames) / 2), 2))
                rows.append({"episode_id": eid, "task_id": task, "task": f"task {task}",
                             "init_state_index": {"index": group, "count": 6, "task_bddl_sha256": str(task) * 64},
                             "fps": 2, "frames": frames, "ever_success": success,
                             "first_success_frame": 14 if success else None, "intervention": "none",
                             "file_name": name, "video_sha256": digest(root / "videos" / name)})
    write_manifest(root / "episodes.json", episodes, {"kind": "CPU test fixture"})
    (root / "videos/metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(root / "release-inventory.json", {name: digest(root / name) for name in ("episodes.json", "videos/metadata.jsonl")})
    protocol = tmp_path / "protocol.json"
    config = WindowConfig(frames_per_clip=2, context_clips=2, context_stride=1, window_stride=2,
                          future_offsets_seconds=(0.5, 1.0))
    spec = freeze(root, protocol, config=config, candidates=16, fixture=True)
    spec["model_sizes"] = {name: [8, 1] for name in spec["model_sizes"]}
    spec["future_head"] = {"hidden_dim": 8, "num_layers": 1, "dropout": 0.0}
    spec["single_video"].update(max_steps=400, learning_rate=0.03)
    spec["training"].update(epochs=2, patience=2, batch_size=32, learning_rate=0.01)
    write_json(protocol, spec)
    return root, protocol, config


@pytest.fixture
def event_bundles(release_protocol, tmp_path):
    pytest.importorskip("torch")
    from cv_final_project.video.encoder import cache_features
    root, protocol, config = release_protocol
    class Encoder:
        device, model_id, revision = "cpu", "fixture-encoder", "fixture"
        def encode(self, clips):
            x = clips.astype(np.float32).mean(axis=(1, 2, 3, 4)) / 64
            return np.stack([x, x*x, np.sin(x), np.cos(x), -x, x*0+1, x*0, x*0-1], axis=1).astype(np.float32)
    bundles = []
    for gate in (True, False):
        staging = tmp_path / ("gate-stage" if gate else "full-stage")
        stage(root, protocol, staging, gate=gate)
        caches = []
        for split in (("train",) if gate else ("train", "validation", "test")):
            output = tmp_path / (("gate-" if gate else "full-") + split)
            cache_features(staging / "episodes.json", config, split, Encoder(), output, max_windows=10000)
            caches.append(output / "manifest.json")
        bound = tmp_path / ("gate-bound" if gate else "full-bound")
        bind(staging, caches, bound)
        bundles.append(bound / "bundle.json")
    return bundles
