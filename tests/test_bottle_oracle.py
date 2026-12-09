from contextlib import nullcontext
import hashlib
import json
from types import SimpleNamespace

import av
import numpy as np
import pytest

from cv_final_project import bottle_oracle
from cv_final_project.bottle_oracle import (
    ARMS, average_precision, fit, scores, test as evaluate_test, validation_threshold,
)
from cv_final_project.video.bottle_oracle_cache import (
    CAMERA, LEADS, ROLES, cache_role, clip_ranges, group_splits, load_cache, plan_membership, write_json,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collection_rows():
    return [
        {
            "episode_id": f"episode-{g:02d}-{label:d}",
            "group_id": f"scene-{g:02d}",
            "video_path": f"v-{g:02d}-{label:d}.mp4",
            "video_sha256": "0" * 64,
            "fps": 20,
            "camera": CAMERA,
            "initial_state_sha256": f"{g:064x}",
            "plan_sha256": "1" * 64,
            "release_frame": 60,
            "first_frame": 0,
            "last_frame": 100,
            "frames_total": 101,
            "upright_supported_at_2s": bool(label),
        }
        for g in range(20) for label in (0, 1)
    ]


def test_cutoff_arithmetic_and_shared_intersection():
    rows = collection_rows()
    rows[0]["release_frame"] = 54
    rows[1]["release_frame"] = None
    rows[1]["upright_supported_at_2s"] = None
    plan = plan_membership(rows)
    assert plan["groups"] == group_splits(r["group_id"] for r in rows[::-1])
    assert {s: list(plan["groups"].values()).count(s) for s in ROLES["development"] + ROLES["test"]} == {
        "train": 14, "validation": 3, "test": 3,
    }
    assert {r["reason"]: r["count"] for r in plan["exclusions"]} == {
        "incomplete_clip_intersection": 1, "release_unobserved": 1,
    }
    assert len(plan["episodes"]) == 38
    assert clip_ranges(60).tolist() == [
        [[41, 56], [37, 52], [29, 44], [13, 28], [5, 20]],
        [[81, 96], [77, 92], [69, 84], [53, 68], [45, 60]],
    ]
    for row in plan["episodes"]:
        assert row["split"] == plan["groups"][row["group_id"]]
    rows[1]["initial_state_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="inconsistent initial state"):
        plan_membership(rows)
    rows[1]["initial_state_sha256"] = rows[0]["initial_state_sha256"]
    rows[0]["last_frame"], rows[0]["frames_total"] = 90, 91
    rows[0]["release_frame"] = 60
    with pytest.raises(ValueError, match="without footage"):
        plan_membership(rows)


def write_video(path, *, intra_only):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width = stream.height = 256
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "g": "1" if intra_only else "250", "sc_threshold": "0", "bf": "0",
            "tune": "zerolatency", "qp": "18",
        }
        for i in range(101):
            pixels = np.full((256, 256, 3), 16 + 2 * i, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class MeanPixels:
    def encode(self, clips):
        return clips.mean(axis=(1, 3, 4))


def test_intra_only_cache_decodes_exact_frame_ends(tmp_path):
    row = collection_rows()[0]
    row["split"] = "test"
    row["ranges"] = clip_ranges(60).tolist()
    path = tmp_path / row["video_path"]
    plan = tmp_path / "plan.json"
    for intra in (False, True):
        write_video(path, intra_only=intra)
        row["video_sha256"] = digest(path)
        if plan.exists():
            plan.unlink()
        write_json(plan, {"episodes": [row]})
        dest = tmp_path / f"cache-{intra}"
        if intra:
            cache_role(plan, tmp_path, dest, "test", MeanPixels())
            _, x, _ = load_cache(plan, dest, "test")
            expected = 16 + 2 * np.array([np.arange(a, b + 1) for a, b in row["ranges"][0]])
            np.testing.assert_allclose(x[0, 0], expected, atol=2)
            np.testing.assert_allclose(x[0, 1] - x[0, 0], 80, atol=2)
        else:
            with pytest.raises(ValueError, match="intra-only"):
                cache_role(plan, tmp_path, dest, "test", MeanPixels())


def fake_cache(plan, dest, role):
    rows = [r for r in json.loads(plan.read_text())["episodes"] if r["split"] in ROLES[role]]
    dest.mkdir()
    x = np.zeros((len(rows), 2, len(LEADS), 2), dtype=np.float32)
    x[:, 1, :, 0] = np.asarray([int(r["label"]) for r in rows])[:, None]
    payload = dest / "features.npz"
    np.savez_compressed(payload, embeddings=x)
    write_json(dest / "cache.json", {
        "role": role,
        "plan_sha256": digest(plan),
        "shape": list(x.shape),
        "payload_sha256": digest(payload),
        "revision": "fixture",
        "runtime": {"fixture": "1"},
        "receipts": [
            dict(r, clip_sha256=[f"{r['episode_id']}-{i}" for i in range(2 * len(LEADS))])
            for r in rows
        ],
    })


def test_fit_and_sealed_test_pair(tmp_path, monkeypatch):
    tracking_config = {}
    tracking_url = "https://example.invalid/oracle-run"

    def tracked_run(mode, stage, variant, config, output):
        if mode == "disabled":
            return nullcontext()
        tracking_config[stage] = config
        return nullcontext(SimpleNamespace(url=tracking_url, summary={}, log=lambda metrics, step: None))

    monkeypatch.setattr(bottle_oracle, "_tracked_run", tracked_run)
    plan, dev, test, fitted, evidence = [
        tmp_path / p for p in ("plan.json", "dev", "test", "fit", "evaluation")
    ]
    write_json(plan, plan_membership(collection_rows()))
    fake_cache(plan, dev, "development")
    # The test feature cache does not exist during selection.
    fit(plan, dev, fitted, "online")
    selection = fitted / "selection.json"
    candidate = json.loads(selection.read_text())
    assert len(candidate["arms"]) == len(ARMS) * len(LEADS)
    assert {r["trainable_parameters"] for r in candidate["arms"]} == {5}
    assert {r["wandb_url"] for r in candidate["arms"]} == {tracking_url}
    fake_cache(plan, test, "test")
    evaluate_test(plan, dev, test, selection, evidence, "online")
    output = json.loads((evidence / "results.json").read_text())
    assert output["wandb_url"] == tracking_url
    assert tracking_config["test"]["bootstrap_seed"] == 2026
    assert tracking_config["test"]["bootstrap_draws"] == 2000
    assert output["test"] == {
        "attempts": 6, "scenes": 3, "positive": 3, "negative": 3, "positive_prevalence": 0.5,
    }
    assert all(g["balanced_accuracy"] == {"gain": 0.5, "ci95": [0.5, 0.5]}
               for g in output["oracle_minus_current"])
    assert all(g["average_precision"] == {"gain": 0.5, "ci95": [0.5, 0.5]}
               for g in output["oracle_minus_current"])
    with pytest.raises(ValueError, match="role or plan"):
        fit(plan, test, tmp_path / "bad-fit", "disabled")
    with (test / "features.npz").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="payload digest"):
        evaluate_test(plan, dev, test, selection, tmp_path / "bad-test", "disabled")


def test_average_precision_and_threshold_ties():
    y = np.array([0, 1, 0, 1])
    assert average_precision(y, np.ones(4)) == 0.5
    assert average_precision(y, np.array([2, 3, 2, 2])) == 0.75
    logits = np.array([-2, 2, -2, 1])
    assert validation_threshold(y, logits) == 0
    assert scores(y, logits, 0)["balanced_accuracy"] == 1
