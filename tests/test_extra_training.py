from cv_final_project.video.task3 import ExtraPlan
import pytest


def test_extra_schedule():
    plan = ExtraPlan("", "", "")
    rows = [r for i in range(200, 340) for r in plan.attempts(i)]
    assert len({r["seed"] for r in rows}) == 700
    assert len({r["scene_seed"] for r in rows}) == 140
    assert all(
        r["split"] == "train" and r["sampling_scale"] == 1 and r["noise_std"] == 0
        for r in rows
    )
    for i in (199, 340):
        with pytest.raises(ValueError):
            list(plan.attempts(i))


def test_shared_credit_reserve(tmp_path, monkeypatch):
    from decimal import Decimal
    from cv_final_project.video import annotations as a

    monkeypatch.setattr(a, "remaining_credit", lambda: Decimal("1.04"))
    with pytest.raises(RuntimeError, match="reservation"):
        a.annotate(
            tmp_path,
            [{"episode_id": "task3-moderate-extra/scene-0200/attempt-0"}],
            Decimal("100"),
            live_credit=True,
        )


def test_repeat_sample_excludes_nontraining_and_null(tmp_path):
    import json
    from cv_final_project.repeat_onsets import sample

    rows = [
        dict(scene_id=i, split="train", episode_id=str(i), onset_frame=100)
        for i in range(45)
    ]
    rows.extend(
        [
            dict(scene_id=46, split="val", episode_id="v", onset_frame=100),
            dict(scene_id=47, split="train", episode_id="n", onset_frame=None),
        ]
    )
    path = tmp_path / "labels"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = sample(path)
    assert result == sample(path)
    assert len({r["scene_id"] for r in result}) == 40
    assert all(r["scene_id"] < 45 for r in result)


def test_nested_scene_schedule_and_bootstrap():
    pytest.importorskip("torch")
    import numpy as np
    from cv_final_project.scene_curves import scenes, weights
    from cv_final_project.scene_summary import bootstrap

    assert scenes(2026, 35) == scenes(2026, 140)[:35]
    assert scenes(2026, 190)[140:] == list(range(200, 250))
    w = weights(["a", "a", "b", "b"], [1, 1, 1, 0])
    np.testing.assert_allclose(w, [0.5, 0.5, 1, 2])
    y = np.array([0, 1, 1, 0])
    values = bootstrap(
        y, np.ones(4), np.array([0, 0, 1, 1]), np.ones((20, 2), dtype=int)
    )
    np.testing.assert_allclose(values, 0.5)


def test_extra_cache_verification(tmp_path):
    import json
    import numpy as np
    from cv_final_project.extra_cache import verify, digest

    pooled = tmp_path / "attempt-0.npz"
    tokens = pooled.with_suffix(".npy")
    np.savez(pooled, embeddings=np.ones((1, 1024), dtype=np.float32))
    np.save(tokens, np.ones((1, 2048, 1024), dtype=np.float16))
    meta = pooled.with_suffix(".json")
    meta.write_text(
        json.dumps(
            dict(compact=digest(pooled), tokens=digest(tokens), error=0, receipt="id")
        )
    )
    row = dict(frames=19, path=pooled.name, receipt_sha256="id")
    compact, raw = verify(row, tmp_path)
    assert raw["pooled_sha256"] == compact["sha256"]
    assert raw["shape"] == [1, 2048, 1024]
    meta.write_text("{}")
    with pytest.raises(ValueError):
        verify(row, tmp_path)


def test_matched_smoothing():
    pytest.importorskip("torch")
    import numpy as np
    from cv_final_project.scene_smoothing import scales, targets

    widths = scales([-1, 0, 1, 8])
    assert widths["sd"] > widths["robust"] > 0
    data = (
        ["f", "f", "f", "s"],
        np.array([15, 31, 47, 47]),
        None,
        [0, 1, 1, 0],
        None,
        None,
        [False, False, False, True],
    )
    y = targets(data, {"f": 95}, 0.8)
    np.testing.assert_allclose(y, [0.158655, 0.5, 0.841345, 0], atol=1e-6)


def test_distributional_warning():
    torch = pytest.importorskip("torch")
    import numpy as np
    from cv_final_project.scene_uncertainty import cdf, evaluate

    assert cdf([2, None], 2) == 1
    assert cdf([1, 3], 2) == 0.5
    assert cdf([1, 3], 1, True) == 0.5
    assert cdf(None, 99) == 0
    data = (
        np.array(["a", "a", "b", "c"]),
        np.array([15, 31, 15, 15]),
        None,
        None,
        np.ones(4, bool),
        None,
        np.array([False, False, False, True]),
    )
    rows = list(
        evaluate(
            data, {"a": [0.75, 3.95], "b": [1]}, torch.tensor([1.0, 1.0, -1.0, 1.0]), 0
        )
    )
    assert rows[-1]["warning"] == 0.25
    assert rows[-1]["false_alarms"] == 1


def test_merge_reports_only_added_inventory(tmp_path, monkeypatch, capsys):
    import json
    from types import SimpleNamespace
    from cv_final_project import extra_cache as c
    from cv_final_project.video import diversity_audit

    def row(i):
        return dict(
            episode_id=str(i),
            scene_id=i,
            scene_sha256=str(i),
            video_sha256=str(i),
            path=str(i),
            frames=32,
            first_success_frame=31,
        )

    def write(name, rows):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("".join(json.dumps(x) + "\n" for x in rows))
        return p

    base = write("base", [row(i) for i in range(1000)])
    labels = write("labels", [])
    write("annotations/labels-140.jsonl", [])
    write("merged-50/labels.jsonl", [])
    for name in ("tokens", "pooled"):
        write("merged-50/" + name + ".jsonl", [dict(row(0), path=str(tmp_path / "0"))])
    monkeypatch.setattr(diversity_audit, "audit", lambda *a, **kw: None)
    monkeypatch.setattr(c, "inventory", lambda *a: [(None, row(1000))])
    monkeypatch.setattr(c, "verify", lambda r, *a: (r, r))
    c.merge(
        SimpleNamespace(
            root=tmp_path,
            prior=[],
            extra=140,
            base_pooled=base,
            base_tokens=base,
            base_labels=labels,
        )
    )
    out = capsys.readouterr().out
    assert "new episodes 1 timeouts 0" in out and "new clips 2" in out


def test_frozen_repeat_synthetic_only(tmp_path, monkeypatch):
    import hashlib, json, sys
    from cv_final_project import five_labels as f

    a = f.a
    plan = tmp_path / "freeze"
    plan.write_text("synthetic fixture")
    video = tmp_path / "fixture.mp4"
    video.write_bytes(b"fixture")
    row = dict(
        episode_id="fixture/scene-0170/attempt-0",
        split="test",
        scene_id=170,
        onset=2,
        video=video.name,
        video_sha256=a.digest(video),
        model=a.MODEL,
        prompt_sha256=hashlib.sha256(a.PROMPT.encode()).hexdigest(),
    )
    a.immutable_jsonl(
        tmp_path / "labels.jsonl", [row, dict(row, onset=None, episode_id="excluded")]
    )

    def fake(root, rows, budget, **kw):
        assert (
            root.name == "five-test-v1"
            and len(rows) == 4
            and budget == 5
            and kw["live_credit"]
        )

    monkeypatch.setattr(a, "annotate", fake)
    monkeypatch.setattr(a, "proposal", lambda *args: {"onset": None})
    monkeypatch.setattr(
        sys,
        "argv",
        ["fixture", str(tmp_path), str(tmp_path), "--frozen-test-plan", str(plan)],
    )
    f.main()
    out = f.read(tmp_path / "five-test-v1.jsonl")
    assert (
        len(out) == 1
        and out[0]["seconds"] == [2, None, None, None, None]
        and out[0]["sd_seconds"] is None
    )
    plan.write_text("changed")
    with pytest.raises(ValueError, match="replace"):
        f.main()
