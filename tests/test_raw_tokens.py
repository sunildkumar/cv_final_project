import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from cv_final_project import raw_train as training
from cv_final_project.raw_tokens import Clips, PooledHead, TokenHead, examples, shared_digest, weights


def test_pair_initialization_gradients_and_no_extra_positions():
    def make(aux):
        torch.manual_seed(7)
        return TokenHead(aux, width=8, heads=2).cpu()

    raw, aux = make(False), make(True)
    assert shared_digest(raw) == shared_digest(aux)
    x = torch.randn(4, 6, 8)
    torch.manual_seed(42)
    expected = raw(x)[0]
    torch.manual_seed(42)
    logits, future = aux(x)
    torch.testing.assert_close(logits, expected)
    assert future.shape == x.shape
    aux.eval()
    a, b = aux(x)
    c, d = aux(x.flip(1))
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d.flip(1))
    batch = dict(x=x, future=x + .1, weight=torch.ones(4), label=torch.arange(4) % 2,
                 pair=torch.tensor([True, True, True, False]))
    stats = training.gradient_probe(aux, batch, .5)
    assert stats["probe_cls_norm"] > 0 and stats["probe_aux_norm"] > 0
    assert stats["probe_weighted_aux_norm"] == pytest.approx(.5 * stats["probe_aux_norm"])
    assert all(p.grad is None for p in aux.parameters())


def test_future_alignment_masks_and_balance(tmp_path):
    rows = []
    for i, onset in enumerate([80, None]):
        path = tmp_path / f"{i}.npy"
        np.save(path, np.broadcast_to(np.arange(7)[:, None, None], (7, 2, 8)).astype("float16"))
        rows.append(dict(episode_id=str(i), frames=112, onset_frame=onset, path=path))
    records = examples(rows)
    assert [r["label"] for r in records[:3]] == [0, 1, 1]
    assert [r["valid"] for r in records[:6]] == [True] * 3 + [False] * 3
    short = examples(rows, 16)
    assert short[4]["label"] == 1 and short[3]["label"] == 0
    assert sum(r["valid"] for r in short) == 12
    assert Clips(rows, short, "aux", (2, 8))[2]["future"].mean() == 3
    assert not any(r["valid"] for r in examples(rows, 96)[1:6])
    w = weights(records)
    assert sum(w) == pytest.approx(6)
    assert sum(v for v, r in zip(w, records) if r["label"]) == pytest.approx(3)
    ds = Clips(rows, records, "aux", (2, 8))
    assert ds[2]["future"].mean() == 6
    assert not ds[3]["pair"]
    assert Clips(rows, records, "pooled", (2, 8))[1]["x"].shape == (8,)


def test_tiny_lightning_pair(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    rows, labels = [], []
    for i in range(12):
        path = tmp_path / f"{i}.npy"
        np.save(path, np.random.default_rng(i).normal(size=(16, 4, 1024)).astype("float16"))
        row = dict(episode_id=str(i), scene_id=i, split="train", frames=257, fps=20,
                   first_success_frame=None if i < 9 else 256, path=path.name, video_sha256=str(i))
        rows.append(row)
        if i < 9:
            labels.append(dict(row, onset=6., onset_frame=120, outcome="failure"))
    for name, items in (("manifest", rows), ("labels", labels)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in items))

    class Small(TokenHead):
        def forward(self, x):
            logits, future = super().forward(x[..., :8])
            if future is not None:
                future = torch.cat((future, x[..., 8:]), dim=-1)
            return logits, future

    monkeypatch.setattr(training, "make_model", lambda arm, **kwargs: Small(arm == "aux", width=8, heads=2))
    results = []
    for arm in ("raw", "aux"):
        out = tmp_path / arm
        training.main(["fit", "--tiny", "--manifest", str(tmp_path / "manifest"), "--labels",
                       str(tmp_path / "labels"), "--output", str(out), "--arm", arm, "--epochs", "2",
                       "--workers", "0", "--tokens", "4", "--device", "cpu"])
        history = [json.loads(s) for s in (out / "metrics.jsonl").read_text().splitlines()]
        assert len(history) == 2 and (out / "selection.json").exists()
        results.append([(r["order_sha256"], r["rng_sha256"]) for r in history])
    assert results[0] == results[1]


def test_three_arm_seal_and_held_out_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "COHORT", dict(train=2, val=2, test=2))
    rows, labels = [], []
    for scene, split in enumerate(("train", "val", "test")):
        for success in (False, True):
            e = f"{scene}-{success}"
            path = tmp_path / f"{e}.npy"
            np.save(path, np.full((16, 2, 1024), float(success), dtype="float16"))
            row = dict(episode_id=e, scene_id=scene, split=split, frames=257, fps=20,
                       first_success_frame=256 if success else None, path=path.name, video_sha256=e)
            rows.append(row)
            if not success:
                labels.append(dict(row, onset=6., onset_frame=120, outcome="failure"))
    for name, items in (("manifest", rows), ("labels", labels)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in items))

    class Small(TokenHead):
        def forward(self, x):
            logits, future = super().forward(x[..., :8])
            if future is not None:
                future = torch.cat((future, x[..., 8:] + .01), dim=-1)
            return logits, future

    for row in rows:
        path = tmp_path / row["path"]
        x = np.load(path)
        x[:, :, 0] = np.arange(16)[:, None] / 16
        np.save(path, x)
    monkeypatch.setattr(training, "make_model", lambda arm, **kwargs: PooledHead(hidden=8) if arm == "pooled"
                        else Small(arm == "aux", width=8, heads=2))
    common = ["--manifest", str(tmp_path / "manifest"), "--labels", str(tmp_path / "labels"),
              "--epochs", "1", "--workers", "0", "--tokens", "2", "--device", "cpu"]
    from cv_final_project.video.collection import digest

    archive = tmp_path / "means.npz"
    np.savez(archive, **{r["episode_id"]: np.load(tmp_path / r["path"]).mean(axis=1, dtype=np.float32)
                         for r in rows if r["split"] != "test"})
    archive.with_suffix(".json").write_text(json.dumps(dict(
        sha256=digest(archive), manifest_sha256=digest(tmp_path / "manifest"))))
    for arm in ("raw", "aux", "pooled"):
        extra = ["--pooled-cache", str(archive)] if arm == "pooled" else []
        training.main(["fit", *common, "--arm", arm, "--output", str(tmp_path / arm), *extra])
    test = ["test", *common, "--arm", "aux", "--output", str(tmp_path)]
    with pytest.raises(FileNotFoundError):
        training.main(test)
    training.main(["seal", "--output", str(tmp_path)])
    import sys
    from cv_final_project import raw_compare
    monkeypatch.setattr(sys, "argv", ["compare", str(tmp_path / "aux"), "--table", str(tmp_path / "table.csv"),
                                     "--freeze", str(tmp_path / "catalog.json"), "--pair",
                                     str(tmp_path / "raw"), str(tmp_path / "aux")])
    raw_compare.main()
    from cv_final_project.raw_repeat import rescore
    repeated = tmp_path / "repeat.jsonl"
    repeated.write_text(json.dumps(next(r for r in labels if r["split"] == "val")) + "\n")
    comparison = list(rescore(tmp_path / "aux", repeated))
    assert len(comparison) == 4
    assert all(r["first_primary_only"] == r["first_repeat_only"] == 0 for r in comparison)
    training.main([*test, "--catalog", str(tmp_path / "catalog.json")])
    metrics = json.loads((tmp_path / "aux-test/metrics.json").read_text())
    from cv_final_project.raw_uncertainty import inputs
    five = tmp_path / "five.jsonl"
    original = next(r for r in labels if r["split"] == "test")
    five.write_text(json.dumps(dict(original, seconds=[6.] * 5)))
    checked = inputs(tmp_path / "aux", five, tmp_path / "catalog.json")
    assert len(checked[4]) == 32 and checked[2][original["episode_id"]] == [6.] * 5
    five.write_text(json.dumps(dict(original, seconds=[7.] * 5)))
    with pytest.raises(ValueError, match="invalid annotation"):
        inputs(tmp_path / "aux", five, tmp_path / "catalog.json")
    assert metrics["windows"] == 24 and metrics["active_windows"] == 32
    assert metrics["aux_pairs"] == 24
    assert metrics["deployment_windows"] == 32
    assert metrics["threshold"] == json.loads((tmp_path / "aux/selection.json").read_text())["threshold"]
    (tmp_path / "aux/selection.json").write_text("{}")
    with pytest.raises(ValueError, match="changed selection"):
        training.main(test)


def test_staged_means_equal_direct_and_bind_payload(tmp_path):
    from cv_final_project.raw_stage import load_means, stage
    from cv_final_project.video.collection import digest

    path = tmp_path / "tokens.npy"
    np.save(path, np.ones((1, 2048, 1024), dtype=np.float16))
    row = dict(path=path, sha256=digest(path), episode_id="scene/attempt",
               frames=17, grid=[8, 16, 16], order="time,row,column")
    manifest = tmp_path / "manifest"
    manifest.write_text("fixed")
    out = tmp_path / "means.npz"
    stage([row], manifest, out)
    pooled = load_means(out, manifest)[row["episode_id"]]
    np.testing.assert_array_equal(pooled, np.load(path).mean(axis=1, dtype=np.float32))
    out.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        load_means(out, manifest)


def test_extension_changes_train_only(tmp_path):
    base = [dict(episode_id=f"e{i}", split=s, scene_id=i, frames=257, fps=20, first_success_frame=256, ever_success=True,
                 scene_sha256=str(i), initial_frame_sha256=str(i), revision="fixed", path=f"{i}.npy")
            for i, s in enumerate(("train", "val", "test"))]
    manifest = tmp_path / "manifest"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in base))
    labels = tmp_path / "labels"
    labels.write_text("")
    extra = dict(base[0], scene_id=200, episode_id="task3-moderate-extra/scene-0200/attempt-0",
                 scene_sha256="new", initial_frame_sha256="new")
    training.check_extension(base + [extra], labels, manifest, labels)
    for change in (dict(split="test"), dict(initial_frame_sha256="1"), dict(scene_id=170)):
        with pytest.raises(ValueError, match="overlapping"):
            training.check_extension(base + [dict(extra, **change)], labels, manifest, labels)


def test_local_extension_reads_identical_pairs(tmp_path):
    path = tmp_path / "tokens.npy"
    np.save(path, np.arange(16 * 2 * 8, dtype=np.float16).reshape(16, 2, 8))
    row = dict(episode_id="extra", frames=257, onset_frame=120, path=path)
    records = examples([row])
    shared = Clips([row], records, "aux", (2, 8))
    local = Clips([dict(row, local_extra=True)], records, "aux", (2, 8))
    for i in range(len(records)):
        for name in ("x", "future"):
            torch.testing.assert_close(shared[i][name], local[i][name])


def test_shift_keeps_success_and_threshold_fixed():
    from cv_final_project.raw_sensitivity import shifted, score

    rows = [dict(episode_id="s", frames=200, onset=None), dict(episode_id="f", frames=521, onset=.5),
            dict(episode_id="g", frames=521, onset=4.)]
    shifted_onsets, clipped = shifted(rows, -.8)
    assert shifted_onsets == {"s": None, "f": 0., "g": 3.2}
    assert clipped == 1
    predictions = [dict(episode_id=e, cutoff_frame=15, score=s) for e, s in
                   (("s", .2), ("f", .8), ("g", .7))]
    metrics = score(predictions, shifted_onsets, .7)
    assert metrics["timely"] == metrics["late"] == 1
    assert metrics["false_alarms"] == 0
    assert metrics["preonset_windows"] == 2


def test_nested_staging_enforces_disk_cap_and_prefix(tmp_path, monkeypatch):
    import sys
    from cv_final_project import raw_extension
    from cv_final_project.raw_stage import load_means
    from cv_final_project.video.collection import digest

    rows = []
    for scene, split in ((0, "train"), (140, "val"), (170, "test"), (200, "train"), (250, "train")):
        path = tmp_path / f"{scene}.npy"
        np.save(path, np.full((1, 2048, 1024), scene, dtype=np.float16))
        rows.append(dict(episode_id=f"task3-moderate-extra/scene-{scene:04d}/attempt-0",
                         scene_id=scene, split=split, frames=16, fps=20, first_success_frame=15,
                         path=path.name, sha256=digest(path), scene_sha256=str(scene), revision="fixed"))
    for name, n in (("base", 3), ("prefix", 4), ("all", 5)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows[:n]))
    labels = tmp_path / "labels"
    labels.write_text("")
    archive = tmp_path / "means.npz"
    np.savez(archive, **{r["episode_id"]: np.zeros((1, 1024), dtype=np.float32) for r in rows[:2]})
    archive.with_suffix(".json").write_text(json.dumps(dict(
        sha256=digest(archive), manifest_sha256=digest(tmp_path / "base"))))
    output = tmp_path / "merged.npz"
    monkeypatch.setattr(sys, "argv", ["stage", "--manifest", str(tmp_path / "all"), "--labels", str(labels),
        "--base-manifest", str(tmp_path / "base"), "--base-labels", str(labels),
        "--prefix-manifest", str(tmp_path / "prefix"), "--prefix-labels", str(labels),
        "--base-pooled", str(archive), "--output", str(output), "--local-extra", str(tmp_path / "local"),
        "--local-limit-gib", ".005"])
    raw_extension.main()
    info = json.loads(output.with_suffix(".json").read_text())
    assert info["local"] == info["shared"] == 1
    assert load_means(output, tmp_path / "all")[rows[-1]["episode_id"]].mean() == 250


def test_repeat_common_pre_uses_intersection_and_reference_labels():
    from cv_final_project.raw_repeat import common_pre

    rows = [dict(episode_id=e, cutoff_frame=f, score=.8) for e in ("s", "f") for f in (15, 47)]
    first, second = {"s": None, "f": 2.}, {"s": None, "f": 5.}
    a, b = [common_pre(rows, first, second, ref) for ref in (first, second)]
    assert a["common_pre_windows"] == b["common_pre_windows"] == 3
    assert a["common_pre_positives"] == 1
    assert b["common_pre_positives"] == 0 and b["common_pre_ap"] == ""


def test_repeat_first_alert_agreement_keeps_misses_and_strict_boundaries():
    from cv_final_project.raw_repeat import agreement

    a = dict(s=None, both=1.55, original=3.95, repeat=.75, short=1., miss=2.)
    b = dict(s=None, both=3.95, original=3.96, repeat=2., short=1., miss=2.)
    predictions = [dict(episode_id=e, cutoff_frame=f, score=.7) for e in a if e != "miss" for f in (31, 15)]
    result = agreement(predictions, a, b, .7)
    assert [result["first_" + k] for k in ("both", "primary_only", "repeat_only", "neither")] == [2, 1, 1, 1]
    assert [result["first_ge_08_" + k] for k in ("both", "primary_only", "repeat_only", "neither")] == [1, 1, 1, 2]


def test_soft_timing_keeps_boundary_mass_and_misses():
    from cv_final_project.raw_uncertainty import cdf, evaluate

    assert cdf([None, 2], 2) == 1 and cdf([2, 2], 1) == 0
    assert cdf([1, 3], 2) == pytest.approx(.5)
    with pytest.raises(ValueError):
        cdf([None], 0)
    annotations = dict(success=None, fail=[.75, 1., 1.55, 3.95, 4.], miss=[1.])
    rows = [dict(episode_id=e, cutoff_frame=f, score=p)
            for e, f, p in (("fail", 31, .9), ("fail", 15, .8), ("success", 15, .8), ("miss", 15, .2))]
    out = evaluate(rows, annotations, .8, True)
    assert out["false_alarms"] == out["missed"] == 1
    assert out["timely_credit"] == pytest.approx(.3)
    assert out["timely_ge_08_credit"] == pytest.approx(.2)
    assert out["soft_mse"] == pytest.approx((.01 + 0 + .64 + .64) / 4)
    assert out["expected_binary_brier"] == pytest.approx(out["soft_mse"] + .16 / 4)


def test_native_and_common_warning_credit_share_crossing():
    from cv_final_project.raw_uncertainty import evaluate

    labels = dict(success=None, failure=[1.55, 2.35])
    rows = [dict(episode_id=e, cutoff_frame=15, score=.8) for e in labels]
    short = evaluate(rows, labels, .8, True, 16)
    long = evaluate(rows, labels, .8, True, 64)
    assert short["false_alarms"] == long["false_alarms"] == 1
    assert short["timely_credit"] == short["timely_ge_08_credit"] == .5
    assert long["timely_credit"] == long["timely_ge_08_credit"] == 1
    assert short["mean_target"] == .25 and long["mean_target"] == .5


def test_horizon_bootstrap_ties_and_zero_weight_scenes():
    from cv_final_project.raw_horizon_intervals import weighted_ap

    counts = np.array([[1, 1, 1], [0, 2, 1], [1, 0, 2]])
    actual = weighted_ap([0, 1, 1], [.9, .8, .8], [0, 1, 2], counts)
    np.testing.assert_allclose(actual, [2 / 3, 1., 2 / 3])


def test_bounded_campaign_registry():
    from cv_final_project.raw_campaign import registry

    runs = registry()
    assert len(runs) == 33
    assert sum(family == "primary" for family, _ in runs.values()) == 6
    assert runs["followups/narrow/pooled"][1]["hidden"] == 512
    assert runs["horizons/h32-seed2026/aux"][1]["horizon_frames"] == 32
    assert runs["followups/extra140/raw"][1]["labels_sha256"] != runs["production/raw"][1]["labels_sha256"]


def test_registered_contrasts_pair_seeds_before_bootstrap():
    from cv_final_project.raw_campaign import registry
    from cv_final_project.raw_family_intervals import comparisons, summarize

    for _, seed, a, b in comparisons():
        assert registry()[a][1]["seed"] == registry()[b][1]["seed"] == seed
    metrics = {
        "production/pooled": {"pre_ap": np.array([.5, .4, .6])},
        "followups/extra50/pooled": {"pre_ap": np.array([.7, .5, .9])},
        "followups/seed2027/pooled": {"pre_ap": np.array([.6, .5, .7])},
        "followups/extra50-seed2027/pooled": {"pre_ap": np.array([.6, .8, .8])},
    }
    means = list(summarize(metrics))[-1]
    assert means["seeds"] == "2026+2027"
    assert means["delta"] == pytest.approx(.1)
    assert [means["low"], means["high"]] == pytest.approx([.2, .2])
