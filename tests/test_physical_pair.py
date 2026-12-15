import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from cv_final_project import physical_data as data, physical_train as train
from cv_final_project.raw_tokens import TokenHead
from cv_final_project.video.collection import digest


def test_terminal_alignment_and_test_guard(tmp_path):
    folder = tmp_path / "scene-0000/attempt-0"
    folder.mkdir(parents=True)
    obs = folder / "observables.npz"
    x = np.arange(80) / 100
    np.savez(obs, bowl_pos=np.tile(x[:, None], 3), gripper_pos=np.tile(-x[:, None], 3), drawer_qpos=-x)
    receipt = folder / "receipt.json"
    metadata = dict(episode_id="task3-moderate/scene-0000/attempt-0", video_sha256="video")
    receipt.write_text(json.dumps(dict(metadata, observables_sha256=digest(obs))))
    row = dict(metadata, frames=80, scene_id=0, receipt_sha256=digest(receipt), split="train")
    record, = data.targets(row, tmp_path)
    assert record["cutoff_frame"] == 15
    assert record["current_cm"][-1] == -15
    assert record["future_cm"] == pytest.approx([79] * 3 + [-79] * 4)
    with pytest.raises(ValueError, match="excludes test"):
        list(data.targets(dict(row, split="test"), tmp_path))
    obs.write_bytes(b"bad")
    with pytest.raises(ValueError, match="identity"):
        list(data.targets(row, tmp_path))


def test_equal_group_error_and_motion_boundary():
    rows = [dict(current_cm=[0.] * 7, future_cm=[3., 4., 0., 0., 0., 0., -2.])]
    out = data.metrics(np.zeros((1, 7)), rows)
    assert out["mean_cm"] == pytest.approx(7 / 3)
    assert out["drawer_moving_n"] == out["gripper_stationary_n"] == 1
    with pytest.raises(ValueError, match="scale"):
        train.normalization(rows)
    batch = dict(x=torch.zeros(1), target=torch.zeros(1, 7))
    pred = torch.tensor([[1., 1., 1., 0., 0., 0., 2.]])
    assert train.losses(lambda x: (pred, None), batch)[2].item() == pytest.approx(5 / 3)


def test_paired_lightning_and_training_only_normalization(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "TokenHead", lambda **kw: TokenHead(width=8, heads=2, **kw))
    torch.set_num_threads(1)
    manifest, states = tmp_path / "manifest", tmp_path / "states"
    rows, records = [], []
    for i, split in enumerate(("train", "val", "test")):
        path = tmp_path / f"{split}.npy"
        row = dict(episode_id=split, scene_id=i, split=split, path=path.name, frames=1100,
                   shape=[68, 2, 8], fps=20, first_success_frame=None)
        rows.append(row)
        if split == "test":
            continue
        np.save(path, np.broadcast_to(np.arange(68)[:, None, None], row["shape"]).astype("float16"))
        for f in range(15, 1100 - 64, 16):
            records.append(dict(episode_id=split, scene_id=i, split=split, cutoff_frame=f,
                                current_cm=[f] * 7, future_cm=[f + 64 + 10000 * i] * 7))
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    header = dict(manifest_sha256=digest(manifest), horizon_frames=64)
    states.write_text("".join(json.dumps(r) + "\n" for r in [header, *records]))
    source, loaded = data.load(manifest, states)
    scale = train.normalization(loaded[:64])
    ds = train.States(source, loaded, scale, True)
    assert ds[0]["future"].mean() == 4
    results = []
    for arm in ("direct", "aux"):
        out = tmp_path / arm
        train.main(["--manifest", str(manifest), "--states", str(states), "--output", str(out),
                    "--arm", arm, "--workers", "0", "--epochs", "1", "--device", "cpu"])
        config = train.read(out / "config.json")
        assert config["train_mean_cm"] == pytest.approx(scale[0])
        best = train.read(out / "best.json")
        assert train.read(out / "selection.json")["mean_cm"] == best["val_mean_cm"]
        if arm == "aux":
            assert best["probe_ratio"] > 0 and best["val_persistence_mse"] == 16
        history = json.loads((out / "metrics.jsonl").read_text())
        results.append((config["shared_sha256"], history["order_sha256"], history["rng_sha256"]))
    assert results[0] == results[1]

    from cv_final_project.physical_audit import verify, write_seal

    checked = verify(tmp_path)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(checked))
    seal = tmp_path / "seal.json"
    write_seal(tmp_path, audit, seal)
    assert train.read(seal)["audit_sha256"] == digest(audit)
    with pytest.raises(FileExistsError):
        write_seal(tmp_path, audit, seal)
    assert checked["aux_minus_direct"]["mean"]["windows"] == 64
    (tmp_path / "aux/predictions.csv").write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        verify(tmp_path)


def test_ridge_alignment_is_by_identity_and_target_time(tmp_path):
    from cv_final_project.physical_audit import ridge_predictions

    path = tmp_path / "ridge.csv"
    path.write_text("episode_id,scene_id,cutoff_frame,target_frame,features,method,bx,by,bz,gx,gy,gz,drawer\n"
                    "b,1,31,95,pooled,direct,2,2,2,2,2,2,2\n"
                    "a,0,15,79,pooled,direct,1,1,1,1,1,1,1\n")
    records = [dict(episode_id="a", scene_id=0, cutoff_frame=15),
               dict(episode_id="b", scene_id=1, cutoff_frame=31)]
    assert ridge_predictions(path, records, "pooled", "direct")[:, 0].tolist() == [1, 2]
    records[0]["cutoff_frame"] += 16
    with pytest.raises(ValueError, match="support"):
        ridge_predictions(path, records, "pooled", "direct")
