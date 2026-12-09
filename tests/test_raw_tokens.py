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

    monkeypatch.setattr(training, "make_model", lambda arm: Small(arm == "aux", width=8, heads=2))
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
