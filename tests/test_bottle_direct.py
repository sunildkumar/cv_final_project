import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_direct import CurrentClips, DirectTransformer, _epoch, score


def test_direct_clips_and_updates_use_current_only():
    class Episode:
        def array(self, key):
            return {
                "tokens": np.ones((1, 6, 4), dtype=np.float16),
                "current": np.ones((1, 4), dtype=np.float32),
            }[key]

    torch.manual_seed(2026)
    device = torch.device("cpu")
    model = DirectTransformer(4).to(device)
    oracle = np.arange(8, dtype=np.float32).reshape(2, 4)
    labels = np.array([0, 1], dtype=np.float32)
    dataset = CurrentClips([(Episode(), 0)] * 2, oracle, labels)
    mean, scale = dataset.scale()
    np.testing.assert_array_equal(mean, [2, 3, 4, 5, 1, 1, 1, 1])
    np.testing.assert_array_equal(scale, [2, 2, 2, 2, 1e-6, 1e-6, 1e-6, 1e-6])
    batches = torch.utils.data.DataLoader(dataset, batch_size=2)
    tokens, current, oracle_current, _ = next(iter(batches))
    expected = model.head(torch.cat((oracle_current, current), dim=1)).squeeze(1)
    torch.testing.assert_close(model(tokens.float(), current, oracle_current), expected)
    weights = torch.ones(2, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    before = model.backbone.input_projection.weight.detach().clone()
    for _ in range(2):
        stats, logits = _epoch(model, batches, device, weights, optimizer)
        assert stats["gradient_norm"] > 0
        assert np.isfinite(logits).all()
    assert model.backbone.input_projection.weight.grad.abs().sum() > 0
    assert not torch.equal(model.backbone.input_projection.weight, before)


def test_score_fails_before_loading_cache_for_wrong_selection_digest(tmp_path):
    (tmp_path / "selection.json").write_text("{}")
    missing = tmp_path / "no-cache"
    with pytest.raises(ValueError, match="approved digest"):
        score(missing, missing, missing, tmp_path, "wrong", missing,
              tmp_path / "scored", "disabled", torch.device("cpu"), 0)
