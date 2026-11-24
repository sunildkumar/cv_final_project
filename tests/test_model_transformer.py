"""Offline CPU checks for the causal clip transformer."""

import pytest

torch = pytest.importorskip("torch")

from cv_final_project.models.transformer import CausalTransformer


CPU = torch.device("cpu")


@pytest.mark.parametrize(
    ("batch", "clips", "hidden_dim", "num_layers", "num_heads", "feedforward_dim"),
    [(1, 1, 8, 1, 2, 16), (2, 4, 12, 2, 3, 24)],
)
def test_shapes_and_backward(batch, clips, hidden_dim, num_layers, num_heads, feedforward_dim):
    torch.manual_seed(15)
    model = CausalTransformer(
        input_dim=5,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        feedforward_dim=feedforward_dim,
        dropout=0.0,
        max_history=clips,
    ).to(CPU)
    observed = torch.randn(batch, clips, 5, device=CPU)

    states = model.encode_history(observed)
    assert states.shape == (batch, clips, hidden_dim)
    logits = model(observed)
    assert logits.shape == (batch,)
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()

    for parameter in (
        model.input_projection.weight,
        model.position_embedding.weight,
        *(layer.self_attn.in_proj_weight for layer in model.layers),
        model.event_head.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


def test_history_prefix_is_independent_of_future_clips():
    torch.manual_seed(16)
    model = CausalTransformer(input_dim=5, hidden_dim=8, max_history=6).to(CPU).eval()
    observed = torch.randn(2, 6, 5, device=CPU)
    changed_suffix = observed.clone()
    changed_suffix[:, 3:] += 10.0
    changed_history = observed.clone()
    changed_history[:, :3] += 10.0

    with torch.inference_mode():
        full = model.encode_history(observed)
        prefix = model.encode_history(observed[:, :3])
        suffix_changed = model.encode_history(changed_suffix)
        history_changed = model.encode_history(changed_history)

    torch.testing.assert_close(full[:, :3], suffix_changed[:, :3])
    torch.testing.assert_close(full[:, :3], prefix)
    # The final clip is unchanged, but its state should use earlier clips.
    assert not torch.allclose(full[:, -1], history_changed[:, -1])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hidden_dim": 10, "num_heads": 4}, "divisible"),
        ({"num_heads": 0}, "num_heads"),
        ({"num_layers": 0}, "num_layers"),
        ({"max_history": 0}, "max_history"),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_invalid_hyperparameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CausalTransformer(**kwargs)


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((2, 5), "shape"),
        ((2, 2, 6), "shape"),
        ((2, 0, 5), "at least one clip"),
        ((2, 4, 5), "exceeds max_history"),
    ],
)
def test_invalid_history(shape, message):
    model = CausalTransformer(input_dim=5, hidden_dim=8, max_history=3).to(CPU)
    with pytest.raises(ValueError, match=message):
        model(torch.zeros(shape, device=CPU))
