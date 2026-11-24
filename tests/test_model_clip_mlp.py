"""CPU checks for the current-clip event head using synthetic embeddings."""

import pytest

torch = pytest.importorskip("torch")

from cv_final_project.models.clip_mlp import CurrentClipMLP


def test_default_head_ignores_all_earlier_clips():
    torch.manual_seed(23)
    model = CurrentClipMLP().to("cpu").eval()
    observed = torch.randn(2, 4, 1024, device="cpu")
    with torch.inference_mode():
        logits = model(observed)
        latest_clip_only = model(observed[:, -1:])
    assert logits.shape == (2,)
    torch.testing.assert_close(logits, latest_clip_only, rtol=0, atol=0)


def test_width_and_depth_change_the_parameter_budget():
    def parameter_count(hidden_dim, num_layers):
        model = CurrentClipMLP(input_dim=8, hidden_dim=hidden_dim, num_layers=num_layers)
        return sum(parameter.numel() for parameter in model.parameters())

    shallow = parameter_count(4, 1)
    assert parameter_count(8, 1) > shallow
    assert parameter_count(4, 2) > shallow


@pytest.mark.parametrize("hidden_dim,num_layers", [(4, 1), (7, 3)])
def test_configured_head_backpropagates_through_current_clip(hidden_dim, num_layers):
    torch.manual_seed(23)
    model = CurrentClipMLP(8, hidden_dim, num_layers, dropout=0.0).to("cpu")
    observed = torch.randn(1, 3, 8, device="cpu", requires_grad=True)
    logits = model(observed)
    assert logits.shape == (1,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.ones_like(logits)
    )
    loss.backward()

    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)
        for p in model.parameters()
    )
    assert torch.count_nonzero(observed.grad[:, :-1]) == 0
    assert torch.count_nonzero(observed.grad[:, -1]) > 0


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"input_dim": 0}, "input_dim"),
        ({"hidden_dim": 0}, "hidden_dim"),
        ({"num_layers": 0}, "num_layers"),
        ({"dropout": 1.1}, "dropout"),
    ],
)
def test_invalid_model_configuration(kwargs, field):
    with pytest.raises(ValueError, match=field):
        CurrentClipMLP(**kwargs)


@pytest.mark.parametrize("shape", [(2, 8), (1, 0, 8), (1, 2, 7)])
def test_invalid_observed_shape(shape):
    model = CurrentClipMLP(input_dim=8).to("cpu")
    with pytest.raises(ValueError, match="observed"):
        model(torch.zeros(shape, device="cpu"))
