"""CPU checks for auxiliary prediction with the exact baseline event path."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from cv_final_project.models.future_gru import FutureEmbeddingGRU
from cv_final_project.models.gru import CausalGRU


@pytest.mark.parametrize(("num_offsets", "hidden_dim", "num_layers"), [(1, 4, 1), (3, 7, 2)])
@pytest.mark.parametrize("output_dim", [1, 2])
def test_joint_outputs_and_configurable_auxiliary_head(num_offsets, hidden_dim, num_layers, output_dim):
    torch.manual_seed(29)
    baseline = CausalGRU(input_dim=5, hidden_dim=6, num_layers=2, output_dim=output_dim).to("cpu")
    model = FutureEmbeddingGRU(
        baseline, num_offsets, hidden_dim=hidden_dim, num_layers=num_layers
    ).to("cpu")
    model.eval()
    clips = torch.randn(2, 4, 5, device="cpu")

    with torch.no_grad():
        logits, future = model(clips)
        baseline_logits = baseline(clips)

    assert model.baseline is baseline
    assert logits.shape == ((2,) if output_dim == 1 else (2, output_dim))
    torch.testing.assert_close(logits, baseline_logits, rtol=0, atol=0)
    assert future.shape == (2, num_offsets, 5)
    linear_layers = [layer for layer in model.future_head if isinstance(layer, nn.Linear)]
    assert [layer.out_features for layer in linear_layers] == [
        *([hidden_dim] * num_layers),
        num_offsets * 5,
    ]


@pytest.mark.parametrize("loss_source", ["event", "future"])
def test_each_loss_reaches_backbone_and_its_own_head(loss_source):
    torch.manual_seed(57)
    baseline = CausalGRU(input_dim=4, hidden_dim=6).to("cpu")
    model = FutureEmbeddingGRU(baseline, num_future_offsets=2, hidden_dim=5).to("cpu")
    clips = torch.randn(2, 3, 4, device="cpu")

    logits, future = model(clips)
    if loss_source == "event":
        tracked_head, unused_head = baseline.event_head, model.future_head
        output = logits
    else:
        tracked_head, unused_head = model.future_head, baseline.event_head
        output = future
    output.square().mean().backward()

    for component in (baseline.gru, tracked_head):
        gradients = [parameter.grad for parameter in component.parameters()]
        assert all(grad is not None and torch.isfinite(grad).all() for grad in gradients)
        assert any(torch.count_nonzero(grad).item() > 0 for grad in gradients)
    assert all(parameter.grad is None for parameter in unused_head.parameters())


def test_auxiliary_model_rejects_missing_future_offsets():
    with pytest.raises(ValueError, match="num_future_offsets"):
        FutureEmbeddingGRU(CausalGRU(input_dim=5).to("cpu"), num_future_offsets=0)
