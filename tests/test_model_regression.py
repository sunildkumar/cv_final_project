"""CPU checks for the optional two-coordinate prediction heads."""

import pytest

torch = pytest.importorskip("torch")

from cv_final_project.models.clip_mlp import CurrentClipMLP
from cv_final_project.models.gru import CausalGRU
from cv_final_project.models.transformer import CausalTransformer


@pytest.mark.parametrize("model_type", [CurrentClipMLP, CausalGRU, CausalTransformer])
def test_two_coordinate_outputs_are_raw_and_trainable(model_type):
    torch.manual_seed(7)
    model = model_type(input_dim=5, hidden_dim=8, output_dim=2).to("cpu").eval()
    head = model.head[-1] if isinstance(model, CurrentClipMLP) else model.event_head
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.tensor([2.0, -1.0], device="cpu"))

    observed = torch.randn(1, 2, 5, device="cpu")
    prediction = model(observed)
    assert prediction.shape == (1, 2)
    torch.testing.assert_close(prediction, torch.tensor([[2.0, -1.0]], device="cpu"))

    torch.nn.functional.mse_loss(prediction, torch.zeros_like(prediction)).backward()
    assert torch.isfinite(head.bias.grad).all()
    assert torch.count_nonzero(head.bias.grad).item() == 2


@pytest.mark.parametrize("model_type", [CurrentClipMLP, CausalGRU, CausalTransformer])
def test_output_width_must_be_positive_integer(model_type):
    with pytest.raises(ValueError, match="output_dim"):
        model_type(output_dim=0)
