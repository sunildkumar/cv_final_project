import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_dynamics import TokenTransformer
from cv_final_project.bottle_finetune import _initialize, _logits, _parity, score


def test_staged_head_replays_frozen_probe_and_preserves_scalers():
    device = torch.device("cpu")
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    backbone = TokenTransformer(4).to(device)
    with torch.no_grad():
        backbone.readout.weight.normal_(std=0.01)
    probe = {"mean": rng.normal(size=8), "scale": rng.uniform(0.1, 2.0, size=8),
             "weights": rng.normal(size=9)}
    model = _initialize(4, backbone.state_dict(), probe, device)
    tokens, current, oracle = (
        torch.randn(shape, device=device) for shape in ((3, 6, 4), (3, 4), (3, 4))
    )
    with torch.no_grad():
        forecast = backbone(tokens, current)
        features = torch.cat((oracle, forecast), dim=1).numpy().astype(np.float64)
        np.testing.assert_allclose(model(tokens, current, oracle).numpy(), _logits(features, probe),
                                   atol=1e-12, rtol=0)
    assert model.mean.dtype == model.scale.dtype == torch.float64
    assert not model.mean.requires_grad and not model.scale.requires_grad
    np.testing.assert_array_equal(model.mean.numpy(), probe["mean"])
    np.testing.assert_array_equal(model.scale.numpy(), probe["scale"])


def test_staged_zero_head_delays_backbone_gradient_until_next_batch():
    device = torch.device("cpu")
    torch.manual_seed(2026)
    backbone = TokenTransformer(4).to(device)
    with torch.no_grad():
        backbone.readout.weight.normal_(std=0.01)
    model = _initialize(4, backbone.state_dict(), {
        "mean": np.zeros(8), "scale": np.ones(8), "weights": np.zeros(9),
    }, device)
    tokens = torch.randn(4, 6, 4, device=device)
    current = torch.randn(4, 4, device=device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    labels = torch.tensor([1, 0, 0, 1], device=device, dtype=torch.float64)
    for epoch in range(2):
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens, current, current)
        torch.nn.functional.binary_cross_entropy_with_logits(logits, labels).backward()
        projection_gradient = model.backbone.input_projection.weight.grad
        assert bool(projection_gradient.abs().sum().item() > 0) == bool(epoch)
        assert model.head.weight.grad.abs().sum().item() > 0
        optimizer.step()


def test_replay_and_assessment_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="exceeds"):
        _parity(np.array([0.01]), np.array([0.0]))

    (tmp_path / "selection.json").write_text("{}")
    missing = tmp_path / "no-cache"
    with pytest.raises(ValueError, match="approved digest"):
        score(missing, missing, missing, tmp_path, "wrong", missing,
              tmp_path / "scored", "disabled", torch.device("cpu"), 0)
