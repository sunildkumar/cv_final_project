"""CPU checks for the temporal event baseline."""

import pytest

torch = pytest.importorskip("torch")
from cv_final_project.models.gru import CausalGRU


@pytest.mark.parametrize(("hidden_dim", "num_layers", "num_clips"), [(4, 1, 1), (9, 3, 4)])
def test_gru_preserves_batch_and_clip_axes(hidden_dim, num_layers, num_clips):
    model = CausalGRU(input_dim=5, hidden_dim=hidden_dim, num_layers=num_layers).to("cpu")
    clips = torch.zeros(1, num_clips, 5, device="cpu")

    assert model.encode_history(clips).shape == (1, num_clips, hidden_dim)
    assert model(clips).shape == (1,)
    assert model.gru.num_layers == num_layers


def test_gru_encodes_prefix_without_seeing_later_clips():
    torch.manual_seed(42)
    model = CausalGRU(input_dim=5, hidden_dim=7, num_layers=2, dropout=0.2).to("cpu")
    model.eval()
    clips = torch.randn(2, 6, 5, device="cpu")
    changed_later_clips = clips.clone()
    changed_later_clips[:, 3:] += 50

    with torch.no_grad():
        full_states = model.encode_history(clips)
        prefix_states = model.encode_history(clips[:, :3])
        changed_states = model.encode_history(changed_later_clips)

    torch.testing.assert_close(full_states[:, :3], prefix_states)
    torch.testing.assert_close(full_states[:, :3], changed_states[:, :3])


def test_gru_event_logit_passes_gradients_to_earlier_clips():
    torch.manual_seed(13)
    model = CausalGRU(input_dim=4, hidden_dim=6).to("cpu")
    clips = torch.randn(2, 3, 4, device="cpu", requires_grad=True)

    model(clips).sum().backward()

    assert torch.isfinite(clips.grad).all()
    assert torch.count_nonzero(clips.grad[:, 0]).item() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("shape", [(2, 5), (2, 3, 4), (2, 0, 5)])
def test_gru_rejects_invalid_histories(shape):
    model = CausalGRU(input_dim=5).to("cpu")
    with pytest.raises(ValueError, match="observed"):
        model(torch.zeros(shape, device="cpu"))


@pytest.mark.parametrize(
    ("key", "value"),
    [("input_dim", 0), ("hidden_dim", -1), ("num_layers", 0), ("dropout", 1.0)],
)
def test_gru_rejects_invalid_configuration(key, value):
    with pytest.raises(ValueError, match=key):
        CausalGRU(**{key: value})
