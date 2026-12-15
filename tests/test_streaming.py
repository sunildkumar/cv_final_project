"""CPU checks of rollout state, causality and residual supervision."""

import pytest

torch = pytest.importorskip("torch")

from cv_final_project.models.streaming import StreamingForecaster


@pytest.fixture(params=["mlp", "rnn", "gru", "transformer"])
def model(request):
    torch.manual_seed(74)
    return StreamingForecaster(
        request.param, input_dim=6, hidden_dim=8, depth=2, memory_tokens=3,
        num_heads=2, num_future_offsets=2,
    ).cpu().eval()


def test_streaming_matches_sequence_and_reset(model):
    clips = torch.randn(2, 4, 6, device="cpu")
    logits, future, final = model(clips)
    assert logits.shape == (2, 4)
    assert future.shape == (2, 4, 2, 6)
    state = None
    for index, clip in enumerate(clips.unbind(1)):
        prediction, forecast, state = model(clip, state)
        torch.testing.assert_close(prediction, logits[:, index])
        torch.testing.assert_close(forecast, future[:, index])
    torch.testing.assert_close(state, final)
    if state is not None:
        assert state.shape == (2, model.state_slots, 8)
    # Reset one row independently by starting a fresh episode.
    torch.testing.assert_close(model(clips[:1, 0])[0], logits[:1, 0])


def test_history_and_future_loss_gradients(model):
    clips = torch.randn(2, 3, 6, device="cpu", requires_grad=True)
    _, _, state = model(clips[:, :2])
    logits, future, _ = model(clips[:, 2], state)
    history = torch.autograd.grad(logits.sum(), clips, retain_graph=True)[0][:, :2]
    assert bool(history.abs().sum() > 0) == (state is not None)
    future.square().mean().backward()
    for module in (model.backbone, model.future_head):
        for parameter in module.parameters():
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.classifier.parameters())


def test_zero_delta_is_persistence(model):
    for parameter in model.future_head.parameters():
        torch.nn.init.zeros_(parameter)
    clips = torch.randn(1, 6, device="cpu")
    _, future, _ = model(clips)
    torch.testing.assert_close(future, clips[:, None].expand(-1, 2, -1))


def test_classification_only_and_invalid_inputs():
    model = StreamingForecaster("gru", input_dim=6, hidden_dim=8).cpu()
    clips = torch.ones(1, 6, device="cpu")
    logits, future, state = model(clips)
    assert logits.shape == (1,)
    assert model.future_head is future is None
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    with pytest.raises(ValueError, match="state"):
        model(clips.expand(2, -1), state)
    with pytest.raises(ValueError, match="nonempty"):
        model(clips[:, :5])
    with pytest.raises(ValueError, match="divisible"):
        StreamingForecaster("transformer", hidden_dim=7)
