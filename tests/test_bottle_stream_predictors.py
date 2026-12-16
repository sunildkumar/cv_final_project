import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_stream_predictors import FEATURE_DIM, make_predictor
from torch import nn


@pytest.fixture
def embeddings():
    generator = torch.Generator(device="cpu").manual_seed(51)
    x = torch.randn((3, FEATURE_DIM), generator=generator, device="cpu")
    future = torch.randn(x.shape, generator=generator, device="cpu")
    grid = torch.randn((3, 16, FEATURE_DIM), generator=generator, device="cpu")
    return x, future, grid


@pytest.mark.parametrize("kind", ["mlp", "transformer", "cvae", "guided"])
def test_predictor_starts_at_persistence_and_trains(kind, embeddings):
    torch.manual_seed(23)
    x, future, grid = embeddings
    model = make_predictor(kind).to("cpu")
    oracle = lambda current, terminal: current[:, :3] + terminal[:, :3]
    torch.testing.assert_close(model.predict(x, grid), x)

    loss, diagnostics = model.loss(x, future, grid, oracle=oracle)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert all(value.ndim == 0 and torch.isfinite(value) for value in diagnostics.values())
    torch.testing.assert_close(diagnostics["mse"], (x - future).square().mean())

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss.backward()
    optimizer.step()
    updated = model.predict(x, grid)
    assert updated.shape == x.shape
    assert not torch.allclose(updated, x)


def test_transformer_requires_grid_and_uses_spatial_positions(embeddings):
    torch.manual_seed(24)
    x, _, grid = embeddings
    model = make_predictor("transformer").to("cpu").eval()
    with pytest.raises(ValueError, match="current grid"):
        model.predict(x)
    with pytest.raises(ValueError, match="current grid"):
        model.predict(x, grid[:, :-1])

    with torch.no_grad():
        model.readout.weight.normal_(std=0.01)
        baseline = model.predict(x, grid)
        reversed_grid = model.predict(x, grid.flip(dims=(1,)))
        assert not torch.allclose(baseline, reversed_grid)


def test_cvae_inference_uses_fixed_current_only_prior_draws(embeddings):
    torch.manual_seed(25)
    x, _, _ = embeddings
    model = make_predictor("cvae").to("cpu").eval()

    def forbid_posterior(*args):
        raise AssertionError("future-conditioned posterior used during prediction")

    handle = model.posterior.register_forward_pre_hook(forbid_posterior)
    with torch.no_grad():
        model.decoder[-1].weight.normal_(std=0.01)
        draws = model.sample(x)
        assert draws.shape == (len(x), 16, FEATURE_DIM)
        assert (draws.var(dim=1) > 0).any()
        torch.testing.assert_close(model.predict(x), draws.mean(dim=1))
        torch.manual_seed(26)
        torch.testing.assert_close(model.predict(x), draws.mean(dim=1), rtol=0, atol=0)
    handle.remove()


def test_guided_loss_backpropagates_oracle_kl_only_into_student(embeddings):
    torch.manual_seed(27)
    x, future, _ = embeddings
    model = make_predictor("guided").to("cpu")

    class Teacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(6, 3, device="cpu")

        def forward(self, current, terminal):
            return self.head(torch.cat((current[:, :3], terminal[:, :3]), dim=-1))

    with pytest.raises(ValueError, match="frozen oracle"):
        model.loss(x, future)

    teacher = Teacher().eval()
    _, diagnostics = model.loss(x, future, oracle=teacher)
    diagnostic = diagnostics["oracle_kl"]
    assert diagnostic.item() > 0
    with torch.no_grad():
        target = teacher(x, future).softmax(dim=-1)
        predicted = teacher(x, model.predict(x)).softmax(dim=-1)
        expected = (target * (target.log() - predicted.log())).sum(dim=-1).mean()
    torch.testing.assert_close(diagnostic, expected)
    diagnostic.backward()
    assert torch.count_nonzero(model.readout.weight.grad) > 0
    assert all(parameter.grad is None for parameter in teacher.parameters())
