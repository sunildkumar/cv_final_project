import pytest

torch = pytest.importorskip("torch")

from cv_final_project.stream_tune_models import FEATURE_DIM, GRID_SIZE, Classifier, Predictor


@pytest.fixture
def embeddings():
    generator = torch.Generator(device="cpu").manual_seed(2026)
    x = torch.randn(2, FEATURE_DIM, generator=generator, device="cpu")
    future = torch.randn(x.shape, generator=generator, device="cpu")
    grid = torch.randn(2, GRID_SIZE, FEATURE_DIM, generator=generator, device="cpu")
    return x, future, grid


@pytest.mark.parametrize("kind", ["mlp", "guided", "cvae", "transformer"])
def test_predictors_start_at_persistence_and_fit(kind, embeddings):
    x, future, grid = embeddings
    model = Predictor(kind, width=16, dropout=0.1, seed=42).to("cpu")
    torch.testing.assert_close(model.predict(x, grid), x)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = model.loss(x, future, grid, oracle=lambda a, b: a[:, :3] + b[:, :3], beta=0.2)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert not torch.allclose(model.eval().predict(x, grid), x)


def test_matched_classifier_initialization_and_grid_input(embeddings):
    x, future, grid = embeddings
    rng_before = torch.random.get_rng_state()
    models = {
        kind: Classifier(kind, width=16, dropout=0.1, seed=42).to("cpu").eval()
        for kind in ("direct", "pair", "current")
    }
    forecast = Predictor("transformer", width=16, dropout=0.1, seed=42).to("cpu").eval()
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    direct, pair, current = (models[kind] for kind in ("direct", "pair", "current"))
    for direct_param, forecast_param in zip(direct.transformer.parameters(), forecast.parameters(), strict=True):
        assert torch.equal(direct_param, forecast_param)
    for direct_param, pair_param in zip(direct.head.parameters(), pair.head.parameters(), strict=True):
        assert torch.equal(direct_param, pair_param)
    torch.testing.assert_close(direct(x, grid.half()), pair(x, x))
    assert current(x).shape == pair(x, future).shape == (len(x), 3)
    with pytest.raises(ValueError, match="current grid"):
        direct(x, grid[:, :-1])
    with pytest.raises(ValueError, match="second embedding"):
        pair(x)

    with torch.no_grad():
        direct.transformer.model.readout.weight.fill_(0.01)
        direct.transformer.model.readout.weight[:, 0].fill_(0.1)
        assert not torch.allclose(direct(x, grid), direct(x, grid.flip((1,))))


def test_cvae_averages_fixed_prior_draws(embeddings):
    x, future, _ = embeddings
    predictor = Predictor("cvae", width=16, dropout=0.1, seed=42).to("cpu").eval()
    cvae = predictor.model
    with torch.no_grad():
        assert predictor.loss(x, future, beta=0.2) > predictor.loss(x, future, beta=0)
        cvae.decoder[-1].weight.fill_(0.01)

        def forbid_posterior(*args):
            raise AssertionError("forecast used the training posterior")

        cvae.posterior.register_forward_pre_hook(forbid_posterior)
        context = cvae.context(x)
        prior = cvae._normal(cvae.prior(context))
        assert cvae.inference_noise.shape == (16, 16)
        forecasts = []
        for noise in cvae.inference_noise:
            latent = prior.loc + prior.scale * noise
            forecasts.append(x + cvae.decoder(torch.cat((context, latent), dim=-1)))
        assert not torch.allclose(forecasts[0], forecasts[1])
        prediction = predictor.predict(x)
        torch.testing.assert_close(prediction, torch.stack(forecasts).mean(dim=0))
        torch.rand(4, device="cpu")
        torch.testing.assert_close(predictor.predict(x), prediction, rtol=0, atol=0)


def test_guided_kl_keeps_gradient_through_forecast_and_freezes_oracle(embeddings):
    x, future, _ = embeddings
    predictor = Predictor("guided", width=16, dropout=0, seed=42).to("cpu")
    oracle = Classifier("pair", width=16, dropout=0, seed=42).to("cpu").eval()
    mse = predictor.loss(x, future)
    with pytest.raises(ValueError, match="frozen oracle"):
        predictor.loss(x, future, beta=0.5)
    loss = predictor.loss(x, future, oracle=oracle, beta=0.5)
    assert loss > mse
    (loss - mse).backward()
    assert torch.count_nonzero(predictor.model.readout.weight.grad) > 0
    assert all(parameter.grad is None for parameter in oracle.parameters())
