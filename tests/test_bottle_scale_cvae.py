import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_diagnostics import frozen_scores
from cv_final_project.bottle_scale_cvae import (
    DIAGNOSTIC_FILE, DRAW_COUNT, LATENTS, ConditionalVAE, FitBudget, _evaluate, distribution_metrics,
    fit, gaussian_kl, load_selection,
)
from cv_final_project.bottle_scale_cvae_score import (
    _assessment_inputs, _sample_forecasts, logit_of_mean_probability, oracle_slots, projection_metrics,
)
from cv_final_project.bottle_scale_data import Anchors
from cv_final_project.video.bottle_oracle_cache import LEADS, _sha256, write_json


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_energy_and_crps_exclude_draw_diagonal():
    draws = torch.tensor([[[-1.], [1.]]], device="cpu")
    target = torch.zeros((1, 1), device="cpu")
    metrics = distribution_metrics(draws, target, target)
    assert metrics["energy"].item() == pytest.approx(0.)
    assert metrics["pairwise_distance"].item() == pytest.approx(2.)
    assert metrics["sample_variance"].item() == pytest.approx(2.)
    assert metrics["mean_mse"].item() == pytest.approx(0.)
    np.testing.assert_allclose(projection_metrics(draws.numpy()[..., 0], target.numpy()[:, 0])["crps"], 0.)
    draws = draws.expand(1, 2, 3) + 1000
    target = target.expand(1, 3) + 1000
    assert distribution_metrics(draws, target, target)["energy"].item() == pytest.approx(0., abs=2e-7)


def test_gaussian_kl_and_prior_path():
    zeros, ones = torch.zeros(2, LATENTS, device="cpu"), torch.ones(2, LATENTS, device="cpu")
    torch.testing.assert_close(gaussian_kl((ones, zeros), (zeros, zeros)), ones.sum(dim=-1) / 2)
    model = ConditionalVAE(8).to("cpu").eval()
    # Reading either future-conditioned layer would fail the prior-only prediction.
    def forbidden(*args):
        raise AssertionError("posterior used by prior sampler")
    hook = model.posterior.register_forward_pre_hook(forbidden)
    inputs = torch.zeros((2, 16, 8), device="cpu")
    current = torch.linspace(-1, 1, 16, device="cpu").reshape(2, 8)
    eps = torch.randn((2, DRAW_COUNT, LATENTS), device="cpu", generator=torch.Generator().manual_seed(23))
    draws, centers, _ = model.sample(inputs, current, eps)
    assert torch.equal(draws, current[:, None].expand_as(draws))
    torch.testing.assert_close(centers, current)
    with pytest.raises(ValueError, match="training-only"):
        model(inputs, current, current + 1, eps[:, 0])
    hook.remove()
    with torch.no_grad():
        model.readout.weight.normal_(generator=torch.Generator().manual_seed(34))
    changed, _, _ = model.sample(inputs, current, eps)
    assert changed.var(dim=1).mean().item() > .01


def test_stable_oracle_logit_and_averaging_order():
    rng = np.random.default_rng(21)
    current = rng.normal(size=(2, 4))
    future = rng.normal(size=(5, 2, 4))
    state = {"mean": rng.normal(size=8), "scale": rng.uniform(.1, 2, size=8), "weights": rng.normal(size=9)}
    expected, _, _ = frozen_scores(current, future, state, "oracle")
    offset, direction = oracle_slots(current, state)
    logits = (future @ direction + offset).T
    np.testing.assert_allclose(logits, expected.T)
    probability = (1 / (1 + np.exp(-logits))).mean(axis=-1)
    np.testing.assert_allclose(logit_of_mean_probability(logits), np.log(probability / (1 - probability)))
    assert not np.allclose(logit_of_mean_probability(logits), logits.mean(axis=-1))
    np.testing.assert_allclose(logit_of_mean_probability(np.array([[1000., 1000.], [-1000., -1000.]])),
                               [1000., -1000.])


class FixtureEpisode:
    def __init__(self, episode, split, rng):
        self.row = {"episode_id": f"episode-{episode}", "group_id": f"scene-{episode}",
                    "current_ends": list(range(len(LEADS))), "label": episode % 2, "split": split}
        self.current = rng.normal(size=(len(LEADS), 4)).astype(np.float32)
        self.future = self.current + .1
        self.tokens = np.repeat(self.current[:, None], 16, axis=1).astype(np.float16)

    def array(self, name):
        return getattr(self, name)


@pytest.mark.parametrize("scale", [140, 700])
def test_fit_seal_and_matched_projection_pipeline(tmp_path, scale):
    from cv_final_project.bottle_dynamics import Windows

    rng = np.random.default_rng(42)
    episodes = [FixtureEpisode(i, "train" if i < 2 else "validation", rng) for i in range(4)]
    windows = [(episode, j) for episode in episodes for j in range(len(LEADS))]
    current = np.stack([ep.current for ep in episodes])
    future = np.stack([ep.future for ep in episodes])
    anchors = Anchors([ep.row for ep in episodes], windows, current, future)
    cache = SimpleNamespace(
        anchors=lambda: anchors,
        dense=lambda split, tokens: Windows([w for w in windows if w[0].row["split"] == split], tokens),
        scene_ids={"train": range(scale), "validation": range(30)},
        identity={"index_sha256": "dev", "encoder": "fixture", "encoder_revision": "test"},
    )
    output = tmp_path / "fit"
    args = SimpleNamespace(device="cpu", workers=0, wandb="disabled")
    protocol = FitBudget(betas=(.01,), warmup_epochs=1, min_epochs=1, max_epochs=2)
    state = {"mean": np.zeros(8), "scale": np.ones(8), "weights": np.arange(9)}
    oracle_checkpoint = tmp_path / "oracle.npz"
    np.savez(oracle_checkpoint, **state)
    oracle_selection = tmp_path / "selection.json"
    write_json(oracle_selection, {"arms": [
        {"arm": "oracle", "lead_frames": lead, "checkpoint": oracle_checkpoint.name,
         "checkpoint_sha256": _sha256(oracle_checkpoint)} for lead in LEADS
    ]})
    path = fit(cache, output, args, tmp_path, _sha256(oracle_selection), protocol)
    model, selection = load_selection(path, _sha256(path), "dev", scale, torch.device("cpu"))
    assert selection["train_pairs"] == selection["validation_pairs"] == 10
    assert selection["selected_epoch"] > 0
    if scale == 700:
        membership = json.loads((output / DIAGNOSTIC_FILE).read_text())
        assert len(membership) == selection["matched_diagnostics"]["validation_pairs"] == 10
        assert {m["episode_id"] for m in membership} == {"episode-0", "episode-1"}
        curves = json.loads((output / "curves.json").read_text())["0.01"]
        for row in curves:
            assert row["matched"]["validation"]["prior_energy"] == row["validation"]["energy"]
            assert set(row["matched"]["train"]) == {
                "loss", "posterior_mse", "kl_nats", "prior_energy", "prior_mean_mse",
            }
        assert selection["selected_matched_diagnostics"] == curves[selection["selected_epoch"]]["matched"]
    else:
        assert not (output / DIAGNOSTIC_FILE).exists()
    validation = json.loads((output / "validation-projection.json").read_text())
    assert validation["episode_ids"] == ["episode-2", "episode-3"]
    assert len(validation["leads"]) == len(LEADS)
    metrics, projections = _sample_forecasts(model, anchors, {"original": [state] * len(LEADS)},
                                             current, torch.device("cpu"), 0)
    assert metrics["energy"].shape == current.shape[:2]
    values = projections["original"]
    assert values["draw_projection"].shape == (*current.shape[:2], DRAW_COUNT)
    np.testing.assert_allclose(values["logits_det"], (current @ np.arange(4)) + (current @ np.arange(4, 8)) + 8)
    assert values["projection_variance"].min() > 0
    with pytest.raises(ValueError, match="development cache"):
        load_selection(path, _sha256(path), "other-dev", scale, torch.device("cpu"))
    with (output / "curves.json").open("a") as curves:
        curves.write(" ")
    with pytest.raises(ValueError, match="curves.json"):
        load_selection(path, _sha256(path), "dev", scale, torch.device("cpu"))


def test_assessment_rejects_cvae_release_mismatch_before_opening_any_index(tmp_path):
    release = tmp_path / "release.json"
    write_json(release, {
        "development_index_sha256": {"1x": "a", "5x": "b"},
        "deterministic_selection_sha256": {"1x": "c", "5x": "d"},
        "cvae_selection_sha256": {"1x": "e" * 64, "5x": "f" * 64},
        "assessment_index_sha256": "assessment",
    })
    args = SimpleNamespace(small_index_sha="a", large_index_sha="b", small_fit_sha="c", large_fit_sha="d",
                           test_index_sha="assessment", small_cvae_sha="g", large_cvae_sha="f" * 64,
                           release=release, release_sha=_sha256(release))
    with pytest.raises(ValueError, match="CVAE seals differ"):
        _assessment_inputs(args)


def test_assessment_exports_matched_bootstrap_and_baseline_oracle(tmp_path, monkeypatch):
    from cv_final_project import bottle_scale_cvae_score as evaluation
    from cv_final_project.bottle_scale_score import summarize

    rng = np.random.default_rng(42)
    episodes = [FixtureEpisode(i, "test", rng) for i in range(4)]
    windows = [(episode, j) for episode in episodes for j in range(len(LEADS))]
    current = np.stack([ep.current for ep in episodes])
    future = np.stack([ep.future for ep in episodes])
    anchors = Anchors([ep.row for ep in episodes], windows, current, future)
    state = {"mean": np.zeros(8), "scale": np.ones(8), "weights": np.arange(9)}
    thresholds, baseline = {}, {}
    for scale in ("1x", "5x"):
        for scope in ("original", "scale"):
            name = f"{scale}/{scope}-oracle-transformer"
            baseline[name] = ((current @ np.arange(4)) + (current @ np.arange(4, 8)) + 8).T
            thresholds[name] = np.zeros(len(LEADS))
    _, arrays, _ = summarize(anchors, baseline, thresholds, [])
    deterministic = tmp_path / "baseline"
    deterministic.mkdir()
    prediction_file = deterministic / "predictions-and-bootstrap.npz"
    forecast_file = deterministic / "forecasts-and-projections.npz"
    np.savez(prediction_file, **arrays)
    np.savez(forecast_file, episodes=anchors.episode_ids, current=current, actual=future,
             **{"1x_transformer": current, "5x_transformer": current})

    models = {scale: ConditionalVAE(4).to("cpu").eval() for scale in ("1x", "5x")}
    bundles = {scale: {"oracle": {}, "linear": {}} for scale in models}
    readout = {("oracle", lead): ({"threshold_logit": 0}, state) for lead in LEADS}
    monkeypatch.setattr(evaluation, "_assessment_inputs", lambda args: (models, bundles, anchors, {}))
    monkeypatch.setattr(evaluation, "_load_linear_artifact", lambda artifact: readout)
    args = SimpleNamespace(baseline=deterministic, baseline_sha="fixture", output=tmp_path / "assessment",
                           baseline_predictions_sha=_sha256(prediction_file),
                           baseline_forecasts_sha=_sha256(forecast_file), device="cpu", workers=0, wandb="disabled")
    evaluation.score(args)
    with np.load(args.output / "predictions-and-bootstrap.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["draws"], arrays["draws"])
        np.testing.assert_array_equal(saved["episode_ids"], arrays["episode_ids"])
        assert len(saved["arm_names"]) == 12
        # Zero initialization emits the current pooled forecast at both scales.
        np.testing.assert_allclose(saved["logits"], np.broadcast_to(saved["logits"][0], saved["logits"].shape))
    bundle = json.loads((args.output / "results.json").read_text())
    assert all(row["draw_logit_sd_mean"] < 1e-12 for row in bundle["decision_projection"])


def test_objective_diagnostics_leave_prior_energy_and_rng_unchanged():
    cpu = torch.device("cpu")
    fixture_noise = torch.Generator(device=cpu).manual_seed(19)
    model = ConditionalVAE(4).to(cpu)
    with torch.no_grad():
        model.readout.weight.normal_(generator=fixture_noise)
        model.posterior.weight.normal_(generator=fixture_noise)
    tokens = torch.ones((2, 16, 4), device=cpu)
    current = torch.zeros((2, 4), device=cpu)
    target = torch.full_like(current, .1)
    batch = [(tokens, current, target)]
    original_rng = torch.random.get_rng_state()
    expected, absent = _evaluate(model, batch, cpu)
    observed, objective = _evaluate(model, batch, cpu, .01)
    repeated = _evaluate(model, batch, cpu, .01)
    assert absent is None
    assert expected == observed and (observed, objective) == repeated
    assert objective["kl_nats"] > 0
    assert objective["loss"] > 0
    assert not model.training
    assert torch.equal(torch.random.get_rng_state(), original_rng)
