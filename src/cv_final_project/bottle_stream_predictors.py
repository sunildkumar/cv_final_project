"""Residual future-embedding predictors for the matched bottle stream."""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.distributions import Normal, kl_divergence
from torch.func import functional_call
from torch.nn import functional as F

from .bottle_dynamics import ResidualMLP

FEATURE_DIM = 1024
GRID_SIZE = 16
CVAE_LATENTS = 16
CVAE_DRAWS = 16
CVAE_EVAL_SEED = 20261215
CVAE_KL_WEIGHT = 0.01
ORACLE_KL_WEIGHT = 1.0

Oracle = Callable[[Tensor, Tensor], Tensor]


class _Regression:
    def loss(self, x, future, grid=None, oracle=None):
        mse = F.mse_loss(self.predict(x, grid), future)
        return mse, {"mse": mse}


class StreamMLP(_Regression, ResidualMLP):
    """Predict the future residual from the pooled current embedding."""

    def __init__(self):
        super().__init__(FEATURE_DIM)

    def predict(self, x, grid=None):
        return self(x, x)


class SpatialTransformer(_Regression, nn.Module):
    """Use position-aware attention over the current global and 4×4 grid tokens."""

    def __init__(self):
        super().__init__()
        width = 128
        self.projection = nn.Linear(FEATURE_DIM, width)
        self.positions = nn.Parameter(torch.randn(1, GRID_SIZE + 1, width) * 0.02)
        self.blocks = nn.Sequential(*(nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=4 * width, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        ) for _ in range(2)))
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, FEATURE_DIM)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def predict(self, x, grid=None):
        if grid is None or grid.shape != (len(x), GRID_SIZE, FEATURE_DIM):
            raise ValueError(f"transformer requires a current grid of shape [B, {GRID_SIZE}, {FEATURE_DIM}]")
        tokens = torch.cat((x[:, None], grid), dim=1)
        tokens = self.projection(tokens) + self.positions
        context = self.norm(self.blocks(tokens)[:, 0])
        return x + self.readout(context)


class StreamCVAE(nn.Module):
    """Learn a conditional prior and a training posterior over the future residual."""

    def __init__(self):
        super().__init__()
        width = 256
        self.context = nn.Sequential(nn.Linear(FEATURE_DIM, width), nn.GELU())
        self.target = nn.Sequential(nn.Linear(FEATURE_DIM, 64), nn.GELU())
        self.prior = nn.Linear(width, 2 * CVAE_LATENTS)
        self.posterior = nn.Linear(width + 64, 2 * CVAE_LATENTS)
        self.decoder = nn.Sequential(
            nn.Linear(width + CVAE_LATENTS, width), nn.GELU(), nn.Linear(width, FEATURE_DIM),
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

        generator = torch.Generator(device="cpu").manual_seed(CVAE_EVAL_SEED)
        noise = torch.randn(CVAE_DRAWS, CVAE_LATENTS, generator=generator, device="cpu")
        self.register_buffer("inference_noise", noise)

    @staticmethod
    def _normal(parameters):
        mean, log_std = parameters.chunk(2, dim=-1)
        return Normal(mean, log_std.clamp(-5, 3).exp(), validate_args=False)

    def sample(self, x):
        """Decode [B, 16, 1024] prior draws with fixed evaluation noise."""
        context = self.context(x)
        prior = self._normal(self.prior(context))
        latent = prior.loc[:, None] + prior.scale[:, None] * self.inference_noise
        context = context[:, None].expand(-1, CVAE_DRAWS, -1)
        return x[:, None] + self.decoder(torch.cat((context, latent), dim=-1))

    def predict(self, x, grid=None):
        return self.sample(x).mean(dim=1)

    def loss(self, x, future, grid=None, oracle=None):
        context = self.context(x)
        prior = self._normal(self.prior(context))
        target = self.target(future - x)
        posterior = self._normal(self.posterior(torch.cat((context, target), dim=-1)))
        latent = posterior.rsample() if self.training else posterior.loc
        prediction = x + self.decoder(torch.cat((context, latent), dim=-1))
        mse = F.mse_loss(prediction, future)
        kl = kl_divergence(posterior, prior).sum(dim=-1).mean()
        return mse + CVAE_KL_WEIGHT * kl, {"mse": mse, "kl": kl}


class OracleGuidedMLP(StreamMLP):
    """Distill actual-future oracle distributions into the residual MLP."""

    def loss(self, x, future, grid=None, oracle: Oracle | None = None):
        if oracle is None:
            raise ValueError("guided predictor loss requires a frozen oracle")
        prediction = self.predict(x, grid)
        mse = F.mse_loss(prediction, future)
        with torch.no_grad():
            target = oracle(x, future).softmax(dim=-1)
        if isinstance(oracle, nn.Module):
            # Retain gradients through the future input even if a caller supplied
            # a teacher module whose parameters still require gradients.
            parameters = {name: value.detach() for name, value in oracle.named_parameters()}
            logits = functional_call(oracle, parameters, (x, prediction))
        else:
            logits = oracle(x, prediction)
        oracle_kl = F.kl_div(logits.log_softmax(dim=-1), target, reduction="batchmean")
        return mse + ORACLE_KL_WEIGHT * oracle_kl, {"mse": mse, "oracle_kl": oracle_kl}


def make_predictor(kind: str) -> nn.Module:
    constructors = {
        "mlp": StreamMLP,
        "transformer": SpatialTransformer,
        "cvae": StreamCVAE,
        "guided": OracleGuidedMLP,
    }
    if kind not in constructors:
        raise ValueError(f"unknown stream predictor: {kind}")
    return constructors[kind]()
