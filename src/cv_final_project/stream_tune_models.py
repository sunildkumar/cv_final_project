"""Models for controlled width and dropout sweeps on the bottle stream."""

import torch
from torch import Tensor, nn
from torch.distributions import Normal, kl_divergence
from torch.func import functional_call
from torch.nn import functional as F

from .bottle_stream import Target
from .bottle_stream_predictors import CVAE_DRAWS, CVAE_EVAL_SEED, CVAE_LATENTS, FEATURE_DIM, GRID_SIZE


def _readout(width: int) -> nn.Linear:
    layer = nn.Linear(width, FEATURE_DIM)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class _ResidualMLP(nn.Module):
    def __init__(self, width: int, dropout: float, depth: int = 2):
        super().__init__()
        width *= 4
        self.hidden = nn.Sequential(
            nn.Linear(FEATURE_DIM, width), nn.GELU(), nn.Dropout(dropout),
            *(layer for _ in range(depth - 1) for layer in (nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout))),
        )
        self.readout = _readout(width)

    def forward(self, x: Tensor, grid: Tensor | None = None) -> Tensor:
        return x + self.readout(self.hidden(x))


class _SpatialTransformer(nn.Module):
    def __init__(self, width: int, dropout: float, depth: int = 2):
        super().__init__()
        self.projection = nn.Linear(FEATURE_DIM, width)
        self.positions = nn.Parameter(torch.randn(1, GRID_SIZE + 1, width) * 0.02)
        self.blocks = nn.Sequential(*(nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=4 * width, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        ) for _ in range(depth)))
        self.norm = nn.LayerNorm(width)
        self.readout = _readout(width)

    def forward(self, x: Tensor, grid: Tensor | None = None) -> Tensor:
        if grid is None or grid.shape != (len(x), GRID_SIZE, FEATURE_DIM):
            raise ValueError(f"transformer requires a current grid of shape [B, {GRID_SIZE}, {FEATURE_DIM}]")
        tokens = torch.cat((x[:, None], grid.to(dtype=x.dtype)), dim=1)
        tokens = self.projection(tokens) + self.positions
        context = self.norm(self.blocks(tokens)[:, 0])
        return x + self.readout(context)


class _CVAE(nn.Module):
    def __init__(self, width: int, dropout: float, depth: int = 2):
        super().__init__()
        width *= 2
        self.context = nn.Sequential(nn.Linear(FEATURE_DIM, width), nn.GELU(), nn.Dropout(dropout))
        self.target = nn.Sequential(nn.Linear(FEATURE_DIM, 64), nn.GELU(), nn.Dropout(dropout))
        self.prior = nn.Linear(width, 2 * CVAE_LATENTS)
        self.posterior = nn.Linear(width + 64, 2 * CVAE_LATENTS)
        self.decoder = nn.Sequential(
            nn.Linear(width + CVAE_LATENTS, width), nn.GELU(), nn.Dropout(dropout),
            *(layer for _ in range(max(0, depth-2)) for layer in
              (nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout))), _readout(width),
        )
        if depth == 1:
            self.decoder = _readout(width + CVAE_LATENTS)
        generator = torch.Generator(device="cpu").manual_seed(CVAE_EVAL_SEED)
        noise = torch.randn(CVAE_DRAWS, CVAE_LATENTS, generator=generator, device="cpu")
        self.register_buffer("inference_noise", noise)

    @staticmethod
    def _normal(parameters: Tensor) -> Normal:
        mean, log_std = parameters.chunk(2, dim=-1)
        return Normal(mean, log_std.clamp(-5, 3).exp(), validate_args=False)

    def forward(self, x: Tensor, grid: Tensor | None = None) -> Tensor:
        context = self.context(x)
        prior = self._normal(self.prior(context))
        latent = prior.loc[:, None] + prior.scale[:, None] * self.inference_noise
        context = context[:, None].expand(-1, CVAE_DRAWS, -1)
        residual = self.decoder(torch.cat((context, latent), dim=-1))
        return (x[:, None] + residual).mean(dim=1)

    def components(self, x: Tensor, future: Tensor):
        context = self.context(x)
        prior = self._normal(self.prior(context))
        target = self.target(future - x)
        posterior = self._normal(self.posterior(torch.cat((context, target), dim=-1)))
        latent = posterior.rsample() if self.training else posterior.loc
        prediction = x + self.decoder(torch.cat((context, latent), dim=-1))
        kl = kl_divergence(posterior, prior).sum(dim=-1).mean()
        return F.mse_loss(prediction, future), kl

    def loss(self, x, future, beta):
        mse, kl = self.components(x, future)
        return mse + beta * kl


class Predictor(nn.Module):
    """Predict the future residual and supply the matching fit objective."""

    def __init__(self, kind: str, width: int, dropout: float, seed: int, depth: int = 2):
        super().__init__()
        constructors = {
            "mlp": _ResidualMLP,
            "guided": _ResidualMLP,
            "cvae": _CVAE,
            "transformer": _SpatialTransformer,
        }
        if kind not in constructors:
            raise ValueError(f"unknown stream predictor: {kind}")
        self.kind = kind
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self.model = constructors[kind](width, dropout, depth)

    def forward(self, x: Tensor, grid: Tensor | None = None) -> Tensor:
        return self.model(x, grid)

    def predict(self, x: Tensor, grid: Tensor | None = None) -> Tensor:
        return self(x, grid)

    def loss(self, x, future, grid=None, oracle=None, beta=0.0) -> Tensor:
        if self.kind == "cvae":
            return self.model.loss(x, future, beta)

        prediction = self.predict(x, grid)
        mse = F.mse_loss(prediction, future)
        if self.kind != "guided" or beta == 0:
            return mse
        if oracle is None:
            raise ValueError("guided predictor loss requires a frozen oracle")
        with torch.no_grad():
            target = oracle(x, future).softmax(dim=-1)
        if isinstance(oracle, nn.Module):
            parameters = {name: value.detach() for name, value in oracle.named_parameters()}
            logits = functional_call(oracle, parameters, (x, prediction))
        else:
            logits = oracle(x, prediction)
        kl = F.kl_div(logits.log_softmax(dim=-1), target, reduction="batchmean")
        return mse + beta * kl


class Classifier(nn.Module):
    """Classify from current, paired, or current spatial features."""

    def __init__(self, kind: str, width: int, dropout: float, seed: int, depth: int | None = None):
        super().__init__()
        if depth is None:
            depth = 2 if kind == "direct" else 1
        if kind not in {"current", "pair", "direct"}:
            raise ValueError(f"unknown stream classifier: {kind}")
        self.kind = kind
        if kind == "direct":
            self.transformer = Predictor("transformer", width, dropout, seed, depth)
        inputs = FEATURE_DIM if kind == "current" else 2 * FEATURE_DIM
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self.head = nn.Sequential(
                nn.Linear(inputs, width), nn.GELU(), nn.Dropout(dropout),
                *(layer for _ in range(depth - 1 if kind != "direct" else 0)
                  for layer in (nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout))),
                nn.Linear(width, len(Target)),
            )

    def forward(self, x: Tensor, second: Tensor | None = None) -> Tensor:
        if self.kind == "current":
            return self.head(x)
        if self.kind == "direct":
            second = self.transformer.predict(x, second)
        if second is None or second.shape != x.shape:
            raise ValueError("paired classifier requires a second embedding with the same shape as x")
        return self.head(torch.cat((x, second), dim=-1))
