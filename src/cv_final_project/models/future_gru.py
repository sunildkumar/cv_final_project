"""Joint event and future clip predictions from a shared recurrent state."""

import torch
from torch import nn

from .gru import CausalGRU


class FutureEmbeddingGRU(nn.Module):
    """Wrap a recurrent predictor and predict one embedding per future offset.

    The baseline is used by reference, so joint training updates its primary
    head and recurrent backbone. Pass a separate baseline instance to keep
    independent model weights. The auxiliary head applies dropout after each
    GELU during training. Its width and depth are independent of the recurrent
    backbone.
    """

    def __init__(
        self,
        baseline: CausalGRU,
        num_future_offsets: int,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("num_future_offsets", num_future_offsets),
            ("hidden_dim", hidden_dim),
            ("num_layers", num_layers),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.baseline = baseline
        self.num_future_offsets = num_future_offsets
        layers: list[nn.Module] = []
        in_features = baseline.hidden_dim
        for _ in range(num_layers):
            layers.extend(
                [nn.Linear(in_features, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            )
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, num_future_offsets * baseline.input_dim))
        self.future_head = nn.Sequential(*layers)

    def forward(self, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the baseline prediction and future embeddings [B, K, D]."""
        last_state = self.baseline.encode_history(observed)[:, -1]
        prediction = self.baseline.event_head(last_state).squeeze(-1)
        future_embeddings = self.future_head(last_state).reshape(
            last_state.shape[0], self.num_future_offsets, self.baseline.input_dim
        )
        return prediction, future_embeddings
