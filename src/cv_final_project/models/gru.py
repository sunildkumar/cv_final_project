"""Causal event prediction from a history of observed clip embeddings."""

import torch
from torch import nn


class CausalGRU(nn.Module):
    """Predict from the last recurrent state in each observed window.

    Each window starts with zero recurrent state. Dropout is applied between GRU
    layers during training and has no effect with one recurrent layer.
    The default output is one raw event logit. Set ``output_dim=2`` for raw XY
    coordinates.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
        *,
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        for name, value in (
            ("input_dim", input_dim),
            ("hidden_dim", hidden_dim),
            ("num_layers", num_layers),
            ("output_dim", output_dim),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.event_head = nn.Linear(hidden_dim, output_dim)

    def encode_history(self, observed: torch.Tensor) -> torch.Tensor:
        """Map [batch, clips, input_dim] to [batch, clips, hidden_dim]."""
        if observed.ndim != 3 or observed.shape[-1] != self.input_dim:
            raise ValueError(
                f"observed must have shape [batch, clips, {self.input_dim}]"
            )
        if observed.shape[1] == 0:
            raise ValueError("observed must contain at least one clip")
        states, _ = self.gru(observed)
        return states

    def forward(self, observed: torch.Tensor) -> torch.Tensor:
        """Map [B, S, D] embeddings to [B] logits or [B, output_dim] values."""
        last_state = self.encode_history(observed)[:, -1]
        return self.event_head(last_state).squeeze(-1)
