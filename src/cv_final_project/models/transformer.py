"""Causal attention over observed video clip embeddings."""

import torch
from torch import nn


class CausalTransformer(nn.Module):
    """Predict from the final encoded state of each observed window.

    Inputs are dense clip histories ordered from earliest to latest. Learned
    positions start at zero in each window. Histories longer than ``max_history``
    must be shortened by the caller before encoding. The default output is one
    raw event logit. Set ``output_dim=2`` for raw XY coordinates.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        feedforward_dim: int = 256,
        dropout: float = 0.1,
        max_history: int = 64,
        *,
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        for name, value in (
            ("input_dim", input_dim),
            ("hidden_dim", hidden_dim),
            ("num_layers", num_layers),
            ("num_heads", num_heads),
            ("feedforward_dim", feedforward_dim),
            ("max_history", max_history),
            ("output_dim", output_dim),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.input_dim = input_dim
        self.max_history = max_history
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position_embedding = nn.Embedding(max_history, hidden_dim)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=feedforward_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.event_head = nn.Linear(hidden_dim, output_dim)

    def encode_history(self, observed: torch.Tensor) -> torch.Tensor:
        """Return one causal state per observed clip, shaped [batch, clips, hidden]."""
        if observed.ndim != 3 or observed.shape[-1] != self.input_dim:
            raise ValueError(
                f"observed must have shape [batch, clips, {self.input_dim}]"
            )
        num_clips = observed.shape[1]
        if num_clips == 0:
            raise ValueError("observed must contain at least one clip")
        if num_clips > self.max_history:
            raise ValueError(f"observed exceeds max_history ({self.max_history})")

        positions = torch.arange(num_clips, device=observed.device)
        projected = self.input_projection(observed)
        states = projected + self.position_embedding(positions).to(projected.dtype)
        # A True entry prevents a query from attending to a later clip.
        future_mask = positions.unsqueeze(0) > positions.unsqueeze(1)
        for layer in self.layers:
            states = layer(states, src_mask=future_mask)
        return self.output_norm(states)

    def forward(self, observed: torch.Tensor) -> torch.Tensor:
        """Map [B, S, D] embeddings to [B] logits or [B, output_dim] values."""
        last_state = self.encode_history(observed)[:, -1]
        return self.event_head(last_state).squeeze(-1)
