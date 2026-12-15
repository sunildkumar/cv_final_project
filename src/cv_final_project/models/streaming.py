"""Causal forecasting over successive pooled clip embeddings."""

import torch
from torch import Tensor, nn


class _MemoryTransformer(nn.Module):
    """Attend within a single step, passing only updated memory slots forward."""

    def __init__(self, input_dim, hidden_dim, depth, memory_tokens, num_heads, dropout):
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden_dim)
        self.initial_memory = nn.Parameter(torch.empty(memory_tokens, hidden_dim))
        nn.init.normal_(self.initial_memory, std=0.02)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                hidden_dim, num_heads, dim_feedforward=4 * hidden_dim,
                dropout=dropout, activation="gelu", batch_first=True,
            )
            for _ in range(depth)
        ])

    def forward(self, clips: Tensor, state: Tensor | None) -> tuple[Tensor, Tensor]:
        observations = self.projection(clips)
        if state is None:
            state = self.initial_memory.expand(clips.size(0), -1, -1)
        outputs = []
        for observation in observations.unbind(dim=1):
            tokens = torch.cat((state, observation.unsqueeze(1)), dim=1)
            updated = self.blocks(tokens)
            state = updated[:, :-1]
            outputs.append(updated[:, -1])
        return torch.stack(outputs, dim=1), state


class StreamingForecaster(nn.Module):
    """Predict at every clip boundary with explicit caller-owned rollout state.

    Pass None at each episode start. State is batch-first [B, slots, hidden_dim].
    Slots are recurrent layers for RNN/GRU or learned memory tokens for the
    Transformer. The MLP has no state. State retains its computation graph so
    callers can backpropagate through time or detach at truncation boundaries.
    For padded batches, right-pad and mask losses. Only carry returned state
    onward for rows whose last step was real.
    """

    def __init__(
        self,
        backbone: str,
        input_dim: int = 1024,
        hidden_dim: int = 256,
        depth: int = 1,
        memory_tokens: int = 4,
        num_heads: int = 4,
        dropout: float = 0.0,
        num_future_offsets: int = 0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("input_dim", input_dim), ("hidden_dim", hidden_dim), ("depth", depth),
            ("memory_tokens", memory_tokens), ("num_heads", num_heads),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(num_future_offsets) is not int or num_future_offsets < 0:
            raise ValueError("num_future_offsets must be a nonnegative integer")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_future_offsets = num_future_offsets
        self.state_slots = 0
        if backbone == "mlp":
            layers = []
            for index in range(depth):
                width = input_dim if index == 0 else hidden_dim
                layers.extend([nn.Linear(width, hidden_dim), nn.GELU(), nn.Dropout(dropout)])
            self.backbone = nn.Sequential(*layers)
        elif backbone in ("rnn", "gru"):
            self.state_slots = depth
            recurrent = nn.RNN if backbone == "rnn" else nn.GRU
            self.backbone = recurrent(
                input_dim, hidden_dim, num_layers=depth, batch_first=True,
                dropout=dropout if depth > 1 else 0.0,
            )
        elif backbone == "transformer":
            if hidden_dim % num_heads:
                raise ValueError("hidden_dim must be divisible by num_heads")
            self.state_slots = memory_tokens
            self.backbone = _MemoryTransformer(
                input_dim, hidden_dim, depth, memory_tokens, num_heads, dropout
            )
        else:
            raise ValueError("backbone must be mlp, rnn, gru, or transformer")

        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.future_head = None
        if num_future_offsets:
            self.future_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_future_offsets * input_dim),
            )

    def forward(
        self, x: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Accept [B,D] or [B,T,D]. Return logits, absolute forecasts and state.

        Logits retain the input's batch and optional time axes. Forecasts append
        [num_future_offsets,D] to those axes and are None when disabled.
        """
        if x.ndim not in (2, 3) or x.size(-1) != self.input_dim or x.numel() == 0:
            raise ValueError(f"expected nonempty [B,D] or [B,T,D] with D={self.input_dim}")
        clips = x.unsqueeze(1) if x.ndim == 2 else x
        expected = (clips.size(0), self.state_slots, self.hidden_dim)
        if state is not None and (not self.state_slots or state.shape != expected):
            raise ValueError(f"expected state None or {expected}" if self.state_slots
                             else "MLP requires state=None")

        if isinstance(self.backbone, (nn.RNN, nn.GRU)):
            initial = None if state is None else state.transpose(0, 1).contiguous()
            features, final = self.backbone(clips, initial)
            state = final.transpose(0, 1).contiguous()
        elif isinstance(self.backbone, _MemoryTransformer):
            features, state = self.backbone(clips, state)
        else:
            features = self.backbone(clips)

        if x.ndim == 2:
            features = features[:, 0]
        logits = self.classifier(features).squeeze(-1)
        future = None
        if self.future_head is not None:
            delta = self.future_head(features).unflatten(-1, (self.num_future_offsets, self.input_dim))
            future = x.unsqueeze(-2) + delta
        return logits, future, state
