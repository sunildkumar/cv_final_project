"""Sparse-event prediction from a single cached clip embedding."""

from torch import Tensor, nn


class CurrentClipMLP(nn.Module):
    """Predict from the latest observed clip in each window.

    ``num_layers`` counts the hidden layers. The default input width matches the
    frozen V-JEPA 2 ViT-L encoder. This head consumes pooled embeddings and
    leaves clip encoding and horizon selection to the caller. The default
    output is one raw event logit. Set ``output_dim=2`` for raw XY coordinates.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.1,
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
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be between 0 and 1")

        self.input_dim = input_dim
        layers = [nn.LayerNorm(input_dim)]
        for layer in range(num_layers):
            width = input_dim if layer == 0 else hidden_dim
            layers.extend((nn.Linear(width, hidden_dim), nn.GELU(), nn.Dropout(dropout)))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.head = nn.Sequential(*layers)

    def forward(self, observed: Tensor) -> Tensor:
        """Map [B, S, D] embeddings to [B] logits or [B, output_dim] values."""
        if observed.ndim != 3 or observed.shape[1] < 1:
            raise ValueError("observed must have shape [B, S, D] with at least one clip")
        if observed.shape[2] != self.input_dim:
            raise ValueError(f"observed feature width must match input_dim={self.input_dim}")
        return self.head(observed[:, -1]).squeeze(-1)
