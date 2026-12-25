"""Position-wise feed-forward network (FFN) — the ViT MLP block.

``Linear -> activation -> dropout -> Linear -> dropout``. Used inside each
Transformer block after the attention sublayer.
"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Two-layer feed-forward network with a non-linearity in between.

    Args:
        in_features: Input dimension.
        hidden_features: Hidden dimension. Defaults to ``in_features``
            (typically set to ``int(dim * mlp_ratio)`` by the caller).
        out_features: Output dimension. Defaults to ``in_features``.
        dropout: Dropout probability applied after the activation and after the
            second linear layer.
        activation: Activation module class (default :class:`torch.nn.GELU`).
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        *,
        dropout: float = 0.0,
        activation: type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        hidden = hidden_features or in_features
        out = out_features or in_features

        self.fc1 = nn.Linear(in_features, hidden)
        self.act = activation()
        self.fc2 = nn.Linear(hidden, out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the FFN; preserves all dimensions except the last."""
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))
