"""Classification head: fused vector -> class logits.

A small MLP ``2D -> hidden -> num_classes``. It outputs raw logits; the softmax
is applied by the loss (cross-entropy) during training.
"""

from __future__ import annotations

import torch
from torch import nn


class Classifier(nn.Module):
    """MLP head mapping the fused DWF vector to class logits.

    Args:
        in_dim: Input dimension (``2 * embed_dim`` for the DWF output).
        hidden_dim: Hidden dimension of the MLP.
        num_classes: Number of output classes (2 for Fake/Real).
        dropout: Dropout applied after the hidden activation.
    """

    def __init__(
        self,
        in_dim: int,
        *,
        hidden_dim: int,
        num_classes: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, in_dim)`` to class logits ``(B, num_classes)``."""
        if x.ndim != 2 or x.shape[-1] != self.in_dim:
            raise ValueError(f"Expected a (B, {self.in_dim}) tensor, got {tuple(x.shape)}.")
        return self.net(x)
