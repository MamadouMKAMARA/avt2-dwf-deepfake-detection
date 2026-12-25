"""Learned position embeddings ``E_p`` (paper equation 1).

A single learned parameter of shape ``(1, num_tokens, D)`` added to the token
sequence. ``num_tokens`` is ``N_patches + 1`` once the class token has been
prepended; this module stays agnostic — the encoder owns the ``+1``.

The audio and video encoders each have their *own* ``E_p``.
"""

from __future__ import annotations

import torch
from torch import nn


class PositionEmbedding(nn.Module):
    """Additive learned position embedding for a fixed-length token sequence.

    Args:
        num_tokens: Sequence length the embedding is defined for (e.g.
            ``N_patches + 1``).
        dim: Token / embedding dimension ``D``.
        std: Std of the truncated-normal initialisation (ViT uses ``0.02``).
    """

    def __init__(self, num_tokens: int, dim: int, *, std: float = 0.02) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.dim = dim
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the position embedding to ``x`` of shape ``(B, num_tokens, D)``."""
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.num_tokens, self.dim):
            raise ValueError(
                f"Expected a (B, {self.num_tokens}, {self.dim}) tensor, got {tuple(x.shape)}."
            )
        return x + self.pos_embed
