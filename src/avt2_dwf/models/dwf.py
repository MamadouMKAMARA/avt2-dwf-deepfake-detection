"""Dynamic Weight Fusion (DWF) — paper section II.C, equations 7-12.

Fuses the two class vectors ``F_class`` and ``A_class`` into a single vector
``V`` of dimension ``2D``, weighting each modality by a *dynamic* per-sample
confidence ``W_F`` / ``W_A`` learned from cross-modal attention.

Mental model: treat ``[F_class, A_class]`` as a 2-token sequence and run
self-attention over it ``num_layers`` times (shared weights — the paper's "the
2nd layer reuses the 1st's weights"), with residual + LayerNorm (eq. 10-11).
From the per-head 2x2 attention score matrix ``S[query, key]``:

* softmax over **keys** updates the representations (standard attention);
* softmax over the **query** modality gives the dynamic weights (eq. 7-9):
  ``W_F = beta_ff + beta_fa``, ``W_A = beta_aa + beta_af`` (averaged over heads),
  so ``W_F + W_A == 2`` per sample.

Fusion (eq. 12): ``V = concat(W_F * F_class, W_A * A_class)``.

IMPORTANT — formulation is **to confirm**:
* The paper's eq. (9) normalises over keys, which makes ``W_F = W_A = 1``
  (trivial) — clearly a typo. We normalise over the query modality (MEAformer
  style) so the weights are meaningful.
* The reference implementation's DWF is **unreleased** (its ``models/dwf.py`` is
  a ``# coming soon`` stub), so the exact mechanism cannot be matched. Its
  ``DwfFusion`` was configured with ``hidden_size=1024, heads=16,
  intermediate_size=400`` (an internal FFN we do not add, since eq. 10-11 omit it).
"""

from __future__ import annotations

import torch
from torch import nn


class DWF(nn.Module):
    """Dynamic Weight Fusion of two modality class vectors.

    Args:
        embed_dim: Dimension ``D`` of each class vector (must divide by heads).
        num_heads: Number of cross-attention heads.
        num_layers: Number of attention layers (weights are shared across them).
        dropout: Dropout on the attention output projection.

    Raises:
        ValueError: If ``embed_dim`` is not divisible by ``num_heads``.
    """

    def __init__(
        self,
        *,
        embed_dim: int,
        num_heads: int,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5

        # Shared across both modalities and reused across layers.
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def _to_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 2, D) -> (B, num_heads, 2, head_dim)."""
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def _layer(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One shared cross-attention layer over the 2-token sequence ``x``.

        Returns the updated ``(B, 2, D)`` sequence and the per-modality weights
        ``(B, 2)`` (column ``0`` = ``W_F``, column ``1`` = ``W_A``).
        """
        b = x.shape[0]
        q, k, v = self._to_heads(self.q_proj(x)), self._to_heads(self.k_proj(x)), self._to_heads(self.v_proj(x))
        scores = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, 2, 2) = [query, key]

        # Representation update: attention over keys.
        attn = scores.softmax(dim=-1)
        ctx = (attn @ v).transpose(1, 2).reshape(b, 2, self.embed_dim)
        h = self.norm(self.dropout(self.out_proj(ctx)) + x)

        # Dynamic weights: softmax over the query modality (eq. 7-9, interp. B).
        wcol = scores.softmax(dim=-2)  # (B, H, 2, 2), normalised over query dim
        weights = wcol.sum(dim=-1).mean(dim=1)  # sum over keys, mean over heads -> (B, 2)
        return h, weights

    def forward(
        self, f_class: torch.Tensor, a_class: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse ``F_class`` and ``A_class`` (each ``(B, D)``).

        Returns:
            ``(V, weights)`` where ``V`` is ``(B, 2D)`` and ``weights`` is
            ``(B, 2)`` with column 0 = ``W_F`` and column 1 = ``W_A``
            (``weights.sum(-1) == 2``).
        """
        for name, t in (("f_class", f_class), ("a_class", a_class)):
            if t.ndim != 2 or t.shape[-1] != self.embed_dim:
                raise ValueError(
                    f"Expected {name} of shape (B, {self.embed_dim}), got {tuple(t.shape)}."
                )

        x = torch.stack([f_class, a_class], dim=1)  # (B, 2, D)
        weights = x.new_zeros(x.shape[0], 2)
        for _ in range(self.num_layers):
            x, weights = self._layer(x)

        w_f, w_a = weights[:, 0:1], weights[:, 1:2]  # (B, 1) each
        fused = torch.cat([w_f * x[:, 0], w_a * x[:, 1]], dim=-1)  # (B, 2D)
        return fused, weights
