"""Multi-head self-attention (MSA) — paper equations (2)/(4).

The intra-modal attention used inside the Transformer encoders: queries, keys
and values all come from the **same** sequence. Standard ViT attention, but
computed with ``torch.nn.functional.scaled_dot_product_attention`` (SDPA): a
memory-efficient kernel that **does not materialise the N×N attention matrix**,
so the n-frame-wise sequence (up to ~5880 tokens) fits in GPU memory. The maths
are identical to the explicit version (softmax(QKᵀ/√d_h)·V
for reference).

The inter-modal cross-attention (MHCA) of the DWF module has a different contract
and is implemented with the DWF (Phase 7).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class MultiHeadSelfAttention(nn.Module):
    """Standard multi-head self-attention over a token sequence (SDPA backend).

    Args:
        dim: Token / embedding dimension ``D``.
        num_heads: Number of attention heads ``N_h`` (must divide ``dim``).
        qkv_bias: Whether the QKV projection has a bias term.
        attn_dropout: Dropout probability on the attention weights (training only).
        proj_dropout: Dropout applied to the output projection.

    Raises:
        ValueError: If ``dim`` is not divisible by ``num_heads``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_dropout = attn_dropout  # applied inside SDPA, training only

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention to ``x`` of shape ``(B, N, D)`` -> ``(B, N, D)``."""
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"Expected a (B, N, {self.dim}) tensor, got {tuple(x.shape)}.")
        b, n, _ = x.shape

        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, N_h, N, d_h)

        # SDPA scales by 1/sqrt(d_h) and applies dropout internally (training only).
        dropout_p = self.attn_dropout if self.training else 0.0
        out = scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)  # (B, N_h, N, d_h)

        out = out.transpose(1, 2).reshape(b, n, self.dim)  # (B, N, D)
        return self.proj_drop(self.proj(out))
