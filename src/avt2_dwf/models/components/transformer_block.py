"""Pre-norm Transformer block (paper equation 2, plus the practical FFN).

```
x = x + MSA(LN(x))
x = x + MLP(LN(x))
```

The paper's eq. (2) writes only the attention sublayer; the FFN sublayer is
present in practice (as in ViT): an assumed deviation from the paper.
"""

from __future__ import annotations

import torch
from torch import nn

from avt2_dwf.models.components.attention import MultiHeadSelfAttention
from avt2_dwf.models.components.mlp import MLP


class TransformerBlock(nn.Module):
    """One pre-norm Transformer encoder block (MSA + FFN, both residual).

    Args:
        dim: Token / embedding dimension ``D``.
        num_heads: Number of attention heads.
        mlp_ratio: Hidden dimension of the FFN as a multiple of ``dim``.
        qkv_bias: Whether the attention QKV projection has a bias.
        dropout: Dropout for the FFN and the attention output projection.
        attn_dropout: Dropout applied to the attention weights.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(
            dim, num_heads, qkv_bias=qkv_bias, attn_dropout=attn_dropout, proj_dropout=dropout
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, hidden_features=int(dim * mlp_ratio), dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block to ``x`` of shape ``(B, N, D)`` -> ``(B, N, D)``."""
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))
