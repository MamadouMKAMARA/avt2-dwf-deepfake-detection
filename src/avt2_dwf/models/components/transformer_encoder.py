"""Shared ViT-style encoder body used by both modality encoders.

Given a sequence of patch tokens ``(B, N, D)``, it prepends a learned class
token, adds position embeddings, runs ``depth`` Transformer blocks and a final
LayerNorm, then returns the class-token row ``(B, D)``.

This is the part common to the face and audio encoders (paper eq. 1-2 / 3-4);
each encoder pairs it with its own patch embedding and owns its class token here
(``F_class`` / ``A_class``).
"""

from __future__ import annotations

import torch
from torch import nn

from avt2_dwf.models.components.pos_embed import PositionEmbedding
from avt2_dwf.models.components.transformer_block import TransformerBlock


class TransformerEncoder(nn.Module):
    """Class-token + position-embedding + Transformer blocks over a token sequence.

    Args:
        num_patches: Number of patch tokens (the class token adds one).
        embed_dim: Token dimension ``D``.
        depth: Number of Transformer blocks.
        num_heads: Attention heads per block.
        mlp_ratio: FFN hidden-dim multiplier.
        qkv_bias: Whether attention QKV has a bias.
        dropout: Dropout for FFN, attention projection and post-position-embed.
        attn_dropout: Dropout on attention weights.
    """

    def __init__(
        self,
        *,
        num_patches: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = PositionEmbedding(num_patches + 1, embed_dim)
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embed_dim,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Encode patch tokens ``(B, N, D)`` into the class-token row ``(B, D)``."""
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)  # (B, 1, D)
        x = torch.cat([cls, tokens], dim=1)  # (B, N+1, D)
        x = self.pos_drop(self.pos_embed(x))
        x = self.blocks(x)
        x = self.norm(x)
        return x[:, 0]  # class-token row -> (B, D)
