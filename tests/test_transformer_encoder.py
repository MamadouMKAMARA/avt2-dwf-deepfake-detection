"""Unit tests for the shared TransformerEncoder body (Phase 6)."""

from __future__ import annotations

import torch
from torch import nn

from avt2_dwf.models.components.transformer_encoder import TransformerEncoder


def _small_encoder() -> TransformerEncoder:
    return TransformerEncoder(num_patches=5, embed_dim=16, depth=2, num_heads=4)


def test_encoder_forward_shape() -> None:
    """Encoding (B, num_patches, D) returns the class row (B, D)."""
    enc = _small_encoder()
    assert enc(torch.randn(2, 5, 16)).shape == (2, 16)


def test_encoder_structure() -> None:
    """The class token adds one position; depth blocks are created."""
    enc = _small_encoder()
    assert enc.pos_embed.num_tokens == 6  # num_patches + 1
    assert enc.cls_token.shape == (1, 1, 16)
    assert len(enc.blocks) == 2


def test_encoder_returns_class_token() -> None:
    """With identity blocks + zero pos_embed, output is input-independent = LN(cls)."""
    enc = _small_encoder()
    with torch.no_grad():
        nn.init.zeros_(enc.pos_embed.pos_embed)
        for block in enc.blocks:
            nn.init.zeros_(block.attn.proj.weight)
            nn.init.zeros_(block.attn.proj.bias)
            nn.init.zeros_(block.mlp.fc2.weight)
            nn.init.zeros_(block.mlp.fc2.bias)
    enc.eval()

    out_a = enc(torch.randn(3, 5, 16))
    out_b = enc(torch.randn(3, 5, 16))
    expected = enc.norm(enc.cls_token.expand(3, 1, 16))[:, 0]

    assert torch.allclose(out_a, out_b, atol=1e-6)
    assert torch.allclose(out_a, expected, atol=1e-6)


def test_encoder_is_differentiable() -> None:
    """Gradients reach the class token without NaNs."""
    enc = _small_encoder()
    enc(torch.randn(2, 5, 16)).sum().backward()
    assert enc.cls_token.grad is not None
    assert not torch.isnan(enc.cls_token.grad).any()
