"""Unit tests for the pre-norm Transformer block (Phase 5)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from avt2_dwf.models.components.transformer_block import TransformerBlock


def test_block_preserves_shape() -> None:
    """The block maps (B, N, D) -> (B, N, D)."""
    block = TransformerBlock(dim=16, num_heads=4)
    assert block(torch.randn(2, 7, 16)).shape == (2, 7, 16)


def test_block_is_pure_residual_when_sublayers_zeroed() -> None:
    """Zeroing the last layer of each sublayer leaves only the residual path.

    With attn.proj and mlp.fc2 zeroed, both sublayers output zeros, so the block
    must reduce to the identity: out == x. This verifies the residual wiring.
    """
    block = TransformerBlock(dim=16, num_heads=4)  # dropout defaults to 0
    with torch.no_grad():
        nn.init.zeros_(block.attn.proj.weight)
        nn.init.zeros_(block.attn.proj.bias)
        nn.init.zeros_(block.mlp.fc2.weight)
        nn.init.zeros_(block.mlp.fc2.bias)

    x = torch.randn(2, 7, 16)
    assert torch.allclose(block(x), x, atol=1e-6)


def test_block_rejects_indivisible_heads() -> None:
    """Head divisibility is enforced via the attention submodule."""
    with pytest.raises(ValueError, match="divisible"):
        TransformerBlock(dim=16, num_heads=5)


def test_block_is_differentiable() -> None:
    """Gradients flow to attention, FFN and norm parameters without NaNs."""
    block = TransformerBlock(dim=16, num_heads=4)
    block(torch.randn(2, 7, 16)).sum().backward()
    for param in (block.attn.qkv.weight, block.mlp.fc1.weight, block.norm1.weight):
        assert param.grad is not None
        assert not torch.isnan(param.grad).any()
