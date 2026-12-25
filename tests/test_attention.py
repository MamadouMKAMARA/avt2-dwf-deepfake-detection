"""Unit tests for MultiHeadSelfAttention (Phase 5)."""

from __future__ import annotations

import pytest
import torch

from avt2_dwf.models.components.attention import MultiHeadSelfAttention


def test_msa_preserves_shape() -> None:
    """Self-attention maps (B, N, D) -> (B, N, D)."""
    msa = MultiHeadSelfAttention(dim=16, num_heads=4)
    out = msa(torch.randn(2, 7, 16))
    assert out.shape == (2, 7, 16)


def test_msa_single_head() -> None:
    """num_heads=1 is valid (head_dim == dim)."""
    msa = MultiHeadSelfAttention(dim=12, num_heads=1)
    assert msa.head_dim == 12
    assert msa(torch.randn(1, 5, 12)).shape == (1, 5, 12)


def test_msa_rejects_indivisible_heads() -> None:
    """dim must be divisible by num_heads."""
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadSelfAttention(dim=16, num_heads=3)


def test_msa_rejects_wrong_input_dim() -> None:
    """A mismatched last dimension is rejected."""
    msa = MultiHeadSelfAttention(dim=16, num_heads=4)
    with pytest.raises(ValueError, match="Expected"):
        msa(torch.randn(2, 7, 8))


def test_msa_is_differentiable() -> None:
    """Gradients flow to the QKV projection without NaNs."""
    msa = MultiHeadSelfAttention(dim=16, num_heads=4)
    msa(torch.randn(2, 7, 16)).sum().backward()
    assert msa.qkv.weight.grad is not None
    assert not torch.isnan(msa.qkv.weight.grad).any()
