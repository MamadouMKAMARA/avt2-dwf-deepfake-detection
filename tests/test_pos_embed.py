"""Unit tests for learned position embeddings (Phase 5)."""

from __future__ import annotations

import pytest
import torch

from avt2_dwf.models.components.pos_embed import PositionEmbedding


def test_pos_embed_parameter_shape() -> None:
    """The learned parameter has shape (1, num_tokens, dim)."""
    pe = PositionEmbedding(num_tokens=5, dim=16)
    assert pe.pos_embed.shape == (1, 5, 16)


def test_pos_embed_adds_parameter() -> None:
    """forward adds E_p, broadcast over the batch.

    Uses a zero input so the result equals E_p exactly (avoids the float32
    cancellation of computing ``(x + E_p) - x``).
    """
    pe = PositionEmbedding(num_tokens=5, dim=16)
    out = pe(torch.zeros(3, 5, 16))
    assert out.shape == (3, 5, 16)
    assert torch.allclose(out, pe.pos_embed.expand(3, 5, 16))


def test_pos_embed_rejects_wrong_shape() -> None:
    """A sequence of the wrong length or dim is rejected."""
    pe = PositionEmbedding(num_tokens=5, dim=16)
    with pytest.raises(ValueError, match="Expected"):
        pe(torch.randn(3, 6, 16))


def test_pos_embed_is_differentiable() -> None:
    """Gradients flow to the position parameter without NaNs."""
    pe = PositionEmbedding(num_tokens=5, dim=16)
    pe(torch.randn(3, 5, 16)).sum().backward()
    assert pe.pos_embed.grad is not None
    assert not torch.isnan(pe.pos_embed.grad).any()
