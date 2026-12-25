"""Unit tests for the Dynamic Weight Fusion module (Phase 7).

Key invariants (paper eq. 7-12, our documented interpretation):
* output V is (B, 2D);
* per-modality weights W_F, W_A are in (0, 2) and sum to 2;
* the layers share weights (param count independent of num_layers).
"""

from __future__ import annotations

import pytest
import torch

from avt2_dwf.models.dwf import DWF


def test_dwf_output_shapes() -> None:
    """forward returns V (B, 2D) and weights (B, 2)."""
    dwf = DWF(embed_dim=16, num_heads=4)
    v, weights = dwf(torch.randn(2, 16), torch.randn(2, 16))
    assert v.shape == (2, 32)
    assert weights.shape == (2, 2)


def test_dwf_weights_partition_to_two() -> None:
    """W_F + W_A == 2 for every sample, each strictly within (0, 2)."""
    dwf = DWF(embed_dim=32, num_heads=8)
    _, weights = dwf(torch.randn(5, 32), torch.randn(5, 32))
    assert torch.allclose(weights.sum(dim=-1), torch.full((5,), 2.0), atol=1e-5)
    assert (weights > 0).all()
    assert (weights < 2).all()


def test_dwf_fusion_uses_weights() -> None:
    """The two halves of V are the weighted modality vectors."""
    dwf = DWF(embed_dim=16, num_heads=4, num_layers=1)
    f, a = torch.randn(3, 16), torch.randn(3, 16)
    v, weights = dwf(f, a)
    # Recompute the post-layer representations to compare against the fusion.
    x = torch.stack([f, a], dim=1)
    h, _ = dwf._layer(x)
    expected = torch.cat([weights[:, 0:1] * h[:, 0], weights[:, 1:2] * h[:, 1]], dim=-1)
    assert torch.allclose(v, expected, atol=1e-6)


def test_dwf_weights_shared_across_layers() -> None:
    """More layers must not add parameters (the 2nd reuses the 1st's weights)."""
    p1 = sum(p.numel() for p in DWF(embed_dim=16, num_heads=4, num_layers=1).parameters())
    p3 = sum(p.numel() for p in DWF(embed_dim=16, num_heads=4, num_layers=3).parameters())
    assert p1 == p3


def test_dwf_rejects_indivisible_heads() -> None:
    """embed_dim must be divisible by num_heads."""
    with pytest.raises(ValueError, match="divisible"):
        DWF(embed_dim=16, num_heads=5)


def test_dwf_validates_input_shape() -> None:
    """Class vectors must be (B, embed_dim)."""
    dwf = DWF(embed_dim=16, num_heads=4)
    with pytest.raises(ValueError, match="Expected"):
        dwf(torch.randn(2, 8), torch.randn(2, 16))


def test_dwf_is_differentiable() -> None:
    """Gradients flow to the projections without NaNs."""
    dwf = DWF(embed_dim=16, num_heads=4)
    v, _ = dwf(torch.randn(2, 16), torch.randn(2, 16))
    v.sum().backward()
    for param in (dwf.q_proj.weight, dwf.out_proj.weight):
        assert param.grad is not None
        assert not torch.isnan(param.grad).any()
