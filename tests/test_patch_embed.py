"""Unit tests for n-frame-wise tokenisation (Phase 4).

Covers both the output shapes and — crucially — the chronological ordering of
the stacked frames (paper eq. 1): frame ``t`` must land at rows
``[t*H : (t+1)*H]`` of the stacked image.
"""

from __future__ import annotations

import pytest
import torch

from avt2_dwf.models.components.patch_embed import (
    NFrameWisePatchEmbed,
    PatchEmbed2D,
    stack_frames,
)


def test_stack_frames_preserves_chronological_order() -> None:
    """Each frame is filled with its index; stacked rows must match that order."""
    b, t, c, h, w = 2, 4, 1, 5, 3
    frames = torch.empty(b, t, c, h, w)
    for i in range(t):
        frames[:, i] = float(i)

    stacked = stack_frames(frames)
    assert stacked.shape == (b, c, t * h, w)
    for i in range(t):
        assert torch.all(stacked[:, :, i * h : (i + 1) * h, :] == float(i))


def test_stack_frames_shape() -> None:
    """Stacking merges (T, H) into a single T*H height dimension."""
    stacked = stack_frames(torch.randn(2, 5, 3, 8, 6))
    assert stacked.shape == (2, 3, 40, 6)


def test_patch_embed_output_shape() -> None:
    """forward returns (B, num_patches, embed_dim)."""
    pe = NFrameWisePatchEmbed(image_size=8, patch_size=4, n_frames=3, in_chans=3, embed_dim=16)
    out = pe(torch.randn(2, 3, 3, 8, 8))
    # grid = (3*8/4, 8/4) = (6, 2) -> 12 patches
    assert pe.num_patches == 12
    assert pe.grid_size == (6, 2)
    assert out.shape == (2, 12, 16)


def test_patch_embed_default_token_count() -> None:
    """Default config: T=30, 224px, patch 16 -> 5880 tokens (420*14)."""
    pe = NFrameWisePatchEmbed()
    assert pe.grid_size == (420, 14)
    assert pe.num_patches == 5880
    assert pe.patches_per_frame == 196


def test_patch_embed_rejects_indivisible_patch() -> None:
    """A patch size that does not divide the image is rejected at construction."""
    with pytest.raises(ValueError, match="must divide"):
        NFrameWisePatchEmbed(image_size=10, patch_size=4, n_frames=3)


def test_patch_embed_validates_input_shape() -> None:
    """A clip with the wrong T/C/H/W is rejected."""
    pe = NFrameWisePatchEmbed(image_size=8, patch_size=4, n_frames=3, in_chans=3, embed_dim=16)
    with pytest.raises(ValueError, match="Expected"):
        pe(torch.randn(2, 5, 3, 8, 8))  # T=5 != n_frames=3


def test_patch_embed_is_differentiable() -> None:
    """Gradients flow back to the projection weights without NaNs."""
    pe = NFrameWisePatchEmbed(image_size=8, patch_size=4, n_frames=3, in_chans=3, embed_dim=16)
    out = pe(torch.randn(2, 3, 3, 8, 8))
    out.sum().backward()
    assert pe.proj.weight.grad is not None
    assert not torch.isnan(pe.proj.weight.grad).any()


def test_patch_embed_2d_output_shape() -> None:
    """PatchEmbed2D tokenises (B, C, H, W) into (B, num_patches, D)."""
    pe = PatchEmbed2D(input_size=(40, 300), patch_size=(10, 20), in_chans=1, embed_dim=16)
    out = pe(torch.randn(2, 1, 40, 300))
    # grid = (40/10, 300/20) = (4, 15) -> 60 patches
    assert pe.grid_size == (4, 15)
    assert pe.num_patches == 60
    assert out.shape == (2, 60, 16)


def test_patch_embed_2d_rejects_indivisible_patch() -> None:
    """A patch that does not divide the input is rejected (300 % 16 != 0)."""
    with pytest.raises(ValueError, match="must divide"):
        PatchEmbed2D(input_size=(40, 300), patch_size=(10, 16))


def test_patch_embed_2d_validates_input_shape() -> None:
    """A feature map with the wrong channels/size is rejected."""
    pe = PatchEmbed2D(input_size=(40, 300), patch_size=(10, 20), in_chans=1, embed_dim=16)
    with pytest.raises(ValueError, match="Expected"):
        pe(torch.randn(2, 1, 40, 280))
