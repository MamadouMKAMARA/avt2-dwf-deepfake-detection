"""Unit tests for load-time transforms (Phase 3a)."""

from __future__ import annotations

import pytest
import torch

from avt2_dwf.data.transforms import IMAGENET_MEAN, IMAGENET_STD, normalize_audio, normalize_video


def test_normalize_video_shape_dtype_and_value() -> None:
    """uint8 -> float, shape preserved, channel standardisation correct."""
    frames = torch.full((5, 3, 8, 8), 255, dtype=torch.uint8)
    out = normalize_video(frames)
    assert out.shape == (5, 3, 8, 8)
    assert out.dtype == torch.float32
    expected_c0 = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert torch.allclose(out[:, 0], torch.full((5, 8, 8), expected_c0), atol=1e-5)


def test_normalize_video_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="T, 3, H, W"):
        normalize_video(torch.zeros(5, 1, 8, 8, dtype=torch.uint8))


def test_normalize_audio_instance_norm_stats() -> None:
    """Per-coefficient standardisation -> ~zero mean, ~unit std over time."""
    mfcc = torch.randn(40, 300) * 3.0 + 2.0
    out = normalize_audio(mfcc, instance_norm=True)
    assert out.shape == (40, 300)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(40), atol=1e-5)
    assert torch.allclose(out.std(dim=-1), torch.ones(40), atol=1e-2)


def test_normalize_audio_passthrough() -> None:
    """Without instance norm, values are unchanged (just float)."""
    mfcc = torch.randn(40, 300)
    out = normalize_audio(mfcc, instance_norm=False)
    assert torch.allclose(out, mfcc.float())


def test_normalize_audio_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="n_mfcc, time"):
        normalize_audio(torch.zeros(40))
