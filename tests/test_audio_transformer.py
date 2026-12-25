"""Unit tests for the Audio Transformer Encoder (Phase 6)."""

from __future__ import annotations

import pytest
import torch

from avt2_dwf.models.audio_transformer import AudioTransformer


def test_audio_transformer_forward_shape_small() -> None:
    """A small config encodes an MFCC into (B, embed_dim)."""
    enc = AudioTransformer(
        n_mfcc=40, time_steps=300, patch_size=(10, 20), embed_dim=16, depth=2, num_heads=4
    )
    out = enc(torch.randn(2, 40, 300))
    assert out.shape == (2, 16)


def test_audio_transformer_default_config_forward() -> None:
    """The default config (60 patches) runs end-to-end -> (B, 768)."""
    enc = AudioTransformer()
    assert enc.patch_embed.num_patches == 60
    assert enc.encoder.pos_embed.num_tokens == 61
    assert len(enc.encoder.blocks) == 6
    out = enc(torch.randn(2, 40, 300))
    assert out.shape == (2, 768)


def test_audio_transformer_rejects_bad_patch() -> None:
    """A patch that does not divide (n_mfcc, time_steps) is rejected."""
    with pytest.raises(ValueError, match="must divide"):
        AudioTransformer(n_mfcc=40, time_steps=300, patch_size=(10, 16))


def test_audio_transformer_validates_input() -> None:
    """An MFCC with the wrong shape is rejected."""
    enc = AudioTransformer(
        n_mfcc=40, time_steps=300, patch_size=(10, 20), embed_dim=16, depth=2, num_heads=4
    )
    with pytest.raises(ValueError, match="Expected"):
        enc(torch.randn(2, 40, 280))


def test_audio_transformer_is_differentiable() -> None:
    """Gradients reach the class token and patch projection without NaNs."""
    enc = AudioTransformer(
        n_mfcc=40, time_steps=300, patch_size=(10, 20), embed_dim=16, depth=2, num_heads=4
    )
    enc(torch.randn(2, 40, 300)).sum().backward()
    for param in (enc.encoder.cls_token, enc.patch_embed.proj.weight):
        assert param.grad is not None
        assert not torch.isnan(param.grad).any()
