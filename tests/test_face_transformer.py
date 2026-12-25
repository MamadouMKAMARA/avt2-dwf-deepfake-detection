"""Unit tests for the Face Transformer Encoder (Phase 5c).

Forward tests use a *small* config: the default (5881 tokens x depth 12) is far
too heavy for CPU, so the default is only checked structurally.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from avt2_dwf.models.face_transformer import FaceTransformer


def _small_encoder() -> FaceTransformer:
    return FaceTransformer(
        image_size=8, patch_size=4, n_frames=3, in_chans=3, embed_dim=16, depth=2, num_heads=4
    )


def test_face_transformer_forward_shape() -> None:
    """Encoding a clip returns (B, embed_dim)."""
    enc = _small_encoder()
    out = enc(torch.randn(2, 3, 3, 8, 8))
    assert out.shape == (2, 16)


def test_face_transformer_default_structure() -> None:
    """Default config wires the documented token counts (no forward — too heavy)."""
    enc = FaceTransformer()
    assert enc.patch_embed.num_patches == 5880
    assert enc.encoder.pos_embed.num_tokens == 5881
    assert enc.encoder.cls_token.shape == (1, 1, 768)
    assert len(enc.encoder.blocks) == 12


def test_face_transformer_extracts_class_token() -> None:
    """Output is the F_class row: with identity blocks + zero pos_embed it is
    independent of the input video and equals LayerNorm(F_class)."""
    enc = _small_encoder()
    with torch.no_grad():
        nn.init.zeros_(enc.encoder.pos_embed.pos_embed)
        for block in enc.encoder.blocks:
            nn.init.zeros_(block.attn.proj.weight)
            nn.init.zeros_(block.attn.proj.bias)
            nn.init.zeros_(block.mlp.fc2.weight)
            nn.init.zeros_(block.mlp.fc2.bias)
    enc.eval()

    out_a = enc(torch.randn(2, 3, 3, 8, 8))
    out_b = enc(torch.randn(2, 3, 3, 8, 8))
    expected = enc.encoder.norm(enc.encoder.cls_token.expand(2, 1, 16))[:, 0]

    assert torch.allclose(out_a, out_b, atol=1e-6)  # independent of input
    assert torch.allclose(out_a, expected, atol=1e-6)  # equals LN(F_class)


def test_face_transformer_is_differentiable() -> None:
    """Gradients reach the class token and the patch projection without NaNs."""
    enc = _small_encoder()
    enc(torch.randn(2, 3, 3, 8, 8)).sum().backward()
    for param in (enc.encoder.cls_token, enc.patch_embed.proj.weight):
        assert param.grad is not None
        assert not torch.isnan(param.grad).any()


def test_face_transformer_validates_input() -> None:
    """A clip with the wrong shape is rejected (via patch_embed)."""
    enc = _small_encoder()
    with pytest.raises(ValueError, match="Expected"):
        enc(torch.randn(2, 5, 3, 8, 8))  # T=5 != n_frames=3
