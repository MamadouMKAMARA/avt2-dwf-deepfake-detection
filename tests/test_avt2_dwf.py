"""End-to-end tests for the full AVT2-DWF model (Phase 8, milestone M2).

Forward tests use small components (the default config has 5881 visual tokens x
depth 12 — too heavy for CPU); the default config is only checked structurally.
"""

from __future__ import annotations

import torch
from omegaconf import OmegaConf

from avt2_dwf.models.audio_transformer import AudioTransformer
from avt2_dwf.models.avt2_dwf import AVT2DWF
from avt2_dwf.models.classifier import Classifier
from avt2_dwf.models.dwf import DWF
from avt2_dwf.models.face_transformer import FaceTransformer
from avt2_dwf.utils import CONFIGS_ROOT


def _small_model(embed_dim: int = 16, num_classes: int = 2) -> AVT2DWF:
    face = FaceTransformer(
        image_size=8, patch_size=4, n_frames=3, embed_dim=embed_dim, depth=2, num_heads=4
    )
    audio = AudioTransformer(
        n_mfcc=40, time_steps=300, patch_size=(10, 20), embed_dim=embed_dim, depth=2, num_heads=4
    )
    dwf = DWF(embed_dim=embed_dim, num_heads=4, num_layers=2)
    classifier = Classifier(in_dim=2 * embed_dim, hidden_dim=32, num_classes=num_classes)
    return AVT2DWF(face, audio, dwf, classifier)


def _inputs(batch: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.randn(batch, 3, 3, 8, 8), torch.randn(batch, 40, 300)


def test_forward_returns_logits() -> None:
    """model(video, audio).shape == (B, num_classes) — milestone M2 criterion."""
    model = _small_model()
    video, audio = _inputs()
    logits = model(video, audio)
    assert logits.shape == (2, 2)


def test_forward_backward_no_nan() -> None:
    """A full backward produces finite gradients (M2 criterion)."""
    model = _small_model()
    video, audio = _inputs()
    loss = model(video, audio).sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads  # at least some parameters received gradients
    assert all(not torch.isnan(g).any() for g in grads)


def test_forward_return_weights() -> None:
    """return_weights yields the DWF weights (B, 2) summing to 2."""
    model = _small_model()
    video, audio = _inputs()
    logits, weights = model(video, audio, return_weights=True)
    assert logits.shape == (2, 2)
    assert weights.shape == (2, 2)
    assert torch.allclose(weights.sum(dim=-1), torch.full((2,), 2.0), atol=1e-5)


def test_from_config_small_forward() -> None:
    """from_config wires a working model from a (small) Hydra-style config."""
    cfg = OmegaConf.create(
        {
            "num_classes": 2,
            "embed_dim": 16,
            "face_transformer": {
                "image_size": 8, "patch_size": 4, "n_frames": 3, "depth": 2,
                "num_heads": 4, "mlp_ratio": 2.0, "qkv_bias": True,
                "dropout": 0.0, "attn_dropout": 0.0,
            },
            "audio_transformer": {
                "n_mfcc": 40, "time_steps": 300, "patch_size": [10, 20], "depth": 2,
                "num_heads": 4, "mlp_ratio": 2.0, "qkv_bias": True,
                "dropout": 0.0, "attn_dropout": 0.0,
            },
            "dwf": {"num_layers": 2, "num_heads": 4, "dropout": 0.0},
            "classifier": {"hidden_dim": 32, "dropout": 0.0},
        }
    )
    model = AVT2DWF.from_config(cfg)
    video, audio = _inputs()
    assert model(video, audio).shape == (2, 2)


def test_from_config_default_structure() -> None:
    """The real default config builds a consistent model (no forward — too heavy)."""
    cfg = OmegaConf.load(CONFIGS_ROOT / "model" / "avt2_dwf.yaml")
    model = AVT2DWF.from_config(cfg)
    assert model.face_encoder.embed_dim == 768
    assert model.audio_encoder.embed_dim == 768
    assert model.dwf.embed_dim == 768
    assert model.classifier.in_dim == 1536  # 2 * embed_dim
    assert model.classifier.num_classes == 2
    assert model.face_encoder.patch_embed.num_patches == 5880
    assert model.audio_encoder.patch_embed.num_patches == 60
