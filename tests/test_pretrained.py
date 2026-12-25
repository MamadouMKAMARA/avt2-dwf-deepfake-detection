"""Tests for ImageNet ViT-B/16 -> FaceTransformer weight transfer (Option B, brick 1).

No download: a synthetic source state dict mimics torchvision's ViT-B/16 key layout
at small dimensions, so the *mapping + copy* logic is exercised offline.
"""

from __future__ import annotations

import pytest
import torch

from avt2_dwf.models.face_transformer import FaceTransformer
from avt2_dwf.models.pretrained import (
    check_vit_b16_compatible,
    freeze_face_backbone,
    init_face_from_vit_state_dict,
    map_vit_b16_state_dict,
)

# Small ViT-like dims (torchvision layout, tiny so it's fast).
DIM, DEPTH, HEADS, HIDDEN = 64, 2, 4, 256


def _small_face() -> FaceTransformer:
    return FaceTransformer(
        image_size=32, patch_size=16, n_frames=2, embed_dim=DIM, depth=DEPTH, num_heads=HEADS
    )


def _synthetic_vit_state_dict() -> dict[str, torch.Tensor]:
    """A torchvision-vit_b_16-style state dict at the small dims above."""
    torch.manual_seed(0)
    sd: dict[str, torch.Tensor] = {
        "conv_proj.weight": torch.randn(DIM, 3, 16, 16),
        "conv_proj.bias": torch.randn(DIM),
        "class_token": torch.randn(1, 1, DIM),
        "encoder.pos_embedding": torch.randn(1, 99, DIM),  # token count irrelevant -> skipped
        "encoder.ln.weight": torch.randn(DIM),
        "encoder.ln.bias": torch.randn(DIM),
        "heads.head.weight": torch.randn(1000, DIM),  # classification head -> skipped
        "heads.head.bias": torch.randn(1000),
    }
    for i in range(DEPTH):
        p = f"encoder.layers.encoder_layer_{i}"
        sd.update(
            {
                f"{p}.ln_1.weight": torch.randn(DIM),
                f"{p}.ln_1.bias": torch.randn(DIM),
                f"{p}.self_attention.in_proj_weight": torch.randn(3 * DIM, DIM),
                f"{p}.self_attention.in_proj_bias": torch.randn(3 * DIM),
                f"{p}.self_attention.out_proj.weight": torch.randn(DIM, DIM),
                f"{p}.self_attention.out_proj.bias": torch.randn(DIM),
                f"{p}.ln_2.weight": torch.randn(DIM),
                f"{p}.ln_2.bias": torch.randn(DIM),
                f"{p}.mlp.0.weight": torch.randn(HIDDEN, DIM),
                f"{p}.mlp.0.bias": torch.randn(HIDDEN),
                f"{p}.mlp.3.weight": torch.randn(DIM, HIDDEN),
                f"{p}.mlp.3.bias": torch.randn(DIM),
            }
        )
    return sd


def test_mapping_counts_and_skips() -> None:
    face = _small_face()
    src = _synthetic_vit_state_dict()
    mapped, report = map_vit_b16_state_dict(src, face)

    # 5 top-level + 12 per layer * 2 layers = 29 tensors transferred.
    assert report["n_loaded"] == 29
    assert not report["mismatched"]
    # Position embedding and classification head are NOT transferred.
    assert "encoder.pos_embedding" in report["skipped_source_keys"]
    assert "heads.head.weight" in report["skipped_source_keys"]
    assert "encoder.pos_embed.pos_embed" not in mapped


def test_weights_actually_copied() -> None:
    face = _small_face()
    src = _synthetic_vit_state_dict()
    pos_before = face.encoder.pos_embed.pos_embed.clone()

    report = init_face_from_vit_state_dict(face, src)
    assert report["unexpected"] == []

    # qkv <- in_proj (row-for-row), patch conv, class token, MLP, LayerNorms.
    assert torch.equal(
        face.encoder.blocks[0].attn.qkv.weight,
        src["encoder.layers.encoder_layer_0.self_attention.in_proj_weight"],
    )
    assert torch.equal(face.patch_embed.proj.weight, src["conv_proj.weight"])
    assert torch.equal(face.encoder.cls_token, src["class_token"])
    assert torch.equal(
        face.encoder.blocks[1].mlp.fc1.weight,
        src["encoder.layers.encoder_layer_1.mlp.0.weight"],
    )
    assert torch.equal(face.encoder.norm.weight, src["encoder.ln.weight"])
    # Position embedding is left untouched (token count differs).
    assert torch.equal(face.encoder.pos_embed.pos_embed, pos_before)


def test_check_compatibility_rejects_non_vitb16() -> None:
    # Small config is not ViT-B/16 -> guard raises before any download.
    with pytest.raises(ValueError, match="ViT-B"):
        check_vit_b16_compatible(_small_face())


# --- brick 2: from_config wiring (no download) ------------------------------------


def _small_model_cfg(pretrained):
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "name": "avt2_dwf",
            "num_classes": 2,
            "embed_dim": DIM,
            "face_transformer": {
                "image_size": 32, "patch_size": 16, "n_frames": 2,
                "depth": DEPTH, "num_heads": HEADS, "mlp_ratio": 4.0,
                "qkv_bias": True, "dropout": 0.0, "attn_dropout": 0.0,
                "pretrained": pretrained,
            },
            "audio_transformer": {
                "n_mfcc": 40, "time_steps": 50, "patch_size": [10, 10],
                "depth": 1, "num_heads": HEADS, "mlp_ratio": 4.0,
                "qkv_bias": True, "dropout": 0.0, "attn_dropout": 0.0,
            },
            "dwf": {"num_layers": 1, "num_heads": HEADS, "dropout": 0.0},
            "classifier": {"hidden_dim": 8, "dropout": 0.0},
        }
    )


def test_from_config_pretrained_null_builds() -> None:
    from avt2_dwf.models.avt2_dwf import AVT2DWF

    model = AVT2DWF.from_config(_small_model_cfg(None))
    assert isinstance(model, AVT2DWF)


def test_from_config_pretrained_imagenet_guard_fires_before_download() -> None:
    """imagenet + non-ViT-B config -> ValueError from the guard, no network access."""
    from avt2_dwf.models.avt2_dwf import AVT2DWF

    with pytest.raises(ValueError, match="ViT-B"):
        AVT2DWF.from_config(_small_model_cfg("imagenet"))


def test_from_config_pretrained_unknown_raises() -> None:
    from avt2_dwf.models.avt2_dwf import AVT2DWF

    with pytest.raises(ValueError, match="Unknown face_transformer.pretrained"):
        AVT2DWF.from_config(_small_model_cfg("resnet"))


# --- brick 3: freeze backbone -----------------------------------------------------


def test_freeze_face_backbone_keeps_pos_embed_trainable() -> None:
    face = _small_face()
    report = freeze_face_backbone(face, freeze=True)

    # Backbone frozen...
    assert not face.encoder.blocks[0].attn.qkv.weight.requires_grad
    assert not face.patch_embed.proj.weight.requires_grad
    assert not face.encoder.cls_token.requires_grad
    # ...but the (fresh) position embedding stays trainable.
    assert face.encoder.pos_embed.pos_embed.requires_grad
    assert report["frozen"] > report["trainable"] > 0

    freeze_face_backbone(face, freeze=False)
    assert all(p.requires_grad for p in face.parameters())


def test_optimizer_excludes_frozen_params() -> None:
    from avt2_dwf.training.optim import build_optimizer

    face = _small_face()
    freeze_face_backbone(face, freeze=True)
    opt = build_optimizer({"name": "adamw", "lr": 1e-4}, face)
    n_opt = sum(len(g["params"]) for g in opt.param_groups)
    n_trainable = sum(1 for p in face.parameters() if p.requires_grad)
    assert n_opt == n_trainable
    assert n_opt < sum(1 for _ in face.parameters())  # some params were excluded
