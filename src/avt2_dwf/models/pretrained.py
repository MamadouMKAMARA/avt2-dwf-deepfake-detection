"""Load ImageNet-pretrained ViT-B/16 weights into the Face encoder (Option B).

The paper config of :class:`~avt2_dwf.models.face_transformer.FaceTransformer` is a
ViT-B/16 (``embed_dim=768``, ``depth=12``, ``num_heads=12``, ``patch_size=16``), so
the Transformer blocks, the patch-projection conv and the class token can be
initialised from ``torchvision``'s ImageNet ViT-B/16. This is a **weight
initialisation only** — the n-frame-wise tokenisation is unchanged.

What transfers (same shapes):

* ``conv_proj`` -> ``patch_embed.proj`` (16x16 patch projection),
* the 12 encoder layers -> our ``encoder.blocks`` (attention ``in_proj``->``qkv``,
  ``out_proj``->``proj``, the two LayerNorms, the MLP),
* the final ``encoder.ln`` -> ``encoder.norm`` and the ``class_token`` -> ``cls_token``.

What does **not** transfer:

* the position embedding (197 tokens for ImageNet vs the much longer n-frame-wise
  sequence) — kept as the freshly-initialised parameter,
* the ImageNet classification head (we have our own DWF + classifier).

``torchvision`` is imported lazily inside :func:`load_imagenet_vit_b16` so the rest
of the package works without downloading anything.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from avt2_dwf.models.face_transformer import FaceTransformer

# torchvision ViT-B/16 reference dimensions.
_VIT_B16_EMBED = 768
_VIT_B16_DEPTH = 12
_VIT_B16_PATCH_CONV_SHAPE = (768, 3, 16, 16)

# Top-level (non-per-layer) key correspondences: torchvision -> our FaceTransformer.
_TOP_LEVEL_MAP = {
    "conv_proj.weight": "patch_embed.proj.weight",
    "conv_proj.bias": "patch_embed.proj.bias",
    "class_token": "encoder.cls_token",
    "encoder.ln.weight": "encoder.norm.weight",
    "encoder.ln.bias": "encoder.norm.bias",
}


def _block_key_map(i: int) -> dict[str, str]:
    """Per-layer key correspondences for encoder layer ``i`` (torchvision -> ours).

    torchvision uses ``nn.MultiheadAttention``: ``in_proj_weight`` is ``[q; k; v]``
    stacked along dim 0 — exactly the layout our fused ``qkv`` linear expects, so it
    maps row-for-row (idem ``in_proj_bias`` -> ``qkv.bias``).
    """
    src = f"encoder.layers.encoder_layer_{i}"
    dst = f"encoder.blocks.{i}"
    return {
        f"{src}.ln_1.weight": f"{dst}.norm1.weight",
        f"{src}.ln_1.bias": f"{dst}.norm1.bias",
        f"{src}.self_attention.in_proj_weight": f"{dst}.attn.qkv.weight",
        f"{src}.self_attention.in_proj_bias": f"{dst}.attn.qkv.bias",
        f"{src}.self_attention.out_proj.weight": f"{dst}.attn.proj.weight",
        f"{src}.self_attention.out_proj.bias": f"{dst}.attn.proj.bias",
        f"{src}.ln_2.weight": f"{dst}.norm2.weight",
        f"{src}.ln_2.bias": f"{dst}.norm2.bias",
        f"{src}.mlp.0.weight": f"{dst}.mlp.fc1.weight",
        f"{src}.mlp.0.bias": f"{dst}.mlp.fc1.bias",
        f"{src}.mlp.3.weight": f"{dst}.mlp.fc2.weight",
        f"{src}.mlp.3.bias": f"{dst}.mlp.fc2.bias",
    }


def check_vit_b16_compatible(face: FaceTransformer) -> None:
    """Raise ``ValueError`` unless ``face`` has ViT-B/16 dimensions.

    Called before any download so an incompatible (e.g. reduced) config fails fast.
    """
    patch_shape = tuple(face.patch_embed.proj.weight.shape)
    depth = len(face.encoder.blocks)
    if not (
        face.embed_dim == _VIT_B16_EMBED
        and depth == _VIT_B16_DEPTH
        and patch_shape == _VIT_B16_PATCH_CONV_SHAPE
    ):
        raise ValueError(
            "ImageNet ViT-B/16 weights require a ViT-B face encoder "
            f"(embed_dim={_VIT_B16_EMBED}, depth={_VIT_B16_DEPTH}, patch 16x16, RGB). "
            f"Got embed_dim={face.embed_dim}, depth={depth}, patch_conv={patch_shape}. "
            "Use model=avt2_dwf (the paper config), not avt2_dwf_small."
        )


def map_vit_b16_state_dict(
    src_state_dict: dict[str, torch.Tensor], face: FaceTransformer
) -> tuple[dict[str, torch.Tensor], dict]:
    """Translate a torchvision ViT-B/16 ``state_dict`` to ``face``'s param names.

    Pure / no side effects: it only builds the partial state dict (the keys that
    transfer) and a report. The position embedding and classification head are not
    transferred. Shapes are checked against ``face`` — mismatches are reported, not
    copied.

    Args:
        src_state_dict: ``torchvision.models.vit_b_16`` state dict (or a compatible one).
        face: Target :class:`FaceTransformer`.

    Returns:
        ``(mapped, report)`` — ``mapped`` maps *our* param names to source tensors;
        ``report`` summarises what was loaded / skipped / mismatched.
    """
    key_map = dict(_TOP_LEVEL_MAP)
    for i in range(len(face.encoder.blocks)):
        key_map.update(_block_key_map(i))

    target = face.state_dict()
    mapped: dict[str, torch.Tensor] = {}
    mismatched: list[tuple[str, tuple, tuple]] = []
    for src_key, dst_key in key_map.items():
        if src_key not in src_state_dict or dst_key not in target:
            continue
        src_tensor = src_state_dict[src_key]
        if tuple(src_tensor.shape) != tuple(target[dst_key].shape):
            mismatched.append((src_key, tuple(src_tensor.shape), tuple(target[dst_key].shape)))
            continue
        mapped[dst_key] = src_tensor

    skipped = sorted(k for k in src_state_dict if k not in key_map)
    report = {
        "n_loaded": len(mapped),
        "loaded": sorted(mapped),
        "skipped_source_keys": skipped,  # e.g. encoder.pos_embedding, heads.head.*
        "mismatched": mismatched,
    }
    return mapped, report


def init_face_from_vit_state_dict(
    face: FaceTransformer, src_state_dict: dict[str, torch.Tensor]
) -> dict:
    """Map ``src_state_dict`` (torchvision ViT-B/16 layout) and copy it into ``face``.

    In place; the position embedding and classification head are left untouched.
    No download — accepts any compatible state dict (testable offline).

    Returns:
        The :func:`map_vit_b16_state_dict` report, plus ``unexpected`` (should be empty).
    """
    mapped, report = map_vit_b16_state_dict(src_state_dict, face)
    params = dict(face.named_parameters())
    with torch.no_grad():
        for dst_key, tensor in mapped.items():
            params[dst_key].copy_(tensor)
    report["unexpected"] = sorted(k for k in mapped if k not in params)
    return report


def freeze_face_backbone(face: FaceTransformer, *, freeze: bool = True) -> dict:
    """Freeze (or unfreeze) the transferred backbone of ``face`` in place.

    Freezes the patch projection, class token, Transformer blocks and final norm
    — but **keeps the position embedding trainable** (it is *not* pretrained and
    must be learned for the n-frame-wise sequence). Useful when fine-tuning on
    little data: train only ``pos_embed`` + the downstream DWF + classifier, which
    sharply cuts the trainable parameter count and the overfitting risk.

    Args:
        face: The visual encoder.
        freeze: ``True`` to freeze the backbone, ``False`` to unfreeze everything.

    Returns:
        ``{"frozen": n, "trainable": n}`` parameter counts within ``face``.
    """
    for param in face.parameters():
        param.requires_grad_(not freeze)
    face.encoder.pos_embed.requires_grad_(True)  # fresh, always trainable
    frozen = sum(p.numel() for p in face.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in face.parameters() if p.requires_grad)
    return {"frozen": frozen, "trainable": trainable}


def load_imagenet_vit_b16(face: FaceTransformer, *, weights: str = "IMAGENET1K_V1") -> dict:
    """Initialise ``face`` (in place) from torchvision's ImageNet ViT-B/16.

    Downloads the torchvision weights (cached after first use) then transfers the
    blocks, patch conv and class token. The position embedding and classification
    head are left as-is; the n-frame-wise architecture is unchanged.

    Args:
        face: A ViT-B/16-dimensioned :class:`FaceTransformer` (else ``ValueError``).
        weights: torchvision weights enum name (default ImageNet1K V1).

    Returns:
        The report from :func:`init_face_from_vit_state_dict`.

    Raises:
        ValueError: If ``face`` is not ViT-B/16 shaped (checked before any download).
    """
    check_vit_b16_compatible(face)  # fail fast, before downloading ~330 MB

    import torchvision

    src = torchvision.models.vit_b_16(weights=weights).state_dict()
    return init_face_from_vit_state_dict(face, src)
