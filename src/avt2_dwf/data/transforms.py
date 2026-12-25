"""Tensor transforms applied at load time (kept out of the precomputed data).

Normalisation lives here (not in preprocessing) so it can change per experiment
without recomputing the expensive media tensors.

Defaults are **not specified by the paper** : video uses the
standard ViT/ImageNet mean-std, audio uses per-coefficient instance
normalisation — both to confirm against the reference.
"""

from __future__ import annotations

import torch

# Standard ImageNet statistics (common ViT preprocessing; not from the paper).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_video(
    frames: torch.Tensor,
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Scale ``(T, 3, H, W)`` uint8 frames to float and standardise per channel.

    Args:
        frames: ``(T, 3, H, W)`` uint8 (or float) RGB clip.
        mean: Per-channel mean (after scaling to ``[0, 1]``).
        std: Per-channel std.

    Returns:
        A ``(T, 3, H, W)`` float tensor.
    """
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"Expected a (T, 3, H, W) tensor, got {tuple(frames.shape)}.")
    x = frames.float() / 255.0
    mean_t = torch.tensor(mean, dtype=x.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


def normalize_audio(
    mfcc: torch.Tensor, *, instance_norm: bool = True, eps: float = 1e-5
) -> torch.Tensor:
    """Return MFCC as float, optionally standardised per coefficient over time.

    Args:
        mfcc: ``(n_mfcc, time)`` features.
        instance_norm: If ``True``, zero-mean/unit-std each MFCC coefficient over
            the time axis (per-sample).
        eps: Numerical floor on the std.

    Returns:
        A ``(n_mfcc, time)`` float tensor.
    """
    if mfcc.ndim != 2:
        raise ValueError(f"Expected a (n_mfcc, time) tensor, got {tuple(mfcc.shape)}.")
    x = mfcc.float()
    if instance_norm:
        m = x.mean(dim=-1, keepdim=True)
        s = x.std(dim=-1, keepdim=True)
        x = (x - m) / (s + eps)
    return x
