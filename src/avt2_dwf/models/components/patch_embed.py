"""n-frame-wise tokenisation (paper section II.A, equation 1).

The first innovation of AVT2-DWF. Instead of patchifying each frame
independently (patch-wise, which severs temporal continuity), the ``T`` frames
of a clip are **stacked chronologically into one tall image** of shape
``C x (T*H) x W`` and then tokenised like a ViT. Global self-attention over the
resulting sequence can therefore mix spatial *and* temporal information.

```
(B, T, C, H, W)  --permute+reshape-->  (B, C, T*H, W)  --conv patchify-->  (B, N, D)
```

Chronology invariant: rows ``[t*H : (t+1)*H]`` of the stacked image are frame
``t`` (see :func:`stack_frames`).

This module emits **only the patch tokens**. The learned class token
(``F_class``) and position embeddings live in their own modules (Phase 5).

Notes / open questions :
* With ``patch_size=16`` and ``image_size=224`` there are ``5880`` tokens for
  ``T=30`` — much longer than a standard ViT (196). Worth confirming against the
  reference implementation.
* Since ``224`` is divisible by ``16`` (14 patches per frame), patches align
  exactly to frame boundaries — no patch literally straddles two frames; the
  temporal mixing comes from global self-attention, not from boundary-spanning
  patches.
"""

from __future__ import annotations

import torch
from torch import nn


def stack_frames(frames: torch.Tensor) -> torch.Tensor:
    """Stack ``(B, T, C, H, W)`` frames chronologically into ``(B, C, T*H, W)``.

    Row block ``[t*H : (t+1)*H]`` of the output corresponds to frame ``t``.

    Args:
        frames: Clip tensor of shape ``(B, T, C, H, W)``.

    Returns:
        Stacked image tensor of shape ``(B, C, T*H, W)``.
    """
    b, t, c, h, w = frames.shape
    return frames.permute(0, 2, 1, 3, 4).reshape(b, c, t * h, w)


class NFrameWisePatchEmbed(nn.Module):
    """Tokenise a stacked clip image into a sequence of patch embeddings.

    Patchification + linear projection are fused into a single strided
    convolution (the standard ViT trick: a ``P x P`` conv with stride ``P`` is a
    linear projection of each flattened patch).

    Args:
        image_size: Side of each (square) frame in pixels.
        patch_size: Square patch side in pixels. Must divide both ``image_size``
            and ``n_frames * image_size``.
        n_frames: Number of frames ``T`` stacked per clip.
        in_chans: Input channels (3 for RGB).
        embed_dim: Output token dimension ``D``.

    Raises:
        ValueError: If ``patch_size`` does not divide the stacked dimensions.
    """

    def __init__(
        self,
        *,
        image_size: int = 224,
        patch_size: int = 16,
        n_frames: int = 30,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        stacked_height = n_frames * image_size
        if image_size % patch_size != 0 or stacked_height % patch_size != 0:
            raise ValueError(
                f"patch_size ({patch_size}) must divide image_size ({image_size}) and "
                f"n_frames*image_size ({stacked_height})."
            )

        self.image_size = image_size
        self.patch_size = patch_size
        self.n_frames = n_frames
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.grid_size = (stacked_height // patch_size, image_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.patches_per_frame = (image_size // patch_size) * (image_size // patch_size)

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def _validate(self, frames: torch.Tensor) -> None:
        if frames.ndim != 5:
            raise ValueError(f"Expected a 5-D (B, T, C, H, W) tensor, got {tuple(frames.shape)}.")
        _, t, c, h, w = frames.shape
        if (t, c, h, w) != (self.n_frames, self.in_chans, self.image_size, self.image_size):
            raise ValueError(
                f"Expected (B, {self.n_frames}, {self.in_chans}, {self.image_size}, "
                f"{self.image_size}), got {tuple(frames.shape)}."
            )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Embed a clip ``(B, T, C, H, W)`` into patch tokens ``(B, num_patches, D)``."""
        self._validate(frames)
        stacked = stack_frames(frames)  # (B, C, T*H, W)
        projected = self.proj(stacked)  # (B, D, grid_h, grid_w)
        return projected.flatten(2).transpose(1, 2)  # (B, num_patches, D)


class PatchEmbed2D(nn.Module):
    """Generic 2-D patch embedding (e.g. for the MFCC "image" of the audio encoder).

    Patchifies a ``(B, C, H, W)`` feature map with a rectangular patch and a
    strided convolution (linear projection per patch), yielding ``(B, N, D)``.

    Args:
        input_size: ``(H, W)`` of the input feature map.
        patch_size: ``(patch_h, patch_w)``. Must divide ``H`` and ``W``.
        in_chans: Input channels (1 for a single-channel MFCC).
        embed_dim: Output token dimension ``D``.

    Raises:
        ValueError: If ``patch_size`` does not divide ``input_size``.
    """

    def __init__(
        self,
        *,
        input_size: tuple[int, int],
        patch_size: tuple[int, int],
        in_chans: int = 1,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        ih, iw = input_size
        ph, pw = patch_size
        if ih % ph != 0 or iw % pw != 0:
            raise ValueError(
                f"patch_size {patch_size} must divide input_size {input_size}."
            )

        self.input_size = (ih, iw)
        self.patch_size = (ph, pw)
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.grid_size = (ih // ph, iw // pw)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=(ph, pw), stride=(ph, pw))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed ``(B, C, H, W)`` into patch tokens ``(B, num_patches, D)``."""
        if x.ndim != 4 or tuple(x.shape[1:]) != (self.in_chans, *self.input_size):
            raise ValueError(
                f"Expected a (B, {self.in_chans}, {self.input_size[0]}, "
                f"{self.input_size[1]}) tensor, got {tuple(x.shape)}."
            )
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, num_patches, D)
