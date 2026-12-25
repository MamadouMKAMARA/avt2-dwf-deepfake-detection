"""Face Transformer Encoder (paper section II.A, equations 1-2).

Assembles the visual encoder end to end:

```
video (B, T, C, H, W)
  -> NFrameWisePatchEmbed            (B, N_patches, D)
  -> TransformerEncoder (prepend F_class, +pos, depth x blocks, norm)
  -> the F_class row                 (B, D)
```

``F_class`` is the encoder's learned class token (the ViT ``[CLS]`` analogue,
not a data input. The shared encoder body lives in
:class:`~avt2_dwf.models.components.transformer_encoder.TransformerEncoder`.
"""

from __future__ import annotations

import torch
from torch import nn

from avt2_dwf.models.components import NFrameWisePatchEmbed, TransformerEncoder


class FaceTransformer(nn.Module):
    """ViT-style encoder over the n-frame-wise stacked clip.

    Args:
        image_size: Square frame side in pixels.
        patch_size: Patch side in pixels.
        n_frames: Frames per clip ``T``.
        in_chans: Input channels (3 for RGB).
        embed_dim: Token dimension ``D`` (shared with the audio encoder).
        depth: Number of Transformer blocks.
        num_heads: Attention heads per block.
        mlp_ratio: FFN hidden-dim multiplier.
        qkv_bias: Whether attention QKV has a bias.
        dropout: Dropout for FFN, attention projection and post-position-embed.
        attn_dropout: Dropout on attention weights.
    """

    def __init__(
        self,
        *,
        image_size: int = 224,
        patch_size: int = 16,
        n_frames: int = 30,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = NFrameWisePatchEmbed(
            image_size=image_size,
            patch_size=patch_size,
            n_frames=n_frames,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.encoder = TransformerEncoder(
            num_patches=self.patch_embed.num_patches,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """Encode a clip ``(B, T, C, H, W)`` into ``F_class`` of shape ``(B, D)``."""
        return self.encoder(self.patch_embed(video))
