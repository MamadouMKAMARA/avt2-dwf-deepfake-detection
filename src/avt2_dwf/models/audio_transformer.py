"""Audio Transformer Encoder (paper section II.B, equations 3-4).

Mirrors the face encoder but over the MFCC "image":

```
mfcc (B, n_mfcc, time)
  -> unsqueeze channel               (B, 1, n_mfcc, time)
  -> PatchEmbed2D (freq x time)      (B, N_patches, D)
  -> TransformerEncoder (prepend A_class, +pos, depth x blocks, norm)
  -> the A_class row                 (B, D)
```

``A_class`` is the encoder's learned class token; the output dimension ``D`` is
shared with the face encoder. The MFCC is treated as a single-channel image.
"""

from __future__ import annotations

import torch
from torch import nn

from avt2_dwf.models.components import PatchEmbed2D, TransformerEncoder


class AudioTransformer(nn.Module):
    """ViT-style encoder over the MFCC feature map.

    Args:
        n_mfcc: Number of MFCC coefficients (the "frequency" axis).
        time_steps: Fixed number of MFCC time frames (inputs are padded/cropped
            to this length upstream).
        patch_size: ``(freq, time)`` patch. Must divide ``(n_mfcc, time_steps)``.
        embed_dim: Token dimension ``D`` (shared with the face encoder).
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
        n_mfcc: int = 40,
        time_steps: int = 300,
        patch_size: tuple[int, int] = (10, 20),
        embed_dim: int = 768,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_mfcc = n_mfcc
        self.time_steps = time_steps
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed2D(
            input_size=(n_mfcc, time_steps),
            patch_size=tuple(patch_size),
            in_chans=1,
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

    def forward(self, mfcc: torch.Tensor) -> torch.Tensor:
        """Encode an MFCC ``(B, n_mfcc, time)`` into ``A_class`` of shape ``(B, D)``."""
        if mfcc.ndim != 3 or tuple(mfcc.shape[1:]) != (self.n_mfcc, self.time_steps):
            raise ValueError(
                f"Expected a (B, {self.n_mfcc}, {self.time_steps}) tensor, "
                f"got {tuple(mfcc.shape)}."
            )
        tokens = self.patch_embed(mfcc.unsqueeze(1))  # (B, N_patches, D)
        return self.encoder(tokens)
