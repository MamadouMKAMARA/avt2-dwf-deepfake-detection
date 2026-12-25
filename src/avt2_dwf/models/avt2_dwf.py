"""Full AVT2-DWF model assembly (paper Figure 2).

```
video --> FaceTransformer  --> F_class --\
                                          DWF --> V --> Classifier --> logits (B, 2)
audio --> AudioTransformer --> A_class --/
```

``fusion`` selects an ablation: ``"dwf"`` (the model above, default), ``"concat"`` (class
vectors concatenated, no weighting), ``"face_only"`` or ``"audio_only"`` (the other encoder
is not built and its input is ignored).

Built by dependency injection (``__init__`` takes the four submodules) so it is
trivially testable with small components; :meth:`AVT2DWF.from_config` wires the
real modules from a Hydra model config.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from avt2_dwf.models.audio_transformer import AudioTransformer
from avt2_dwf.models.classifier import Classifier
from avt2_dwf.models.dwf import DWF
from avt2_dwf.models.face_transformer import FaceTransformer

if TYPE_CHECKING:
    from omegaconf import DictConfig


Fusion = Literal["dwf", "concat", "face_only", "audio_only"]
FUSIONS: tuple[str, ...] = ("dwf", "concat", "face_only", "audio_only")


class AVT2DWF(nn.Module):
    """Audio-Visual deepfake detector with Dynamic Weight Fusion.

    Args:
        face_encoder: Visual encoder producing ``F_class`` ``(B, D)``.
        audio_encoder: Audio encoder producing ``A_class`` ``(B, D)``.
        dwf: Dynamic Weight Fusion producing ``V`` ``(B, 2D)`` (``None`` outside ``"dwf"``).
        classifier: Head mapping ``V`` to class logits.
        fusion: One of :data:`FUSIONS`. An encoder that the variant does not use is ``None``.
    """

    def __init__(
        self,
        face_encoder: FaceTransformer | None,
        audio_encoder: AudioTransformer | None,
        dwf: DWF | None,
        classifier: Classifier,
        fusion: Fusion = "dwf",
    ) -> None:
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"Unknown fusion {fusion!r}. Expected one of {FUSIONS}.")
        self.fusion = fusion
        self.face_encoder = face_encoder
        self.audio_encoder = audio_encoder
        self.dwf = dwf
        self.classifier = classifier

    def forward(
        self, video: torch.Tensor, audio: torch.Tensor, *, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Classify a ``(video, audio)`` pair into logits ``(B, num_classes)``.

        Args:
            video: Clip tensor ``(B, T, C, H, W)``.
            audio: MFCC tensor ``(B, n_mfcc, time)``.
            return_weights: If ``True``, also return the DWF weights ``(B, 2)``.

        Returns:
            Logits ``(B, num_classes)``, or ``(logits, weights)`` if requested. Outside
            ``"dwf"`` the weights are fixed: ``(1, 1)`` for ``"concat"``, ``(2, 0)`` for
            ``"face_only"``, ``(0, 2)`` for ``"audio_only"``.
        """
        f_class = self.face_encoder(video) if self.face_encoder is not None else None
        a_class = self.audio_encoder(audio) if self.audio_encoder is not None else None
        if self.fusion == "dwf":
            fused, weights = self.dwf(f_class, a_class)
        else:
            fused = f_class if f_class is not None else a_class
            fixed = {"concat": (1.0, 1.0), "face_only": (2.0, 0.0), "audio_only": (0.0, 2.0)}
            weights = fused.new_tensor(fixed[self.fusion]).expand(fused.shape[0], 2)
            if self.fusion == "concat":
                fused = torch.cat([f_class, a_class], dim=-1)
        logits = self.classifier(fused)
        if return_weights:
            return logits, weights
        return logits

    @classmethod
    def from_config(cls, cfg: DictConfig) -> AVT2DWF:
        """Build the full model from a Hydra model config (``configs/model/avt2_dwf.yaml``)."""
        embed_dim = int(cfg.embed_dim)
        fusion = str(cfg.get("fusion", "dwf"))  # configs saved before the ablations have no key
        if fusion not in FUSIONS:
            raise ValueError(f"Unknown fusion {fusion!r}. Expected one of {FUSIONS}.")
        use_face = fusion != "audio_only"
        use_audio = fusion != "face_only"
        ft, at, dw, cl = cfg.face_transformer, cfg.audio_transformer, cfg.dwf, cfg.classifier

        face_encoder = None
        if use_face:
            face_encoder = FaceTransformer(
                image_size=int(ft.image_size),
                patch_size=int(ft.patch_size),
                n_frames=int(ft.n_frames),
                embed_dim=embed_dim,
                depth=int(ft.depth),
                num_heads=int(ft.num_heads),
                mlp_ratio=float(ft.mlp_ratio),
                qkv_bias=bool(ft.qkv_bias),
                dropout=float(ft.dropout),
                attn_dropout=float(ft.attn_dropout),
            )
        # Optional ImageNet ViT-B/16 init for the visual encoder (Option B).
        pretrained = ft.get("pretrained", None) if use_face else None
        if pretrained:
            if str(pretrained).lower() != "imagenet":
                raise ValueError(
                    f"Unknown face_transformer.pretrained={pretrained!r}; expected null or 'imagenet'."
                )
            from avt2_dwf.models.pretrained import load_imagenet_vit_b16

            load_imagenet_vit_b16(face_encoder)
        audio_encoder = None
        if use_audio:
            audio_encoder = AudioTransformer(
                n_mfcc=int(at.n_mfcc),
                time_steps=int(at.time_steps),
                patch_size=tuple(at.patch_size),
                embed_dim=embed_dim,
                depth=int(at.depth),
                num_heads=int(at.num_heads),
                mlp_ratio=float(at.mlp_ratio),
                qkv_bias=bool(at.qkv_bias),
                dropout=float(at.dropout),
                attn_dropout=float(at.attn_dropout),
            )
        dwf = None
        if fusion == "dwf":
            dwf = DWF(
                embed_dim=embed_dim,
                num_heads=int(dw.num_heads),
                num_layers=int(dw.num_layers),
                dropout=float(dw.dropout),
            )
        classifier = Classifier(
            in_dim=embed_dim * (2 if fusion in ("dwf", "concat") else 1),
            hidden_dim=int(cl.hidden_dim),
            num_classes=int(cfg.num_classes),
            dropout=float(cl.dropout),
        )
        return cls(face_encoder, audio_encoder, dwf, classifier, fusion)
