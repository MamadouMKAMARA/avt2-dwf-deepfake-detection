"""Training losses.

The paper does not specify the loss; cross-entropy is assumed . ``build_loss`` maps a loss config node to a
callable ``(logits, labels) -> scalar``.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

_CROSS_ENTROPY_NAMES = {"cross_entropy", "ce", "crossentropy"}


def cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, *, label_smoothing: float = 0.0
) -> torch.Tensor:
    """Functional cross-entropy over ``(B, num_classes)`` logits and ``(B,)`` labels."""
    return nn.functional.cross_entropy(logits, labels, label_smoothing=label_smoothing)


def build_loss(cfg: Mapping) -> nn.Module:
    """Build a loss module from a config node (e.g. ``cfg.training.loss``).

    Args:
        cfg: Mapping with ``name`` (default ``"cross_entropy"``) and optional
            ``label_smoothing``.

    Returns:
        A loss module callable as ``(logits, labels) -> scalar``.

    Raises:
        ValueError: If ``name`` is not a supported loss.
    """
    name = str(cfg.get("name", "cross_entropy")).lower()
    if name in _CROSS_ENTROPY_NAMES:
        return nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))
    raise ValueError(f"Unknown loss {name!r}. Supported: cross_entropy.")
