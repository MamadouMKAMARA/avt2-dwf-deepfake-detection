"""Optimizer and LR scheduler builders (config-driven).

Defaults (AdamW, cosine + warmup) follow ``configs/training/default.yaml``; the
exact values are placeholders to confirm against the reference .
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn

_OPTIMIZERS = {"adamw", "adam", "sgd"}


def build_optimizer(cfg: Mapping, model: nn.Module) -> torch.optim.Optimizer:
    """Build an optimizer for ``model`` from a config node (``cfg.training.optimizer``).

    Args:
        cfg: Mapping with ``name`` (adamw/adam/sgd), ``lr``, ``weight_decay``,
            optional ``betas`` / ``momentum``.
        model: Module whose parameters are optimized.

    Raises:
        ValueError: If ``name`` is not a supported optimizer.
    """
    name = str(cfg.get("name", "adamw")).lower()
    lr = float(cfg.get("lr", 1e-4))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    # Only optimize trainable params (so a frozen backbone is excluded).
    params = [p for p in model.parameters() if p.requires_grad]

    if name == "adamw":
        return torch.optim.AdamW(
            params, lr=lr, weight_decay=weight_decay, betas=tuple(cfg.get("betas", (0.9, 0.999)))
        )
    if name == "adam":
        return torch.optim.Adam(
            params, lr=lr, weight_decay=weight_decay, betas=tuple(cfg.get("betas", (0.9, 0.999)))
        )
    if name == "sgd":
        return torch.optim.SGD(
            params, lr=lr, weight_decay=weight_decay, momentum=float(cfg.get("momentum", 0.9))
        )
    raise ValueError(f"Unknown optimizer {name!r}. Supported: {sorted(_OPTIMIZERS)}.")


def build_scheduler(
    cfg: Mapping, optimizer: torch.optim.Optimizer, *, epochs: int
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build a per-epoch LR scheduler, or ``None``.

    Supports ``"cosine"`` (linear warmup for ``warmup_epochs`` then cosine decay
    to ``min_lr``) and ``"none"``. Step it once per epoch.

    Raises:
        ValueError: If ``name`` is not supported.
    """
    name = str(cfg.get("name", "none")).lower()
    if name in ("none", "null", ""):
        return None
    if name == "cosine":
        warmup = int(cfg.get("warmup_epochs", 0))
        min_lr = float(cfg.get("min_lr", 0.0))
        base_lr = optimizer.param_groups[0]["lr"]
        min_factor = min_lr / base_lr if base_lr > 0 else 0.0

        def lr_lambda(epoch: int) -> float:
            if warmup > 0 and epoch < warmup:
                return float(epoch + 1) / float(warmup)
            progress = (epoch - warmup) / max(1, epochs - warmup)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_factor + (1.0 - min_factor) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    raise ValueError(f"Unknown scheduler {name!r}. Supported: cosine, none.")
