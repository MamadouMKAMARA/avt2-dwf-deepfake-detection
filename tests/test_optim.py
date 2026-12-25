"""Unit tests for optimizer / scheduler builders (Phase 9b)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from avt2_dwf.training.optim import build_optimizer, build_scheduler


def _model() -> nn.Module:
    return nn.Linear(4, 2)


def test_build_optimizer_adamw() -> None:
    opt = build_optimizer({"name": "adamw", "lr": 1e-3, "weight_decay": 0.05}, _model())
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.05)


def test_build_optimizer_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown optimizer"):
        build_optimizer({"name": "rmsprop"}, _model())


def test_build_scheduler_none() -> None:
    opt = build_optimizer({"name": "adamw", "lr": 1e-3}, _model())
    assert build_scheduler({"name": "none"}, opt, epochs=10) is None


def test_build_scheduler_cosine_warmup_then_decay() -> None:
    """LR warms up linearly then decays toward min_lr."""
    base_lr = 1e-3
    opt = build_optimizer({"name": "adamw", "lr": base_lr}, _model())
    sched = build_scheduler(
        {"name": "cosine", "warmup_epochs": 3, "min_lr": 1e-5}, opt, epochs=10
    )
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    # warmup: epoch 0 lr = base/3 < base; rises to base by end of warmup
    assert lrs[0] == pytest.approx(base_lr / 3)
    assert lrs[2] == pytest.approx(base_lr)
    # after warmup it decreases
    assert lrs[3] > lrs[-1]
    assert lrs[-1] < base_lr
