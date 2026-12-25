"""Unit tests for training losses (Phase 9)."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from avt2_dwf.training.losses import build_loss, cross_entropy


def test_build_loss_cross_entropy_callable() -> None:
    """build_loss returns a callable producing a positive scalar."""
    loss = build_loss({"name": "cross_entropy", "label_smoothing": 0.0})
    value = loss(torch.randn(4, 2), torch.tensor([0, 1, 0, 1]))
    assert value.ndim == 0
    assert value.item() > 0


def test_build_loss_passes_label_smoothing() -> None:
    """label_smoothing is forwarded to the loss module."""
    loss = build_loss({"name": "cross_entropy", "label_smoothing": 0.1})
    assert loss.label_smoothing == pytest.approx(0.1)


def test_build_loss_defaults_to_cross_entropy() -> None:
    """An empty config defaults to cross-entropy."""
    assert build_loss({}).__class__.__name__ == "CrossEntropyLoss"


def test_build_loss_accepts_omegaconf() -> None:
    """A Hydra config node works as input."""
    cfg = OmegaConf.create({"name": "ce", "label_smoothing": 0.0})
    loss = build_loss(cfg)
    assert loss(torch.randn(2, 2), torch.tensor([0, 1])).item() > 0


def test_build_loss_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown loss"):
        build_loss({"name": "hinge"})


def test_cross_entropy_favours_correct_prediction() -> None:
    """A confident correct prediction has lower loss than a confident wrong one."""
    labels = torch.tensor([0])
    correct = cross_entropy(torch.tensor([[10.0, -10.0]]), labels)
    wrong = cross_entropy(torch.tensor([[-10.0, 10.0]]), labels)
    assert correct < wrong
