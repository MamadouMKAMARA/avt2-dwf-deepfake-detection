"""Unit tests for the classification head (Phase 8)."""

from __future__ import annotations

import pytest
import torch

from avt2_dwf.models.classifier import Classifier


def test_classifier_output_shape() -> None:
    """Maps (B, in_dim) to (B, num_classes)."""
    head = Classifier(in_dim=32, hidden_dim=16, num_classes=2)
    assert head(torch.randn(4, 32)).shape == (4, 2)


def test_classifier_num_classes() -> None:
    """num_classes controls the output width."""
    head = Classifier(in_dim=32, hidden_dim=16, num_classes=5)
    assert head(torch.randn(2, 32)).shape == (2, 5)


def test_classifier_validates_input() -> None:
    """A mismatched input dimension is rejected."""
    head = Classifier(in_dim=32, hidden_dim=16)
    with pytest.raises(ValueError, match="Expected"):
        head(torch.randn(2, 16))


def test_classifier_is_differentiable() -> None:
    """Gradients flow without NaNs."""
    head = Classifier(in_dim=32, hidden_dim=16)
    head(torch.randn(2, 32)).sum().backward()
    first = head.net[0]
    assert first.weight.grad is not None
    assert not torch.isnan(first.weight.grad).any()
