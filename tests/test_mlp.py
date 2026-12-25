"""Unit tests for the MLP / FFN block (Phase 5)."""

from __future__ import annotations

import torch

from avt2_dwf.models.components.mlp import MLP


def test_mlp_preserves_shape_by_default() -> None:
    """With default features, the MLP maps (B, N, D) -> (B, N, D)."""
    mlp = MLP(16, hidden_features=64)
    assert mlp(torch.randn(2, 5, 16)).shape == (2, 5, 16)
    assert mlp.fc1.out_features == 64


def test_mlp_hidden_defaults_to_in_features() -> None:
    """Omitting hidden_features falls back to in_features."""
    mlp = MLP(16)
    assert mlp.fc1.out_features == 16


def test_mlp_out_features_override() -> None:
    """out_features changes only the final dimension."""
    mlp = MLP(16, hidden_features=32, out_features=8)
    assert mlp(torch.randn(2, 5, 16)).shape == (2, 5, 8)


def test_mlp_is_differentiable() -> None:
    """Gradients flow to both linear layers without NaNs."""
    mlp = MLP(16, hidden_features=32)
    mlp(torch.randn(2, 5, 16)).sum().backward()
    for layer in (mlp.fc1, mlp.fc2):
        assert layer.weight.grad is not None
        assert not torch.isnan(layer.weight.grad).any()
