"""Unit test for the evaluation loop (Phase 12 / éval Table II)."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from avt2_dwf.evaluation.evaluator import evaluate
from avt2_dwf.models import AVT2DWF, DWF, AudioTransformer, Classifier, FaceTransformer


class _ToyEvalDataset(Dataset):
    def __init__(self, n: int = 8) -> None:
        torch.manual_seed(0)
        self.items = [
            {
                "video": torch.randn(3, 3, 8, 8),
                "audio": torch.randn(40, 50),
                "label": torch.tensor(i % 2, dtype=torch.long),
            }
            for i in range(n)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def _small_model() -> AVT2DWF:
    dim = 16
    return AVT2DWF(
        FaceTransformer(image_size=8, patch_size=4, n_frames=3, embed_dim=dim, depth=1, num_heads=4),
        AudioTransformer(n_mfcc=40, time_steps=50, patch_size=(10, 10), embed_dim=dim, depth=1, num_heads=4),
        DWF(embed_dim=dim, num_heads=4, num_layers=1),
        Classifier(in_dim=2 * dim, hidden_dim=8, num_classes=2),
    )


def test_evaluate_returns_acc_and_auc() -> None:
    loader = DataLoader(_ToyEvalDataset(), batch_size=4)
    metrics = evaluate(_small_model(), loader, "cpu")
    assert set(metrics) == {"acc", "auc", "eer", "ap", "ece"}
    for key in ("acc", "auc", "eer", "ap", "ece"):
        assert 0.0 <= metrics[key] <= 1.0


def test_evaluate_empty_loader() -> None:
    """No batches -> nan metrics (no crash)."""
    import math

    loader = DataLoader(_ToyEvalDataset(0), batch_size=4)
    metrics = evaluate(_small_model(), loader, "cpu")
    assert math.isnan(metrics["acc"]) and math.isnan(metrics["auc"])
