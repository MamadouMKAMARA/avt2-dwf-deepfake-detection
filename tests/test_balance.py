"""Unit tests for avt2_dwf.data.preprocessing.balance (pure, no heavy deps)."""

from __future__ import annotations

import pytest

from avt2_dwf.data.preprocessing.balance import (
    balance_indices,
    balance_records,
    class_counts,
)


def test_class_counts() -> None:
    """class_counts tallies each label."""
    assert class_counts(["real", "fake", "fake", "real", "fake"]) == {"real": 2, "fake": 3}


def test_balance_indices_binary_1to1() -> None:
    """A 10:3 split is undersampled to an exact 1:1 balance."""
    labels = [0] * 10 + [1] * 3
    kept = balance_indices(labels, ratio=1.0, seed=42)
    assert len(kept) == 6
    kept_labels = [labels[i] for i in kept]
    assert class_counts(kept_labels) == {0: 3, 1: 3}


def test_balance_indices_keeps_all_minority() -> None:
    """Every minority-class index survives undersampling."""
    labels = [0] * 10 + [1] * 3
    kept = set(balance_indices(labels, ratio=1.0, seed=1))
    minority = {i for i, lab in enumerate(labels) if lab == 1}
    assert minority.issubset(kept)


def test_balance_indices_ratio_two() -> None:
    """ratio=2 caps the majority at twice the minority count."""
    labels = [0] * 10 + [1] * 3
    kept = balance_indices(labels, ratio=2.0, seed=0)
    counts = class_counts([labels[i] for i in kept])
    assert counts == {0: 6, 1: 3}


def test_balance_indices_is_deterministic() -> None:
    """Same seed -> identical selection; result is sorted."""
    labels = [0] * 20 + [1] * 5
    a = balance_indices(labels, seed=7)
    b = balance_indices(labels, seed=7)
    assert a == b
    assert a == sorted(a)


def test_balance_indices_empty_and_single_class() -> None:
    """Edge cases: empty input and a single class."""
    assert balance_indices([]) == []
    assert balance_indices([1, 1, 1, 1]) == [0, 1, 2, 3]


def test_balance_indices_bad_ratio_raises() -> None:
    """A non-positive ratio is rejected."""
    with pytest.raises(ValueError, match="ratio must be > 0"):
        balance_indices([0, 1], ratio=0.0)


def test_balance_records_preserves_order_and_balances() -> None:
    """balance_records filters dict rows, keeping original order."""
    records = [{"id": i, "label": "fake"} for i in range(5)]
    records += [{"id": 100 + i, "label": "real"} for i in range(2)]
    out = balance_records(records, label_key="label", ratio=1.0, seed=3)
    assert class_counts([r["label"] for r in out]) == {"fake": 2, "real": 2}
    ids = [r["id"] for r in out]
    assert ids == sorted(ids)  # original order preserved
