"""Reproducible class rebalancing by undersampling.

Deepfake datasets are heavily imbalanced (many more fake than real). The paper
rebalances real/fake (Table I; e.g. a 1:1 test set). This module operates at the
**manifest level** — on labels / metadata records, never on the media tensors —
so it stays pure and cheap to test.

What is implemented: deterministic **undersampling** of the majority class(es) to
a target ratio. What is **not** implemented yet: augmenting the real class with
external clips (VidTIMIT / VoxCeleb2), which needs those datasets and the exact
per-dataset counts of Table I

Wiring: the Phase-3 dataset/split code calls these with ``ratio=1.0`` when a
split's ``balance_*`` flag is set (see ``configs/data/*.yaml``) and
``seed=cfg.seed`` for reproducibility.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np


def class_counts(labels: Sequence[Hashable]) -> dict[Hashable, int]:
    """Return a ``{label: count}`` mapping, preserving first-seen order."""
    counts: dict[Hashable, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts


def balance_indices(
    labels: Sequence[Hashable], *, ratio: float = 1.0, seed: int = 0
) -> list[int]:
    """Return the indices to keep so each class is capped relative to the smallest.

    Each class is undersampled to at most ``round(ratio * min_count)`` items,
    where ``min_count`` is the size of the rarest class. For a binary problem and
    ``ratio=1.0`` this yields an exact 1:1 balance. Selection within a class is
    random but deterministic for a given ``seed``.

    Args:
        labels: Per-sample class labels (any hashable values).
        ratio: Target ``majority:minority`` cap (e.g. ``1.0`` = 1:1, ``2.0`` = 2:1).
        seed: Seed for the (reproducible) random subsampling.

    Returns:
        Sorted list of kept indices into ``labels``.

    Raises:
        ValueError: If ``ratio <= 0``.
    """
    if ratio <= 0:
        raise ValueError(f"ratio must be > 0, got {ratio}.")

    labels = list(labels)
    if not labels:
        return []

    by_label: dict[Hashable, list[int]] = {}
    for i, label in enumerate(labels):
        by_label.setdefault(label, []).append(i)

    min_count = min(len(idx) for idx in by_label.values())
    cap = max(1, round(ratio * min_count))
    rng = np.random.default_rng(seed)

    kept: list[int] = []
    for idx in by_label.values():
        if len(idx) > cap:
            chosen = rng.choice(len(idx), size=cap, replace=False)
            kept.extend(idx[j] for j in chosen.tolist())
        else:
            kept.extend(idx)
    return sorted(kept)


def balance_records(
    records: Sequence[dict],
    *,
    label_key: str = "label",
    ratio: float = 1.0,
    seed: int = 0,
) -> list[dict]:
    """Undersample a list of manifest records, preserving their original order.

    Args:
        records: Manifest rows (e.g. ``{"id": ..., "label": ...}`` dicts).
        label_key: Key holding the class label in each record.
        ratio: Target ``majority:minority`` cap (see :func:`balance_indices`).
        seed: Seed for reproducible subsampling.

    Returns:
        The kept records, in their original order.
    """
    records = list(records)
    labels = [record[label_key] for record in records]
    keep = set(balance_indices(labels, ratio=ratio, seed=seed))
    return [record for i, record in enumerate(records) if i in keep]
