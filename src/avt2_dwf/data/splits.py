"""Train/val/test splitting of the dataset manifest (paper section III.A: 7:1:2).

Operates on manifest **records** (list of dicts from ``metadata.csv``), not on the
media tensors — pure and cheap to test. Class **balancing** of the test set
(1:1) is applied separately at DataLoader build time via
:func:`avt2_dwf.data.preprocessing.balance.balance_records`.

Two strategies are available:

* :func:`make_splits` — **stratified by label** (class proportions preserved),
  deterministic for a given ``seed``. ⚠️ It does *not* prevent the same speaker
  appearing in both train and test (speaker leakage → optimistic metrics on
  DF-TIMIT). Kept for comparison.
* :func:`make_grouped_splits` — **grouped by identity** (e.g. speaker): all
  records sharing a group go to the same split, removing speaker leakage. This
  is the honest split for DF-TIMIT.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

_SPLIT_NAMES = ("train", "val", "test")


def make_splits(
    records: Sequence[dict],
    *,
    ratios: tuple[float, float, float] = (0.7, 0.1, 0.2),
    seed: int = 0,
    label_key: str = "label",
) -> dict[str, list[dict]]:
    """Partition ``records`` into train/val/test, stratified by label.

    Args:
        records: Manifest rows (each a dict with at least ``label_key``).
        ratios: ``(train, val, test)`` fractions; must sum to 1.
        seed: Seed for the deterministic shuffle.
        label_key: Key holding the class label.

    Returns:
        ``{"train": [...], "val": [...], "test": [...]}`` (lists of records).

    Raises:
        ValueError: If ``ratios`` does not sum to 1.
    """
    train_r, val_r, test_r = ratios
    if abs(train_r + val_r + test_r - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1, got {ratios} (sum={sum(ratios)}).")

    by_label: dict[object, list[dict]] = {}
    for record in records:
        by_label.setdefault(record[label_key], []).append(record)

    rng = random.Random(seed)
    out: dict[str, list[dict]] = {name: [] for name in _SPLIT_NAMES}
    for recs in by_label.values():
        shuffled = recs[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(round(n * train_r))
        n_val = int(round(n * val_r))
        out["train"].extend(shuffled[:n_train])
        out["val"].extend(shuffled[n_train : n_train + n_val])
        out["test"].extend(shuffled[n_train + n_val :])
    return out


def connected_group_fn(
    records: Sequence[dict], identities_fn: Callable[[dict], set[str]]
) -> Callable[[dict], str]:
    """Group function whose groups are the connected components of the identities.

    Two records that share an identity, directly or through a chain of records, get the same
    group, so a grouped split never separates linked identities (e.g. the source and the target
    of a fake). A record with no identity is its own group (``id``).

    Args:
        records: All the manifest rows (the components need the whole manifest).
        identities_fn: Record -> identities it names.

    Returns:
        Record -> group key (the smallest identity of its component).
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for record in records:
        first, *rest = sorted(identities_fn(record)) or [None]
        if first is None:
            continue
        for other in rest:
            ra, rb = find(first), find(other)
            parent[max(ra, rb)] = min(ra, rb)
        find(first)

    def group(record: dict) -> str:
        identities = sorted(identities_fn(record))
        return find(identities[0]) if identities else str(record["id"])

    return group


def make_grouped_splits(
    records: Sequence[dict],
    *,
    ratios: tuple[float, float, float] = (0.7, 0.1, 0.2),
    seed: int = 0,
    group_fn: Callable[[dict], object],
    label_key: str = "label",
) -> dict[str, list[dict]]:
    """Partition ``records`` so that **no group spans two splits** (anti-leakage).

    Records sharing a ``group_fn`` value (e.g. the same DF-TIMIT speaker) are
    always assigned to the same split. Whole groups are placed greedily, in a
    seeded random order, to approximately match ``ratios`` at the record level.

    Unlike :func:`make_splits`, this does **not** stratify by label (a group
    typically carries mixed labels — on DF-TIMIT a speaker has both genuine and
    deepfaked clips). The test set is re-balanced 1:1 at DataLoader build time.

    Args:
        records: Manifest rows (each a dict).
        ratios: ``(train, val, test)`` fractions; must sum to 1.
        seed: Seed for the deterministic group shuffle.
        group_fn: Maps a record to its group key (e.g. speaker code).
        label_key: Key holding the class label (guard-rail check only).

    Returns:
        ``{"train": [...], "val": [...], "test": [...]}`` (lists of records).

    Raises:
        ValueError: If ``ratios`` does not sum to 1, or if a split ends up empty or
            with fewer than 2 classes (AUC undefined; whole groups can starve a split).
    """
    train_r, val_r, test_r = ratios
    if abs(train_r + val_r + test_r - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1, got {ratios} (sum={sum(ratios)}).")

    groups: dict[object, list[dict]] = {}
    for record in records:
        groups.setdefault(group_fn(record), []).append(record)

    keys = list(groups)
    random.Random(seed).shuffle(keys)

    n_total = len(records)
    n_train = int(round(n_total * train_r))
    n_val = int(round(n_total * val_r))

    out: dict[str, list[dict]] = {name: [] for name in _SPLIT_NAMES}
    for key in keys:
        members = groups[key]
        if len(out["train"]) < n_train:
            out["train"].extend(members)
        elif len(out["val"]) < n_val:
            out["val"].extend(members)
        else:
            out["test"].extend(members)
    _check_splits(out, label_key)
    return out


def _check_splits(splits: dict[str, list[dict]], label_key: str) -> None:
    """Refuse an empty split or a split with fewer than 2 classes (guard-rail)."""
    for name in _SPLIT_NAMES:
        records = splits[name]
        if not records:
            raise ValueError(f"Grouped split {name!r} is empty: too few groups for the ratios.")
        labels = {r[label_key] for r in records}
        if len(labels) < 2:
            raise ValueError(
                f"Grouped split {name!r} has fewer than 2 classes ({sorted(map(str, labels))}): "
                "metrics such as AUC are undefined. Change the seed or the ratios."
            )
