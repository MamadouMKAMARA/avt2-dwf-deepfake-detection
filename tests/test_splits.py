"""Unit tests for train/val/test splitting (Phase 3a)."""

from __future__ import annotations

import pytest

from avt2_dwf.data.preprocessing.balance import class_counts
from avt2_dwf.data.preprocessing.clip_source import derive_speaker
from avt2_dwf.data.splits import make_grouped_splits, make_splits


def _records() -> list[dict]:
    # 60 "real" + 40 "fake", each with a unique id
    real = [{"id": i, "label": "real"} for i in range(60)]
    fake = [{"id": 100 + i, "label": "fake"} for i in range(40)]
    return real + fake


def _grouped_records() -> list[dict]:
    """10 speakers, each with 6 real + 4 fake clips (DF-TIMIT-style ids)."""
    recs: list[dict] = []
    for s in range(10):
        spk = f"fab{s}0"
        recs += [
            {"id": f"real__vidtimit__{spk}__video__s{i}", "label": "real"} for i in range(6)
        ]
        recs += [
            {"id": f"fake__hq__deepfaketimit__{spk}__s{i}-video-fram1", "label": "fake"}
            for i in range(4)
        ]
    return recs


def _by_speaker(records: list[dict]) -> set[str]:
    return {derive_speaker(str(r["id"])) for r in records}


def test_split_ratios_and_stratification() -> None:
    """7:1:2 split preserves per-class proportions."""
    splits = make_splits(_records(), ratios=(0.7, 0.1, 0.2), seed=0)
    assert len(splits["train"]) == 70  # 42 real + 28 fake
    assert len(splits["val"]) == 10  # 6 + 4
    assert len(splits["test"]) == 20  # 12 + 8
    assert class_counts([r["label"] for r in splits["train"]]) == {"real": 42, "fake": 28}
    assert class_counts([r["label"] for r in splits["test"]]) == {"real": 12, "fake": 8}


def test_split_is_deterministic() -> None:
    """Same seed -> identical partition."""
    a = make_splits(_records(), seed=7)
    b = make_splits(_records(), seed=7)
    for name in ("train", "val", "test"):
        assert [r["id"] for r in a[name]] == [r["id"] for r in b[name]]


def test_split_is_a_partition() -> None:
    """Splits are disjoint and cover every record exactly once."""
    splits = make_splits(_records(), seed=1)
    ids = [r["id"] for s in splits.values() for r in s]
    assert len(ids) == 100
    assert len(set(ids)) == 100  # no duplicates / overlap


def test_split_bad_ratios_raises() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        make_splits(_records(), ratios=(0.7, 0.1, 0.1))


# --- grouped (anti-leakage) split -------------------------------------------------


def _grouped_splits(seed: int = 0):
    return make_grouped_splits(
        _grouped_records(),
        seed=seed,
        group_fn=lambda r: derive_speaker(str(r["id"])),
    )


def test_grouped_split_no_speaker_leak() -> None:
    """No speaker appears in more than one split (the whole point)."""
    splits = _grouped_splits()
    train, val, test = (_by_speaker(splits[n]) for n in ("train", "val", "test"))
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == {f"fab{s}0" for s in range(10)}


def test_grouped_split_is_a_partition() -> None:
    splits = _grouped_splits()
    ids = [r["id"] for s in splits.values() for r in s]
    assert len(ids) == 100
    assert len(set(ids)) == 100


def test_grouped_split_is_deterministic() -> None:
    a, b = _grouped_splits(seed=3), _grouped_splits(seed=3)
    for name in ("train", "val", "test"):
        assert [r["id"] for r in a[name]] == [r["id"] for r in b[name]]


def test_grouped_split_ratios_approx() -> None:
    """Whole groups -> ratios are approximate but in the right ballpark (70/10/20)."""
    splits = _grouped_splits()
    assert len(splits["train"]) >= 50  # ~70
    assert len(splits["test"]) >= 10  # ~20
    # every clip of a speaker stays together: split sizes are multiples of 10
    assert all(len(splits[n]) % 10 == 0 for n in ("train", "val", "test"))


def test_grouped_split_bad_ratios_raises() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        make_grouped_splits(_grouped_records(), ratios=(0.5, 0.1, 0.1), group_fn=lambda r: r["id"])



# --- guard-rails ------------------------------------------------------------------


def _single_class_groups() -> list[dict]:
    """10 speakers x 10 clips, but each speaker carries ONE label (0-4 real, 5-9 fake)."""
    return [
        {"id": f"real__vidtimit__fab{s}0__video__s{i}", "label": "real" if s < 5 else "fake"}
        for s in range(10)
        for i in range(10)
    ]


def test_grouped_split_rejects_single_class_split() -> None:
    """val = exactly one whole speaker = one class -> no AUC possible -> refused."""
    with pytest.raises(ValueError, match="2 classes"):
        make_grouped_splits(
            _single_class_groups(), seed=0, group_fn=lambda r: derive_speaker(str(r["id"]))
        )


def test_grouped_split_rejects_single_label_manifest() -> None:
    recs = [r for r in _grouped_records() if r["label"] == "real"]
    with pytest.raises(ValueError, match="2 classes"):
        make_grouped_splits(recs, seed=0, group_fn=lambda r: derive_speaker(str(r["id"])))


def test_grouped_split_rejects_empty_split() -> None:
    """2 speakers for 3 splits -> val and test stay empty -> refused."""
    recs = [r for r in _grouped_records() if derive_speaker(str(r["id"])) in {"fab00", "fab10"}]
    with pytest.raises(ValueError, match="empty"):
        make_grouped_splits(recs, seed=0, group_fn=lambda r: derive_speaker(str(r["id"])))
