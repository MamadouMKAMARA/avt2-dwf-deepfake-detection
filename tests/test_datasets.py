"""Unit tests for the clip datasets (Phase 3b), on synthetic .pt fixtures."""

from __future__ import annotations

import pytest
import torch

from avt2_dwf.data.datasets.base import ClipDataset, select_clip_indices
from avt2_dwf.data.datasets.dftimit import DFTIMITDataset

# --- pure windowing logic -------------------------------------------------

def test_select_clip_indices_basic_and_stride() -> None:
    assert select_clip_indices(10, 4, stride=1, start=2) == [2, 3, 4, 5]
    assert select_clip_indices(10, 3, stride=2, start=0) == [0, 2, 4]


def test_select_clip_indices_clamps_short_clip() -> None:
    """A clip shorter than the window repeats its last frame."""
    assert select_clip_indices(3, 5, stride=1, start=0) == [0, 1, 2, 2, 2]


def test_select_clip_indices_rejects_empty() -> None:
    with pytest.raises(ValueError, match="num_available"):
        select_clip_indices(0, 4)


# --- dataset over synthetic fixtures --------------------------------------

def _make_clip(root, clip_id: str, *, n: int, label: str, n_mfcc: int = 40, time: int = 120):
    """Write synthetic frames.pt/mfcc.pt and return a manifest record."""
    clip_dir = root / clip_id
    clip_dir.mkdir(parents=True)
    frames = torch.zeros((n, 3, 16, 16), dtype=torch.uint8)
    for i in range(n):
        frames[i] = i  # frame t filled with value t (to check ordering)
    torch.save(frames, clip_dir / "frames.pt")
    torch.save(torch.randn(n_mfcc, time), clip_dir / "mfcc.pt")
    return {"id": clip_id, "label": label}


@pytest.fixture
def dataset_root(tmp_path):
    records = [
        _make_clip(tmp_path, "real__a", n=50, label="real"),   # longer than T
        _make_clip(tmp_path, "fake__b", n=12, label="fake"),   # shorter than T=30
    ]
    return tmp_path, records


def test_dataset_item_shapes_and_label(dataset_root) -> None:
    """An item has the right shapes, dtypes and mapped label."""
    root, records = dataset_root
    ds = ClipDataset(records, root, n_frames=30, time_steps=100, training=False)
    assert len(ds) == 2

    item = ds[0]  # the "real" clip
    assert item["video"].shape == (30, 3, 16, 16)
    assert item["video"].dtype == torch.float32
    assert item["audio"].shape == (40, 100)  # padded/cropped to time_steps
    assert item["label"].item() == 0  # real -> 0

    assert ds[1]["label"].item() == 1  # fake -> 1


def test_dataset_pads_short_clip(dataset_root) -> None:
    """A 12-frame clip still yields 30 frames (last repeated)."""
    root, records = dataset_root
    ds = ClipDataset(records, root, n_frames=30, time_steps=100, training=False)
    assert ds[1]["video"].shape[0] == 30


def test_dataset_eval_is_deterministic(dataset_root) -> None:
    """In eval mode the window is centered and stable across calls."""
    root, records = dataset_root
    ds = ClipDataset(
        records, root, n_frames=30, time_steps=100, training=False, video_transform=None
    )
    assert torch.equal(ds[0]["video"], ds[0]["video"])


def test_dataset_windows_chronologically_no_transform(dataset_root) -> None:
    """Without transform, the windowed frames keep increasing frame values."""
    root, records = dataset_root
    ds = ClipDataset(
        records, root, n_frames=10, frame_stride=1, time_steps=50,
        training=False, video_transform=None,
    )
    video = ds[0]["video"]  # (10, 3, 16, 16) uint8, values = frame index
    first_pixels = video[:, 0, 0, 0].tolist()
    assert first_pixels == sorted(first_pixels)  # chronological, non-decreasing


def test_dftimit_subclass(dataset_root) -> None:
    """DFTIMITDataset behaves like the base dataset."""
    root, records = dataset_root
    ds = DFTIMITDataset(records, root, n_frames=30, time_steps=80, training=False)
    assert ds[0]["audio"].shape == (40, 80)
