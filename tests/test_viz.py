"""Smoke tests for the validation-notebook helpers (utils/viz.py).

Use the non-interactive Agg backend so the figures render without a display.
"""

from __future__ import annotations

import matplotlib
import pytest
import torch

matplotlib.use("Agg")

from avt2_dwf.utils.viz import load_processed_clip, show_face_grid, show_mfcc  # noqa: E402


def test_load_processed_clip(tmp_path) -> None:
    clip_dir = tmp_path / "real__vidtimit__fadg0__video__sa1"
    clip_dir.mkdir(parents=True)
    frames = torch.zeros((5, 3, 16, 16), dtype=torch.uint8)
    mfcc = torch.randn(40, 60)
    torch.save(frames, clip_dir / "frames.pt")
    torch.save(mfcc, clip_dir / "mfcc.pt")

    loaded_frames, loaded_mfcc = load_processed_clip(tmp_path, clip_dir.name)
    assert loaded_frames.shape == (5, 3, 16, 16)
    assert loaded_mfcc.shape == (40, 60)


def test_load_processed_clip_missing(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Run scripts/preprocess.py"):
        load_processed_clip(tmp_path, "does_not_exist")


def test_show_face_grid_returns_figure() -> None:
    frames = torch.randint(0, 256, (12, 3, 32, 32), dtype=torch.uint8)
    fig = show_face_grid(frames, max_frames=8, ncols=4, title="faces")
    # 8 frames over 4 columns -> 2 rows -> 8 axes.
    assert len(fig.axes) == 8


def test_show_face_grid_bad_shape() -> None:
    with pytest.raises(ValueError, match="N, 3, H, W"):
        show_face_grid(torch.zeros(10, 16, 16))


def test_show_mfcc_returns_figure() -> None:
    fig = show_mfcc(torch.randn(40, 100), title="mfcc")
    assert len(fig.axes) >= 1  # main axis (+ colorbar)


def test_show_mfcc_bad_shape() -> None:
    with pytest.raises(ValueError, match="n_mfcc, time"):
        show_mfcc(torch.randn(2, 3, 4))
