"""Visualization helpers for the validation notebooks (02 face crops / 03 MFCC).

Kept in ``src`` (not in the notebooks) per the project rule: notebooks import
from ``src`` and only orchestrate/visualise. These helpers load a *processed*
clip (the tensors written by the preprocessing pipeline) and render them with
matplotlib for a quick visual sanity check of the pipeline output.

``matplotlib`` is an optional (``dev``) dependency — imported lazily so the rest
of the package works without it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def load_processed_clip(
    processed_root: Path | str, clip_id: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a preprocessed clip's tensors from ``processed_root/clip_id``.

    Args:
        processed_root: Directory holding the processed dataset (one subdir per clip).
        clip_id: The clip identifier (subdirectory name).

    Returns:
        ``(frames, mfcc)`` where ``frames`` is ``(N, 3, H, W)`` uint8 and ``mfcc``
        is ``(n_mfcc, time)`` float, exactly as saved by the pipeline.

    Raises:
        FileNotFoundError: If either tensor file is missing.
    """
    clip_dir = Path(processed_root) / clip_id
    frames_path = clip_dir / "frames.pt"
    mfcc_path = clip_dir / "mfcc.pt"
    for path in (frames_path, mfcc_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run scripts/preprocess.py first.")
    return torch.load(frames_path), torch.load(mfcc_path)


def show_face_grid(
    frames: torch.Tensor,
    *,
    max_frames: int = 30,
    ncols: int = 6,
    title: str | None = None,
) -> Figure:
    """Plot a grid of the aligned face crops (visual check of detection/alignment).

    Args:
        frames: ``(N, 3, H, W)`` uint8 RGB tensor (pipeline output).
        max_frames: Maximum number of frames to display (the first ``max_frames``).
        ncols: Number of columns in the grid.
        title: Optional figure title.

    Returns:
        The matplotlib ``Figure``.

    Raises:
        ValueError: If ``frames`` is not a 4-D ``(N, 3, H, W)`` tensor.
    """
    import matplotlib.pyplot as plt

    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"Expected (N, 3, H, W) frames, got {tuple(frames.shape)}.")

    n = min(int(max_frames), frames.shape[0])
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.6, nrows * 1.6))
    for i, ax in enumerate(fig.axes):
        if i < n:
            # (3, H, W) uint8 -> (H, W, 3) for imshow.
            ax.imshow(frames[i].permute(1, 2, 0).to(torch.uint8).numpy())
            ax.set_title(str(i), fontsize=7)
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def show_mfcc(
    mfcc: torch.Tensor,
    *,
    sample_rate: int = 16000,
    hop_length: int = 64,
    title: str | None = None,
) -> Figure:
    """Plot the MFCC features as a heatmap (visual check of the audio branch).

    Args:
        mfcc: ``(n_mfcc, time)`` float tensor (pipeline output).
        sample_rate: Audio sample rate, for the time axis in seconds.
        hop_length: MFCC hop length in samples, for the time axis in seconds.
        title: Optional figure title.

    Returns:
        The matplotlib ``Figure``.

    Raises:
        ValueError: If ``mfcc`` is not a 2-D ``(n_mfcc, time)`` tensor.
    """
    import matplotlib.pyplot as plt

    if mfcc.ndim != 2:
        raise ValueError(f"Expected (n_mfcc, time) MFCC, got {tuple(mfcc.shape)}.")

    n_mfcc, n_time = mfcc.shape
    duration = n_time * hop_length / sample_rate
    fig, ax = plt.subplots(figsize=(8, 3))
    im = ax.imshow(
        mfcc.float().numpy(),
        origin="lower",
        aspect="auto",
        extent=(0.0, duration, 0.0, float(n_mfcc)),
        cmap="viridis",
    )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("MFCC coefficient")
    fig.colorbar(im, ax=ax, label="amplitude")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig
