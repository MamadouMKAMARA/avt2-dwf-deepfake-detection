"""Base clip dataset: reads precomputed tensors and yields model-ready samples.

Reads the manifest records + ``processed_root/<id>/{frames.pt, mfcc.pt}`` produced
by the preprocessing pipeline, then for each clip:

* windows the face frames to ``n_frames`` (T=30) — random window in training,
  centered (deterministic) in eval; clips shorter than T are padded by repeating
  the last frame (see :func:`select_clip_indices`);
* pads/crops the MFCC to ``time_steps`` (:func:`pad_or_crop_time`);
* applies the load-time transforms;
* maps the label to an int (``real -> 0``, ``fake -> 1``).

Yields ``{"video": (T, 3, H, W) float, "audio": (n_mfcc, time_steps) float,
"label": () long}``. The model never reads disk — the dataset does.
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from avt2_dwf.data.preprocessing.audio_features import pad_or_crop_time
from avt2_dwf.data.transforms import normalize_audio, normalize_video

_DEFAULT_LABEL_MAP = {"real": 0, "fake": 1}


def select_clip_indices(
    num_available: int, n_frames: int, *, stride: int = 1, start: int = 0
) -> list[int]:
    """Return ``n_frames`` frame indices starting at ``start`` with ``stride``.

    Indices are clamped to the last available frame, so a clip shorter than the
    requested window is padded by repeating its last frame.

    Args:
        num_available: Number of frames available in the clip.
        n_frames: Number of frames to select (T).
        stride: Step between selected frames.
        start: Index of the first selected frame.

    Returns:
        A list of ``n_frames`` indices in ``[0, num_available - 1]``.

    Raises:
        ValueError: If ``num_available < 1``.
    """
    if num_available < 1:
        raise ValueError(f"num_available must be >= 1, got {num_available}.")
    return [min(start + i * stride, num_available - 1) for i in range(n_frames)]


class ClipDataset(Dataset):
    """Dataset over precomputed clips.

    Args:
        records: Manifest rows (dicts with at least ``id`` and ``label``).
        processed_root: Directory holding ``<id>/{frames.pt, mfcc.pt}``.
        n_frames: Clip length T to window to.
        frame_stride: Stride between selected frames.
        time_steps: Fixed MFCC time length (pad/crop).
        label_map: Mapping label-value -> int (default ``{"real": 0, "fake": 1}``).
        training: If ``True``, the frame window start is random; else centered.
        video_transform / audio_transform: Callables (or ``None`` to skip).
    """

    def __init__(
        self,
        records: list[dict],
        processed_root: Path | str,
        *,
        n_frames: int = 30,
        frame_stride: int = 1,
        time_steps: int = 300,
        label_map: dict | None = None,
        training: bool = False,
        video_transform=normalize_video,
        audio_transform=normalize_audio,
    ) -> None:
        self.records = list(records)
        self.processed_root = Path(processed_root)
        self.n_frames = n_frames
        self.frame_stride = frame_stride
        self.time_steps = time_steps
        self.label_map = label_map or dict(_DEFAULT_LABEL_MAP)
        self.training = training
        self.video_transform = video_transform
        self.audio_transform = audio_transform

    def __len__(self) -> int:
        return len(self.records)

    def _clip_start(self, num_available: int) -> int:
        needed = (self.n_frames - 1) * self.frame_stride + 1
        max_start = max(0, num_available - needed)
        if self.training:
            return random.randint(0, max_start)
        return max_start // 2  # centered, deterministic

    def _to_label(self, value: object) -> int:
        if value in self.label_map:
            return self.label_map[value]
        try:
            return int(value)  # already an int-like label
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unknown label {value!r}; not in {self.label_map}.") from exc

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        clip_dir = self.processed_root / str(record["id"])
        frames = torch.load(clip_dir / "frames.pt", map_location="cpu")  # (N, 3, H, W) uint8
        mfcc = torch.load(clip_dir / "mfcc.pt", map_location="cpu")  # (n_mfcc, time)

        start = self._clip_start(frames.shape[0])
        idx = select_clip_indices(
            frames.shape[0], self.n_frames, stride=self.frame_stride, start=start
        )
        video = frames[idx]  # (T, 3, H, W)
        audio = pad_or_crop_time(mfcc, self.time_steps)  # (n_mfcc, time_steps)

        if self.video_transform is not None:
            video = self.video_transform(video)
        if self.audio_transform is not None:
            audio = self.audio_transform(audio)

        return {
            "video": video,
            "audio": audio,
            "label": torch.tensor(self._to_label(record["label"]), dtype=torch.long),
        }
