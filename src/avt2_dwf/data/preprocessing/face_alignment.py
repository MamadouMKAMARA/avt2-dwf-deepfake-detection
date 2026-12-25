"""Crop, pad and resize detected faces to a fixed square tensor.

Consumes RGB frames ``(N, H, W, 3)`` plus one :class:`BoundingBox` per frame
(from :mod:`face_detection`, after :func:`interpolate_missing_boxes` so there are
no gaps) and produces a ``(N, 3, image_size, image_size)`` uint8 RGB tensor — the
format stored on disk as ``frames.pt`` (written by :mod:`pipeline`).

Design notes:
* The crop is a **square** centred on the box, expanded by ``margin``; when it
  runs past the image edge it is **zero-padded** so the aspect ratio (and the
  face's position) is preserved before resizing.
* Resizing uses ``torch.nn.functional.interpolate`` (not OpenCV) on purpose: the
  full pipeline already loads PyAV for video I/O, and importing ``cv2`` in the
  same process clashes with PyAV's bundled ffmpeg (duplicate ``libavdevice``).
* **Landmark-based alignment is not wired yet** (it needs facial landmarks that
  the detector does not currently surface); ``align=True`` raises until then.

Config: ``configs/preprocessing/default.yaml`` -> ``face`` (``margin``,
``image_size``, ``align``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from avt2_dwf.data.preprocessing.face_detection import BoundingBox

if TYPE_CHECKING:
    import torch


def compute_square_box(box: BoundingBox, margin: float) -> tuple[float, float, float, float]:
    """Return a square crop region centred on ``box``, expanded by ``margin``.

    The side length is ``max(width, height) * (1 + 2 * margin)`` so ``margin`` is
    the fraction of extra context added on *each* side.

    Args:
        box: Detected face box.
        margin: Extra-context fraction per side (e.g. ``0.2`` = +20%).

    Returns:
        ``(x1, y1, x2, y2)`` of the square region, in pixel coordinates. May
        extend outside the image (handled later by :func:`crop_to_square`).
    """
    cx = (box.x1 + box.x2) / 2
    cy = (box.y1 + box.y2) / 2
    half = max(box.width, box.height) * (1 + 2 * margin) / 2
    return (cx - half, cy - half, cx + half, cy + half)


def crop_to_square(frame: np.ndarray, region: tuple[float, float, float, float]) -> np.ndarray:
    """Crop ``frame`` to ``region``, zero-padding the part outside the image.

    Args:
        frame: ``(H, W, C)`` image array.
        region: ``(x1, y1, x2, y2)`` square region (may be out of bounds).

    Returns:
        A ``(side, side, C)`` array (``side`` derived from ``region``), with
        out-of-bounds areas filled with zeros.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = region
    side = max(int(round(max(x2 - x1, y2 - y1))), 1)
    left, top = int(round(x1)), int(round(y1))

    out = np.zeros((side, side, frame.shape[2]), dtype=frame.dtype)
    sx1, sy1 = max(left, 0), max(top, 0)
    sx2, sy2 = min(left + side, w), min(top + side, h)
    if sx2 > sx1 and sy2 > sy1:
        dx, dy = sx1 - left, sy1 - top
        out[dy : dy + (sy2 - sy1), dx : dx + (sx2 - sx1)] = frame[sy1:sy2, sx1:sx2]
    return out


def resize_face(crop: np.ndarray, image_size: int) -> torch.Tensor:
    """Resize an ``(H, W, 3)`` uint8 crop to a ``(3, image_size, image_size)`` tensor.

    Uses bilinear interpolation with antialiasing. Returns a ``uint8`` tensor.
    """
    import torch
    from torch.nn.functional import interpolate

    t = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1).unsqueeze(0).float()
    t = interpolate(
        t, size=(image_size, image_size), mode="bilinear", align_corners=False, antialias=True
    )
    return t.round().clamp(0, 255).to(torch.uint8).squeeze(0)


def align_faces(
    frames: np.ndarray,
    boxes: list[BoundingBox],
    *,
    margin: float = 0.2,
    image_size: int = 224,
    align: bool = False,
) -> torch.Tensor:
    """Crop/resize each frame's face into a ``(N, 3, image_size, image_size)`` tensor.

    Args:
        frames: ``(N, H, W, 3)`` uint8 RGB array.
        boxes: One :class:`BoundingBox` per frame (no ``None`` — interpolate first).
        margin: Extra-context fraction per side around each box.
        image_size: Output square side (paper: 224).
        align: If ``True``, apply landmark-based alignment (not implemented yet).

    Returns:
        A ``(N, 3, image_size, image_size)`` uint8 RGB tensor.

    Raises:
        NotImplementedError: If ``align`` is ``True``.
        ValueError: On length mismatch or if any box is ``None``.
    """
    import torch

    if align:
        raise NotImplementedError(
            "Landmark-based alignment is not wired yet (the detector does not "
            "surface landmarks); run with align=False."
        )
    n = len(frames)
    if len(boxes) != n:
        raise ValueError(f"frames ({n}) and boxes ({len(boxes)}) must have the same length.")
    if any(b is None for b in boxes):
        raise ValueError("boxes contains None; call interpolate_missing_boxes first.")

    faces = [
        resize_face(crop_to_square(frames[i], compute_square_box(boxes[i], margin)), image_size)
        for i in range(n)
    ]
    return torch.stack(faces)
