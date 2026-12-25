"""Unit tests for avt2_dwf.data.preprocessing.face_alignment.

The crop geometry (square box computation, padded cropping) is tested with pure
numpy. The resize/stack path needs torch and is guarded by
``pytest.importorskip("torch")``.
"""

from __future__ import annotations

import numpy as np
import pytest

from avt2_dwf.data.preprocessing.face_alignment import (
    align_faces,
    compute_square_box,
    crop_to_square,
    resize_face,
)
from avt2_dwf.data.preprocessing.face_detection import BoundingBox


def test_compute_square_box_no_margin() -> None:
    """A square box with margin 0 maps to itself; centre is preserved."""
    box = BoundingBox(10, 10, 30, 30)
    assert compute_square_box(box, margin=0.0) == (10, 10, 30, 30)


def test_compute_square_box_with_margin_and_nonsquare() -> None:
    """Side uses the larger dimension and expands by margin on each side."""
    # width=20, height=40, centre=(10, 20); side = 40 * (1 + 2*0.0) = 40
    box = BoundingBox(0, 0, 20, 40)
    assert compute_square_box(box, margin=0.0) == (-10, 0, 30, 40)
    # margin 0.5 -> side = 20 * 2 = 40 for a 20x20 box
    sq = compute_square_box(BoundingBox(10, 10, 30, 30), margin=0.5)
    assert sq == (0, 0, 40, 40)


def test_crop_to_square_fully_inside() -> None:
    """An in-bounds region returns the exact slice, shape (side, side, C)."""
    frame = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)
    out = crop_to_square(frame, (2, 2, 6, 6))
    assert out.shape == (4, 4, 3)
    np.testing.assert_array_equal(out, frame[2:6, 2:6])


def test_crop_to_square_pads_out_of_bounds() -> None:
    """A region overhanging the top-left is zero-padded; in-bounds pixels kept."""
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    frame[0:2, 0:2] = 200
    out = crop_to_square(frame, (-2, -2, 2, 2))  # side 4, left/top = -2
    assert out.shape == (4, 4, 3)
    np.testing.assert_array_equal(out[2:4, 2:4], 200)  # frame[0:2,0:2] landed here
    np.testing.assert_array_equal(out[0:2, :], 0)  # padded region is zero


def test_resize_face_shape_and_dtype() -> None:
    """resize_face yields a (3, S, S) uint8 tensor; uniform input stays uniform."""
    pytest.importorskip("torch")
    crop = np.full((40, 40, 3), 100, dtype=np.uint8)
    out = resize_face(crop, image_size=224)
    assert tuple(out.shape) == (3, 224, 224)
    assert str(out.dtype) == "torch.uint8"
    assert (out == 100).all()


def test_align_faces_output_shape() -> None:
    """align_faces stacks per-frame crops into (N, 3, S, S) uint8."""
    pytest.importorskip("torch")
    frames = np.zeros((3, 100, 100, 3), dtype=np.uint8)
    boxes = [BoundingBox(20, 20, 60, 60)] * 3
    out = align_faces(frames, boxes, margin=0.2, image_size=224)
    assert tuple(out.shape) == (3, 3, 224, 224)
    assert str(out.dtype) == "torch.uint8"


def test_align_faces_length_mismatch_raises() -> None:
    """Mismatched frames/boxes lengths raise ValueError."""
    pytest.importorskip("torch")
    frames = np.zeros((3, 50, 50, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="same length"):
        align_faces(frames, [BoundingBox(0, 0, 10, 10)])


def test_align_faces_none_box_raises() -> None:
    """A None box (uninterpolated) raises with a helpful message."""
    pytest.importorskip("torch")
    frames = np.zeros((2, 50, 50, 3), dtype=np.uint8)
    boxes = [BoundingBox(0, 0, 10, 10), None]
    with pytest.raises(ValueError, match="interpolate_missing_boxes"):
        align_faces(frames, boxes)


def test_align_faces_align_true_not_implemented() -> None:
    """Requesting alignment raises NotImplementedError until it is wired."""
    pytest.importorskip("torch")
    frames = np.zeros((1, 50, 50, 3), dtype=np.uint8)
    with pytest.raises(NotImplementedError, match="alignment"):
        align_faces(frames, [BoundingBox(0, 0, 10, 10)], align=True)
