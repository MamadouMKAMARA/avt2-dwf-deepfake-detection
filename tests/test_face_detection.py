"""Unit tests for avt2_dwf.data.preprocessing.face_detection.

The pure logic (BoundingBox geometry, largest-face selection, interpolation of
missing detections, name validation) is tested without any backend. The real
MTCNN path is covered by an integration test guarded by
``pytest.importorskip("facenet_pytorch")`` — it runs the actual detector on
noise frames and checks the output contract (length, types, graceful no-face).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from avt2_dwf.data.preprocessing.face_detection import (
    BoundingBox,
    FaceDetector,
    available_detectors,
    interpolate_missing_boxes,
    select_largest,
)


def _s3fd_weights_cached() -> bool:
    """True if a complete S3FD checkpoint is already in the torch hub cache."""
    checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    return any(path.stat().st_size > 0 for path in checkpoints.glob("s3fd-*.pth"))


def test_boundingbox_geometry() -> None:
    """width/height/area derive from the corners; clip clamps to bounds."""
    box = BoundingBox(x1=10, y1=20, x2=40, y2=60, score=0.8)
    assert box.width == 30
    assert box.height == 40
    assert box.area == 1200

    clipped = BoundingBox(x1=-5, y1=-5, x2=100, y2=100).clip(width=50, height=80)
    assert (clipped.x1, clipped.y1, clipped.x2, clipped.y2) == (0, 0, 50, 80)


def test_select_largest() -> None:
    """select_largest returns the biggest box by area, None on empty."""
    small = BoundingBox(0, 0, 10, 10)
    big = BoundingBox(0, 0, 30, 30)
    assert select_largest([small, big, small]) is big
    assert select_largest([]) is None


def test_interpolate_missing_boxes_interior_gap() -> None:
    """An interior None is linearly interpolated between its neighbours."""
    a = BoundingBox(0, 0, 10, 10, score=0.9)
    c = BoundingBox(20, 20, 30, 30, score=0.7)
    out = interpolate_missing_boxes([a, None, c])
    assert len(out) == 3
    mid = out[1]
    assert mid.x1 == pytest.approx(10)
    assert mid.y2 == pytest.approx(20)
    assert mid.score == pytest.approx(0.7)  # min of the two neighbours


def test_interpolate_missing_boxes_holds_ends() -> None:
    """Leading/trailing None hold the nearest known box constant."""
    b = BoundingBox(5, 5, 15, 15)
    out = interpolate_missing_boxes([None, None, b, None])
    assert out[0] is b and out[1] is b and out[3] is b


def test_interpolate_missing_boxes_all_none_raises() -> None:
    """All-None input cannot be interpolated."""
    with pytest.raises(ValueError, match="No face detected"):
        interpolate_missing_boxes([None, None, None])


def test_available_detectors_returns_known_subset() -> None:
    """available_detectors only ever reports implemented backends."""
    detectors = available_detectors()
    assert isinstance(detectors, list)
    assert set(detectors).issubset({"s3fd", "mtcnn"})


def test_facedetector_unknown_detector_raises() -> None:
    """An unrecognised detector name raises ValueError."""
    with pytest.raises(ValueError, match="Unknown detector"):
        FaceDetector(detector="dlib")


def test_facedetector_unimplemented_detector_raises() -> None:
    """A recognised-but-unimplemented detector raises ImportError."""
    with pytest.raises(ImportError, match="not implemented"):
        FaceDetector(detector="retinaface")


def test_mtcnn_integration_graceful_on_noise() -> None:
    """Real MTCNN over noise frames: correct length/types, no crash."""
    pytest.importorskip("facenet_pytorch")
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(4, 160, 160, 3), dtype=np.uint8)

    detector = FaceDetector(detector="mtcnn", device="cpu")
    per_frame = detector.detect_video(frames)

    assert len(per_frame) == 4
    assert all(b is None or isinstance(b, BoundingBox) for b in per_frame)
    assert isinstance(detector.detect_frame(frames[0]), list)


def test_s3fd_integration_graceful_on_noise() -> None:
    """Real S3FD over noise frames: correct length/types, no crash.

    The weights (~90 MB) are never downloaded by the test suite: the test runs only
    when they are already in the torch hub cache, or when AVT2_ALLOW_DOWNLOAD=1.
    """
    pytest.importorskip("face_alignment")
    if not _s3fd_weights_cached() and os.environ.get("AVT2_ALLOW_DOWNLOAD") != "1":
        pytest.skip("S3FD weights not cached; set AVT2_ALLOW_DOWNLOAD=1 to fetch them")
    try:
        detector = FaceDetector(detector="s3fd", device="cpu")
    except Exception as exc:  # noqa: BLE001 - skip if weights can't be fetched
        pytest.skip(f"S3FD weights unavailable: {exc}")

    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(3, 160, 160, 3), dtype=np.uint8)
    per_frame = detector.detect_video(frames)

    assert len(per_frame) == 3
    assert all(b is None or isinstance(b, BoundingBox) for b in per_frame)
