"""Detect the primary face in each video frame.

Consumes RGB frames (e.g. the ``frames`` array from :mod:`video_io`) and returns
one bounding box per frame — the *largest* detected face, or ``None`` when no
face is found. Cropping/resizing/aligning to 224x224 lives in ``face_alignment``;
the policy for missing detections (skip vs interpolate) is left to the caller
(helper :func:`interpolate_missing_boxes` is provided).

Two backends, imported lazily: **S3FD** (the paper's detector, via the
``face-alignment`` package — the default) and **MTCNN** (``facenet-pytorch``,
fallback). Importing this module never requires the optional dependencies; the
S3FD weights are downloaded on first use to the torch hub cache.

Config: ``configs/preprocessing/default.yaml`` -> ``face`` (``detector``,
``min_confidence`` consumed here; ``margin``/``image_size`` by ``face_alignment``).
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass

import numpy as np

# Detector priority for detector="auto": prefer the paper's S3FD if it ever
# becomes available, then retinaface, then the MTCNN fallback we actually ship.
_DETECTOR_PRIORITY = ("s3fd", "retinaface", "mtcnn")
# Logical detector name -> importable module used to probe availability.
# Only detectors we actually implement appear here.
_DETECTOR_IMPORT = {"s3fd": "face_alignment", "mtcnn": "facenet_pytorch"}


@dataclass(frozen=True)
class BoundingBox:
    """An axis-aligned face box in pixel coordinates.

    Attributes:
        x1: Left edge.
        y1: Top edge.
        x2: Right edge.
        y2: Bottom edge.
        score: Detector confidence in ``[0, 1]`` (``1.0`` when unknown).
    """

    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0

    @property
    def width(self) -> float:
        """Box width (clamped at 0)."""
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        """Box height (clamped at 0)."""
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        """Box area in pixels squared."""
        return self.width * self.height

    def clip(self, width: int, height: int) -> BoundingBox:
        """Return a copy clamped to the image bounds ``[0, width] x [0, height]``."""
        return BoundingBox(
            x1=float(np.clip(self.x1, 0, width)),
            y1=float(np.clip(self.y1, 0, height)),
            x2=float(np.clip(self.x2, 0, width)),
            y2=float(np.clip(self.y2, 0, height)),
            score=self.score,
        )


def available_detectors() -> list[str]:
    """Return the face detectors usable in this environment, in priority order."""
    return [
        name
        for name in _DETECTOR_PRIORITY
        if name in _DETECTOR_IMPORT
        and importlib.util.find_spec(_DETECTOR_IMPORT[name]) is not None
    ]


def select_largest(boxes: list[BoundingBox]) -> BoundingBox | None:
    """Return the largest-area box, or ``None`` if the list is empty."""
    return max(boxes, key=lambda b: b.area, default=None)


def interpolate_missing_boxes(boxes: list[BoundingBox | None]) -> list[BoundingBox]:
    """Fill ``None`` entries by linear interpolation between known neighbours.

    Interior gaps are interpolated linearly; leading/trailing gaps hold the
    nearest known box constant.

    Args:
        boxes: Per-frame boxes, with ``None`` where no face was detected.

    Returns:
        A list of the same length with every entry a :class:`BoundingBox`.

    Raises:
        ValueError: If every entry is ``None`` (no face detected anywhere).
    """
    known = [i for i, b in enumerate(boxes) if b is not None]
    if not known:
        raise ValueError("No face detected in any frame; cannot interpolate.")

    result: list[BoundingBox] = []
    for i, box in enumerate(boxes):
        if box is not None:
            result.append(box)
            continue
        prev = max((k for k in known if k < i), default=None)
        nxt = min((k for k in known if k > i), default=None)
        if prev is None:
            result.append(boxes[nxt])  # nxt is guaranteed valid here
        elif nxt is None:
            result.append(boxes[prev])
        else:
            t = (i - prev) / (nxt - prev)
            a, b = boxes[prev], boxes[nxt]
            result.append(
                BoundingBox(
                    x1=a.x1 + t * (b.x1 - a.x1),
                    y1=a.y1 + t * (b.y1 - a.y1),
                    x2=a.x2 + t * (b.x2 - a.x2),
                    y2=a.y2 + t * (b.y2 - a.y2),
                    score=min(a.score, b.score),
                )
            )
    return result


class FaceDetector:
    """Detect faces in frames using a configurable backend.

    The underlying detector model is loaded once at construction and reused
    across frames.

    Args:
        detector: ``"mtcnn"`` (shipped), ``"s3fd"``/``"retinaface"`` (recognised
            but not implemented), or ``"auto"`` (first available backend).
        device: Torch device string for the detector (e.g. ``"cpu"``, ``"cuda"``).
        min_confidence: Drop detections whose probability is below this value.

    Raises:
        ValueError: If ``detector`` is not a recognised name.
        ImportError: If the resolved detector is not installed/implemented.
    """

    def __init__(
        self,
        detector: str = "auto",
        *,
        device: str = "cpu",
        min_confidence: float = 0.9,
    ) -> None:
        self.detector = self._resolve(detector)
        self.device = device
        self.min_confidence = min_confidence
        self._model = self._build_model()

    @staticmethod
    def _resolve(detector: str) -> str:
        if detector == "auto":
            avail = available_detectors()
            if not avail:
                raise ImportError(
                    "No face detector available. Install one with "
                    "`pip install 'avt2-dwf[preprocessing]'`."
                )
            return avail[0]
        if detector not in _DETECTOR_PRIORITY:
            raise ValueError(
                f"Unknown detector {detector!r}. Expected one of "
                f"{('auto', *_DETECTOR_PRIORITY)}."
            )
        return detector

    def _build_model(self):
        if self.detector == "s3fd":
            _require("face_alignment", "s3fd")
            from face_alignment.detection.sfd.sfd_detector import SFDDetector

            return SFDDetector(device=self.device)
        if self.detector == "mtcnn":
            fp = _require("facenet_pytorch", "mtcnn")
            import torch

            return fp.MTCNN(keep_all=True, device=torch.device(self.device))
        raise ImportError(
            f"The {self.detector!r} detector is recognised but not implemented; "
            "use 's3fd' (face-alignment) or 'mtcnn' (facenet-pytorch)."
        )

    def detect_frame(self, frame: np.ndarray) -> list[BoundingBox]:
        """Return all faces in a single ``(H, W, 3)`` uint8 RGB frame."""
        if self.detector == "s3fd":
            return _detect_s3fd(self._model, frame, self.min_confidence)
        return _detect_mtcnn(self._model, frame, self.min_confidence)

    def detect_largest(self, frame: np.ndarray) -> BoundingBox | None:
        """Return the largest face in a frame, or ``None`` if none is found."""
        return select_largest(self.detect_frame(frame))

    def detect_video(self, frames: np.ndarray) -> list[BoundingBox | None]:
        """Return the largest face per frame for an ``(N, H, W, 3)`` array."""
        return [self.detect_largest(frames[i]) for i in range(len(frames))]


def _require(module: str, detector: str):
    """Import an optional backend module or raise a helpful ImportError."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - exercised only when dep missing
        raise ImportError(
            f"The {detector!r} face detector requires the '{module}' package, "
            "which is not installed. Install it with "
            "`pip install 'avt2-dwf[preprocessing]'`."
        ) from exc


def _to_pil(frame: np.ndarray):
    """Convert an ``(H, W, 3)`` uint8 RGB array to a PIL image."""
    from PIL import Image

    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return Image.fromarray(arr)


def _detect_mtcnn(model, frame: np.ndarray, min_confidence: float) -> list[BoundingBox]:
    """Run MTCNN on one frame and return confident boxes."""
    boxes, probs = model.detect(_to_pil(frame))
    if boxes is None:
        return []
    detections: list[BoundingBox] = []
    for box, prob in zip(boxes, probs, strict=True):
        if prob is None or prob < min_confidence:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        detections.append(BoundingBox(x1, y1, x2, y2, float(prob)))
    return detections


def _detect_s3fd(model, frame: np.ndarray, min_confidence: float) -> list[BoundingBox]:
    """Run S3FD on one RGB frame and return confident boxes.

    ``face-alignment``'s SFD expects RGB input (it flips to BGR internally) and
    returns rows ``[x1, y1, x2, y2, score]``.
    """
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    detections: list[BoundingBox] = []
    for x1, y1, x2, y2, score in model.detect_from_image(arr):
        if score < min_confidence:
            continue
        detections.append(BoundingBox(float(x1), float(y1), float(x2), float(y2), float(score)))
    return detections
