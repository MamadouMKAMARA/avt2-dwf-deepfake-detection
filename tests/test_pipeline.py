"""Unit tests for avt2_dwf.data.preprocessing.pipeline.

The building blocks (discovery, id/label derivation, manifest, save) are tested
with synthetic data. ``process_clip`` is tested with a *stub* detector (real
MTCNN finds nothing on synthetic frames). A full ``run_preprocessing`` over an
empty raw dir is guarded by importorskip; an end-to-end run on real videos is
out of scope (no dataset on disk).
"""

from __future__ import annotations

import csv

import numpy as np
import pytest

from avt2_dwf.data.preprocessing.clip_source import (
    derive_clip_id,
    derive_label,
    discover_videos,
)
from avt2_dwf.data.preprocessing.face_detection import BoundingBox
from avt2_dwf.data.preprocessing.pipeline import (
    process_clip,
    save_clip,
    write_manifest,
)
from avt2_dwf.data.preprocessing.video_io import VideoData


class _StubDetector:
    """Returns a fixed per-frame box list, mimicking FaceDetector.detect_video."""

    def __init__(self, boxes: list[BoundingBox | None]) -> None:
        self._boxes = boxes

    def detect_video(self, frames: np.ndarray) -> list[BoundingBox | None]:
        return list(self._boxes)


def test_discover_videos_filters_by_extension(tmp_path) -> None:
    (tmp_path / "a.mp4").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.avi").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    found = discover_videos(tmp_path)
    assert [p.name for p in found] == ["a.mp4", "b.avi"]


def test_derive_clip_id_and_label(tmp_path) -> None:
    root = tmp_path / "raw"
    vid = root / "higher_quality" / "subj01" / "clip.mp4"
    vid.parent.mkdir(parents=True)
    vid.write_bytes(b"x")
    assert derive_clip_id(vid, root) == "higher_quality__subj01__clip"
    assert derive_label(vid, root) == "fake"

    real = root / "vidtimit" / "subj01" / "clip.mp4"
    real.parent.mkdir(parents=True)
    real.write_bytes(b"x")
    assert derive_label(real, root) == "real"

    other = root / "misc" / "clip.mp4"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"x")
    assert derive_label(other, root) is None


def test_write_manifest_roundtrip(tmp_path) -> None:
    records = [
        {"id": "a", "label": "real", "path": "x/a.mp4"},
        {"id": "b", "label": "fake", "path": "y/b.mp4"},
    ]
    csv_path = tmp_path / "out" / "metadata.csv"
    write_manifest(records, csv_path)
    with csv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows == records


def test_write_manifest_empty_has_header(tmp_path) -> None:
    csv_path = tmp_path / "metadata.csv"
    write_manifest([], csv_path)
    with csv_path.open(newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        assert header == ["id", "label", "path"]
        assert next(reader, None) is None


def test_save_clip_writes_loadable_tensors(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    faces = torch.zeros((4, 3, 224, 224), dtype=torch.uint8)
    mfcc = torch.zeros((40, 50), dtype=torch.float32)
    save_clip(tmp_path / "clip0", faces, mfcc)
    assert torch.equal(torch.load(tmp_path / "clip0" / "frames.pt"), faces)
    assert torch.equal(torch.load(tmp_path / "clip0" / "mfcc.pt"), mfcc)


def test_process_clip_with_stub_detector() -> None:
    pytest.importorskip("torchaudio")
    from avt2_dwf.data.preprocessing.audio_features import MFCCExtractor

    frames = np.zeros((5, 120, 120, 3), dtype=np.uint8)
    frames[:, 30:90, 30:90] = 180
    audio = (0.4 * np.sin(2 * np.pi * 300 * np.linspace(0, 0.5, 8000))).astype(np.float32)
    video = VideoData(frames=frames, fps=25.0, audio=audio, sample_rate=16000, path="syn.mp4")

    detector = _StubDetector([BoundingBox(30, 30, 90, 90)] * 5)
    clip = process_clip(
        video,
        detector=detector,
        mfcc_extractor=MFCCExtractor(sample_rate=16000, n_mfcc=40),
        image_size=224,
        time_steps=50,
    )
    assert tuple(clip.faces.shape) == (5, 3, 224, 224)
    assert str(clip.faces.dtype) == "torch.uint8"
    assert tuple(clip.mfcc.shape) == (40, 50)


def test_process_clip_no_audio_raises() -> None:
    pytest.importorskip("torchaudio")
    from avt2_dwf.data.preprocessing.audio_features import MFCCExtractor

    video = VideoData(
        frames=np.zeros((2, 50, 50, 3), dtype=np.uint8),
        fps=25.0,
        audio=None,
        sample_rate=None,
        path="noaudio.mp4",
    )
    with pytest.raises(ValueError, match="No audio track"):
        process_clip(
            video,
            detector=_StubDetector([BoundingBox(0, 0, 10, 10)] * 2),
            mfcc_extractor=MFCCExtractor(sample_rate=16000, n_mfcc=40),
        )


def test_process_clip_all_none_boxes_raises() -> None:
    pytest.importorskip("torchaudio")
    from avt2_dwf.data.preprocessing.audio_features import MFCCExtractor

    video = VideoData(
        frames=np.zeros((3, 50, 50, 3), dtype=np.uint8),
        fps=25.0,
        audio=np.zeros(8000, dtype=np.float32),
        sample_rate=16000,
        path="noface.mp4",
    )
    with pytest.raises(ValueError, match="No face detected"):
        process_clip(
            video,
            detector=_StubDetector([None, None, None]),
            mfcc_extractor=MFCCExtractor(sample_rate=16000, n_mfcc=40),
        )


def test_run_preprocessing_empty_dir_writes_header(tmp_path, monkeypatch) -> None:
    """Header-only manifest; the detector is a stub, so no face weights are downloaded."""
    pytest.importorskip("torchaudio")
    from omegaconf import OmegaConf

    from avt2_dwf.data.preprocessing import pipeline

    monkeypatch.setattr(pipeline, "FaceDetector", lambda *_, **__: _StubDetector([]))

    raw = tmp_path / "raw"
    raw.mkdir()
    out = tmp_path / "processed"
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "deterministic": False,
            "data": {"raw_root": str(raw), "processed_root": str(out)},
            "preprocessing": {
                "video": {"reader": "auto"},
                "face": {
                    "detector": "auto",
                    "min_confidence": 0.9,
                    "margin": 0.2,
                    "image_size": 224,
                    "align": False,
                },
                "audio": {
                    "sample_rate": 16000,
                    "n_mfcc": 40,
                    "window_ms": 15,
                    "hop_ms": 4,
                    "n_fft": 512,
                    "n_mels": 80,
                    "fmin": 0,
                    "fmax": 8000,
                    "window_fn": "hann",
                },
            },
        }
    )
    pipeline.run_preprocessing(cfg)
    manifest = out / "metadata.csv"
    assert manifest.is_file()
    with manifest.open(newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows == [["id", "label", "path"]]  # header only, no clips


def test_run_preprocessing_skips_corrupted_clip_and_resumes(tmp_path, monkeypatch) -> None:
    """End-to-end wiring with a stub detector/reader: no real media, no face model."""
    pytest.importorskip("torchaudio")
    from omegaconf import OmegaConf

    from avt2_dwf.data.preprocessing import pipeline
    from avt2_dwf.data.preprocessing.clip_source import ClipSpec

    raw = tmp_path / "raw"
    raw.mkdir()
    out = tmp_path / "processed"
    specs = [
        ClipSpec(cid, label, raw / f"{cid}.mp4", None, "video", f"{cid}.mp4")
        for cid, label in (("ok1", "real"), ("broken", "fake"), ("ok2", "fake"))
    ]
    reads: list[str] = []

    def fake_read_clip(spec, **_):
        reads.append(spec.clip_id)
        if spec.clip_id == "broken":
            raise RuntimeError("Invalid data found when processing input")
        frames = np.zeros((4, 60, 60, 3), dtype=np.uint8)
        audio = np.zeros(4000, dtype=np.float32)
        return VideoData(frames, 25.0, audio, 16000, str(spec.frames_path))

    class _FakeDetector(_StubDetector):
        def __init__(self, *_, **__) -> None:
            super().__init__([BoundingBox(10, 10, 50, 50)] * 4)

    monkeypatch.setattr(pipeline, "discover_clips", lambda *_, **__: list(specs))
    monkeypatch.setattr(pipeline, "read_clip", fake_read_clip)
    monkeypatch.setattr(pipeline, "FaceDetector", _FakeDetector)
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "data": {"raw_root": str(raw), "processed_root": str(out)},
            "preprocessing": {
                "resume": True,
                "video": {"reader": "auto"},
                "face": {"detector": "stub", "min_confidence": 0.9, "margin": 0.2,
                         "image_size": 32, "align": False},
                "audio": {"sample_rate": 16000, "n_mfcc": 40, "window_ms": 15, "hop_ms": 4,
                          "n_fft": 512, "n_mels": 80, "fmin": 0, "fmax": 8000,
                          "window_fn": "hann"},
            },
        }
    )

    pipeline.run_preprocessing(cfg)
    with (out / "metadata.csv").open(newline="") as fh:
        assert [r["id"] for r in csv.DictReader(fh)] == ["ok1", "ok2"]
    assert (out / "ok2" / "frames.pt").is_file()

    reads.clear()
    pipeline.run_preprocessing(cfg)  # resume: only the failed clip is retried
    assert reads == ["broken"]

    # The parameters are saved; a resume with another image size is refused.
    assert (out / "preprocessing_params.json").is_file()
    cfg.preprocessing.face.image_size = 16
    reads.clear()
    with pytest.raises(pipeline.PreprocessingParamsChangedError, match="image_size"):
        pipeline.run_preprocessing(cfg)
    assert reads == []
