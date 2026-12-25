"""Tests of the H.264 re-encoding used to remove the file-format shortcut.

Tiny synthetic clips only. They need PyAV built with libx264 (no ffmpeg binary) and
are skipped explicitly without it, which is the case in CI.
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest
from omegaconf import OmegaConf

from avt2_dwf.data.preprocessing import pipeline
from avt2_dwf.data.preprocessing.clip_loop import PreprocessingParamsChangedError, ProcessedClip
from avt2_dwf.data.preprocessing.clip_source import discover_clips, read_clip
from avt2_dwf.data.preprocessing.reencode import (
    CONDITIONS,
    check_condition,
    encode_h264,
    roundtrip_h264,
)


def _require_x264() -> None:
    av = pytest.importorskip("av")
    try:
        av.codec.Codec("libx264", "w")
    except Exception:  # PyAV raises its own error type, which varies between versions
        pytest.skip("PyAV is built without the libx264 encoder")


def _frames(n: int = 6) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (n, 32, 48, 3), dtype=np.uint8)


def test_conditions_select_real_or_all_clips() -> None:
    assert CONDITIONS == {
        "vrais_h264": {"real": 23},
        "tous_crf23": {"real": 23, "fake": 23},
        "tous_crf32": {"real": 32, "fake": 32},
    }
    with pytest.raises(ValueError, match="Unknown re-encoding condition"):
        check_condition("orig")


@pytest.mark.parametrize("crf", [23, 32])
def test_encoder_settings_are_written_in_the_stream(crf: int) -> None:
    _require_x264()
    import av

    data = encode_h264(_frames(), crf)

    with av.open(io.BytesIO(data)) as container:
        assert "avi" in container.format.name
        assert not container.streams.audio
        stream = container.streams.video[0]
        assert stream.codec_context.name == "h264"
        assert stream.codec_context.pix_fmt == "yuv420p"
        assert stream.average_rate == 25
    # x264 records its settings in the bitstream; subme=7 is what preset "medium" sets.
    assert f"crf={crf}.0".encode() in data
    assert b"subme=7 " in data


def test_roundtrip_keeps_shape_and_frame_count() -> None:
    _require_x264()
    frames = _frames(7)

    decoded, size = roundtrip_h264(frames, 23)

    assert decoded.shape == frames.shape
    assert decoded.dtype == np.uint8
    assert size > 0
    assert not np.array_equal(decoded, frames)  # lossy
    assert size > roundtrip_h264(frames, 32)[1]


def _write_dataset(root):
    """One real clip (JPEG sequence) and one fake clip (video file), each with a wav."""
    import torch
    import torchaudio
    from PIL import Image

    real = root / "real" / "vidtimit" / "fadg0"
    fake = root / "fake" / "deepfaketimit" / "fadg0"
    (real / "video" / "sa1").mkdir(parents=True)
    (real / "audio").mkdir()
    fake.mkdir(parents=True)
    for i, frame in enumerate(_frames(5)):
        Image.fromarray(frame).save(real / "video" / "sa1" / f"{i:03d}.jpg")
    (fake / "sa1-video-mccs0.avi").write_bytes(encode_h264(_frames(5), 30))
    for wav in (real / "audio" / "sa1.wav", fake / "sa1.wav"):
        torchaudio.save(str(wav), torch.zeros(1, 1600), 16000)


def _digests(root) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the real pipeline on a two-clip dataset; capture what reaches face detection."""
    _require_x264()
    pytest.importorskip("torchaudio")
    raw = tmp_path / "raw"
    _write_dataset(raw)
    seen: dict[str, object] = {}

    class FakeDetector:
        def __init__(self, *args, **kwargs) -> None:
            pass

    def fake_process_clip(video, **kwargs):
        import torch

        seen["real" if "vidtimit" in str(video.path) else "fake"] = video
        return ProcessedClip(faces=torch.zeros(1), mfcc=torch.zeros(1, 1))

    monkeypatch.setattr(pipeline, "FaceDetector", FakeDetector)
    monkeypatch.setattr(pipeline, "process_clip", fake_process_clip)

    preprocessing = {
        "resume": True,
        "video": {"reader": "av"},
        "face": {"detector": "auto", "image_size": 224, "margin": 0.2, "align": False,
                 "min_confidence": 0.9},
        "audio": {"sample_rate": 16000, "n_mfcc": 40, "n_mels": 80, "n_fft": 512,
                  "window_ms": 15, "hop_ms": 4, "fmin": 0, "fmax": 8000, "window_fn": "hann"},
    }

    def _run(condition, processed=tmp_path / "out"):
        cfg = OmegaConf.create({
            "seed": 42, "device": "cpu", "preprocessing": preprocessing,
            "data": {"name": "dftimit", "raw_root": str(raw), "processed_root": str(processed)},
        })
        seen.clear()
        pipeline.run_preprocessing(cfg, reencode=condition)
        return dict(seen)

    _run.raw, _run.tmp = raw, tmp_path
    return _run


@pytest.mark.parametrize("condition", sorted(CONDITIONS))
def test_pipeline_reencodes_the_selected_clips_only(run, condition: str) -> None:
    before = _digests(run.raw)
    originals = {c.label: read_clip(c, reader="av") for c in discover_clips(run.raw)}

    seen = run(condition)

    for label, original in originals.items():
        video = seen[label]
        assert video.frames.shape == original.frames.shape
        assert np.array_equal(video.audio, original.audio)
        assert np.array_equal(video.frames, original.frames) == (label not in CONDITIONS[condition])
    assert _digests(run.raw) == before  # sources untouched, nothing added
    assert (run.tmp / f"out_{condition}" / "metadata.csv").is_file()
    assert not (run.tmp / "out").exists()


def test_resume_refuses_another_encoding(run) -> None:
    run("tous_crf23")
    (run.tmp / "out_tous_crf23").rename(run.tmp / "out_tous_crf32")

    with pytest.raises(PreprocessingParamsChangedError, match="reencode"):
        run("tous_crf32")


def test_output_inside_the_raw_dataset_is_refused(run) -> None:
    before = _digests(run.raw)

    with pytest.raises(ValueError, match="must not be inside"):
        run("tous_crf23", processed=run.raw / "processed")

    assert _digests(run.raw) == before
