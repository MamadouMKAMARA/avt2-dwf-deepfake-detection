"""Tests for clip discovery/reading on synthetic VidTIMIT/DeepfakeTIMIT fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from avt2_dwf.data.preprocessing.clip_source import (
    ClipSpec,
    balanced_subset,
    derive_speaker,
    dfdc_label,
    discover_clips,
    discover_dfdc,
    fakeavceleb_label,
    read_clip,
)
from avt2_dwf.data.preprocessing.video_io import load_audio, read_frames_dir


def test_dfdc_label() -> None:
    assert dfdc_label("FAKE") == "fake"
    assert dfdc_label("REAL") == "real"
    assert dfdc_label("real") == "real"  # case-insensitive


def test_discover_dfdc_from_metadata(tmp_path) -> None:
    import json

    part = tmp_path / "dfdc_train_part_0"
    part.mkdir()
    (part / "aaa.mp4").write_bytes(b"")  # existence only (not decoded at discovery)
    (part / "bbb.mp4").write_bytes(b"")
    (part / "metadata.json").write_text(
        json.dumps(
            {
                "aaa.mp4": {"label": "REAL"},
                "bbb.mp4": {"label": "FAKE", "original": "aaa.mp4"},
                "missing.mp4": {"label": "FAKE"},  # no file -> skipped
            }
        )
    )

    specs = discover_dfdc(tmp_path)
    by_id = {s.clip_id: s.label for s in specs}
    assert len(specs) == 2  # missing.mp4 skipped
    assert set(by_id.values()) == {"real", "fake"}
    assert all(s.kind == "video" and s.audio_path is None for s in specs)


def test_fakeavceleb_label_only_realreal_is_real() -> None:
    base = "FakeAVCeleb/{cat}/Asian/men/id00076/00109.mp4"
    assert fakeavceleb_label(base.format(cat="RealVideo-RealAudio")) == "real"
    assert fakeavceleb_label(base.format(cat="FakeVideo-RealAudio")) == "fake"
    assert fakeavceleb_label(base.format(cat="RealVideo-FakeAudio")) == "fake"
    assert fakeavceleb_label(base.format(cat="FakeVideo-FakeAudio")) == "fake"
    assert fakeavceleb_label("some/other/path.mp4") is None


def test_derive_speaker_real_and_fake_share_code() -> None:
    """A speaker's VidTIMIT (real) and DeepfakeTIMIT (fake) clips map to one group."""
    assert derive_speaker("real__vidtimit__fadg0__video__sa1") == "fadg0"
    assert derive_speaker("fake__hq__deepfaketimit__fadg0__sa1-video-fram1") == "fadg0"
    assert derive_speaker("fake__lq__deepfaketimit__mabw0__sa2-video-fram1") == "mabw0"


def test_derive_speaker_regex_and_fallback() -> None:
    assert derive_speaker("foo__bar__mccs0__baz") == "mccs0"  # no marker -> regex
    assert derive_speaker("nothing__matches__here") == "nothing__matches__here"  # graceful


def _spec(clip_id: str, label: str) -> ClipSpec:
    from pathlib import Path

    return ClipSpec(clip_id, label, Path(clip_id), None, "video", clip_id)


def test_balanced_subset_picks_both_labels() -> None:
    clips = [_spec(f"fake__{i}", "fake") for i in range(10)]
    clips += [_spec(f"real__{i}", "real") for i in range(10)]
    subset = balanced_subset(clips, 4)
    assert len(subset) == 4
    labels = [s.label for s in subset]
    assert labels.count("real") == 2 and labels.count("fake") == 2


def test_balanced_subset_noop_when_small() -> None:
    clips = [_spec("a", "fake"), _spec("b", "real")]
    assert balanced_subset(clips, 10) is clips

_FAKE_MARKERS = ("fake", "deepfake", "hq", "lq")
_REAL_MARKERS = ("real", "vidtimit")


def _write_jpeg_frames(directory, n: int) -> None:
    """Write n JPEGs named 001, 002, ... (no extension, like VidTIMIT)."""
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        arr = np.full((16, 16, 3), i * 10, dtype=np.uint8)
        Image.fromarray(arr).save(directory / f"{i:03d}", format="JPEG")


def _write_wav(path, *, sr: int = 8000, samples: int = 8000, data=None) -> None:
    """Write a 16-bit PCM WAV with the standard library (torchaudio.save needs torchcodec).

    ``data``: int16 array ``(samples, channels)``; random mono noise if ``None``.
    """
    import wave

    if data is None:
        data = np.random.default_rng(0).integers(-8000, 8000, size=(samples, 1), dtype=np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(data.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(data, dtype="<i2").tobytes())


def _write_avi(path, *, n: int = 6) -> None:
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as c:
        s = c.add_stream("mpeg4", rate=10)
        s.width, s.height, s.pix_fmt = 32, 24, "yuv420p"
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(np.full((24, 32, 3), (i * 30) % 256, np.uint8), format="rgb24")
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


@pytest.fixture
def dftimit_root(tmp_path):
    """Synthetic DF-TIMIT layout: 1 real (frames+wav), 1 fake (avi+wav), 1 head (no audio)."""
    pytest.importorskip("torchaudio")
    # real / VidTIMIT-style
    subj = tmp_path / "real" / "vidtimit" / "subjA"
    _write_jpeg_frames(subj / "video" / "sa1", n=3)
    _write_jpeg_frames(subj / "video" / "head", n=2)  # no audio -> excluded
    _write_wav(subj / "audio" / "sa1.wav")
    # fake / DeepfakeTIMIT-style
    fake = tmp_path / "fake" / "hq" / "deepfaketimit" / "subjA"
    _write_avi(fake / "sa1-video-fram1.avi")
    _write_wav(fake / "sa1.wav")
    return tmp_path


def test_read_frames_dir_sorted(tmp_path) -> None:
    _write_jpeg_frames(tmp_path / "seq", n=3)
    frames = read_frames_dir(tmp_path / "seq")
    assert frames.shape == (3, 16, 16, 3)
    assert frames.dtype == np.uint8
    # frame i was filled with value i*10 -> increasing, in order
    assert [int(frames[i, 0, 0, 0]) for i in range(3)] == [10, 20, 30]


def test_load_audio_resamples_to_mono(tmp_path) -> None:
    pytest.importorskip("torchaudio")
    _write_wav(tmp_path / "a.wav", sr=8000, samples=8000)
    wav, sr = load_audio(tmp_path / "a.wav", target_sample_rate=16000)
    assert sr == 16000
    assert wav.ndim == 1 and wav.dtype == np.float32
    assert abs(len(wav) - 16000) <= 2  # ~doubled by resampling


def test_load_audio_pcm_wav_scaling_and_mono(tmp_path) -> None:
    pytest.importorskip("torchaudio")
    # stereo int16: left = 16384 (0.5), right = -8192 (-0.25) -> mono mean 0.125
    data = np.tile(np.array([[16384, -8192]], dtype=np.int16), (4, 1))
    _write_wav(tmp_path / "s.wav", sr=8000, data=data)
    wav, sr = load_audio(tmp_path / "s.wav")
    assert sr == 8000
    assert wav.shape == (4,) and wav.dtype == np.float32
    np.testing.assert_allclose(wav, 0.125)


def test_load_audio_truncated_wav_keeps_whole_frames(tmp_path) -> None:
    """A WAV cut mid-sample (copy interrupted) used to raise ``ValueError`` in frombuffer."""
    pytest.importorskip("torchaudio")
    data = np.tile(np.array([[16384, -8192]], dtype=np.int16), (4, 1))  # stereo, 4 frames
    path = tmp_path / "cut.wav"
    _write_wav(path, sr=8000, data=data)
    path.write_bytes(path.read_bytes()[:-1])  # last byte gone: 3 whole frames + 3 bytes
    wav, sr = load_audio(path)
    assert sr == 8000
    assert wav.shape == (3,) and wav.dtype == np.float32
    np.testing.assert_allclose(wav, 0.125)


def test_discover_clips_finds_real_and_fake(dftimit_root) -> None:
    specs = discover_clips(dftimit_root, fake_markers=_FAKE_MARKERS, real_markers=_REAL_MARKERS)
    by_id = {s.clip_id: s for s in specs}
    assert len(specs) == 2  # sa1 real + sa1 fake; "head" excluded (no audio)

    real = next(s for s in specs if s.label == "real")
    assert real.kind == "frames_dir"
    assert real.audio_path is not None and real.audio_path.name == "sa1.wav"

    fake = next(s for s in specs if s.label == "fake")
    assert fake.kind == "video"
    assert fake.frames_path.suffix == ".avi"
    assert not any("head" in cid for cid in by_id)  # head sequence excluded


def test_read_clip_frames_dir(dftimit_root) -> None:
    specs = discover_clips(dftimit_root, fake_markers=_FAKE_MARKERS, real_markers=_REAL_MARKERS)
    real = next(s for s in specs if s.label == "real")
    vd = read_clip(real, target_sample_rate=16000)
    assert vd.frames.shape == (3, 16, 16, 3)
    assert vd.audio is not None and vd.sample_rate == 16000


def test_read_clip_video_plus_sibling_wav(dftimit_root) -> None:
    specs = discover_clips(dftimit_root, fake_markers=_FAKE_MARKERS, real_markers=_REAL_MARKERS)
    fake = next(s for s in specs if s.label == "fake")
    vd = read_clip(fake, reader="av", target_sample_rate=16000)
    assert vd.frames.shape[1:] == (24, 32, 3)  # decoded .avi frames
    assert vd.audio is not None and vd.sample_rate == 16000  # from sibling wav
