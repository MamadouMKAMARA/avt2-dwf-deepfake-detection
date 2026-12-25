"""Unit tests for avt2_dwf.data.preprocessing.audio_features.

Constructor validation runs without torchaudio (it fails before the backend is
imported). The MFCC computation and pad/crop are guarded by importorskip.
"""

from __future__ import annotations

import numpy as np
import pytest

from avt2_dwf.data.preprocessing.audio_features import MFCCExtractor, pad_or_crop_time


def test_unknown_window_raises() -> None:
    """An unknown window name fails fast (before torchaudio is touched)."""
    with pytest.raises(ValueError, match="Unknown window_fn"):
        MFCCExtractor(window_fn="triangular")


def test_n_mels_below_n_mfcc_raises() -> None:
    """n_mels must be at least n_mfcc (DCT projection constraint)."""
    with pytest.raises(ValueError, match="must be >= n_mfcc"):
        MFCCExtractor(n_mels=10, n_mfcc=40)


def test_pad_or_crop_pads_with_zeros() -> None:
    """A short tensor is right-padded with zeros, keeping existing frames."""
    torch = pytest.importorskip("torch")
    mfcc = torch.arange(40 * 10, dtype=torch.float32).reshape(40, 10)
    out = pad_or_crop_time(mfcc, 16)
    assert tuple(out.shape) == (40, 16)
    assert torch.equal(out[:, :10], mfcc)
    assert torch.equal(out[:, 10:], torch.zeros(40, 6))


def test_pad_or_crop_crops() -> None:
    """A long tensor is cropped to the first time_steps frames."""
    torch = pytest.importorskip("torch")
    mfcc = torch.arange(40 * 20, dtype=torch.float32).reshape(40, 20)
    out = pad_or_crop_time(mfcc, 12)
    assert tuple(out.shape) == (40, 12)
    assert torch.equal(out, mfcc[:, :12])


def test_pad_or_crop_rejects_non_2d() -> None:
    """A non-2D input is rejected."""
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="n_mfcc, time"):
        pad_or_crop_time(torch.zeros(10), 5)


def test_win_hop_lengths_from_ms() -> None:
    """15 ms / 4 ms at 16 kHz map to win_length 240 / hop_length 64."""
    pytest.importorskip("torchaudio")
    ext = MFCCExtractor(sample_rate=16000, window_ms=15, hop_ms=4)
    assert ext.win_length == 240
    assert ext.hop_length == 64


def test_mfcc_shape_and_dtype() -> None:
    """A 1 s waveform yields an (n_mfcc, time) float tensor."""
    pytest.importorskip("torchaudio")
    ext = MFCCExtractor(sample_rate=16000, n_mfcc=40)
    t = np.linspace(0, 1, 16000, endpoint=False)
    wav = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    mfcc = ext.extract(wav)
    assert mfcc.ndim == 2
    assert mfcc.shape[0] == 40
    assert mfcc.shape[1] > 0
    assert mfcc.dtype.is_floating_point


def test_mfcc_mono_from_stereo() -> None:
    """A stereo (2, samples) input is averaged to mono before MFCC."""
    pytest.importorskip("torchaudio")
    ext = MFCCExtractor(sample_rate=16000, n_mfcc=40)
    stereo = np.random.default_rng(0).standard_normal((2, 16000)).astype(np.float32)
    mfcc = ext.extract(stereo)
    assert mfcc.ndim == 2
    assert mfcc.shape[0] == 40


def test_extract_with_time_steps() -> None:
    """time_steps pads/crops the output to an exact number of frames."""
    pytest.importorskip("torchaudio")
    ext = MFCCExtractor(sample_rate=16000, n_mfcc=40)
    wav = np.zeros(16000, dtype=np.float32)
    mfcc = ext.extract(wav, time_steps=50)
    assert tuple(mfcc.shape) == (40, 50)
