"""Compute MFCC features from an audio waveform.

Consumes a mono waveform (e.g. ``VideoData.audio`` from :mod:`video_io`) and
produces an ``(n_mfcc, time)`` float tensor — the format stored on disk as
``mfcc.pt`` (written by :mod:`pipeline`).

Uses ``torchaudio.transforms.MFCC`` (the doc-preferred backend). Paper settings
(Hanning window 15 ms, hop 4 ms, 16 kHz) live in
``configs/preprocessing/default.yaml`` -> ``audio`` and are passed in as
constructor arguments; at 16 kHz they map to ``win_length=240``, ``hop_length=64``.

``torch``/``torchaudio`` are imported lazily so importing this module stays cheap.
``n_mels`` is **not specified by the paper**; it defaults to 80 (a value that
keeps every mel filter non-empty for ``n_fft=512`` — 128 leaves empty filters)
and is flagged "to confirm" .
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

# Logical window name -> torch window-function attribute.
_WINDOW_FNS = {"hann": "hann_window", "hamming": "hamming_window"}


def pad_or_crop_time(mfcc: torch.Tensor, time_steps: int) -> torch.Tensor:
    """Pad (with zeros) or crop an ``(n_mfcc, time)`` tensor to ``time_steps`` frames.

    Cropping keeps the first ``time_steps`` frames; padding appends zeros on the
    right.

    Args:
        mfcc: ``(n_mfcc, time)`` feature tensor.
        time_steps: Target number of time frames (must be >= 1).

    Returns:
        An ``(n_mfcc, time_steps)`` tensor.

    Raises:
        ValueError: If ``mfcc`` is not 2-D or ``time_steps < 1``.
    """
    import torch

    if mfcc.ndim != 2:
        raise ValueError(f"Expected a (n_mfcc, time) tensor, got shape {tuple(mfcc.shape)}.")
    if time_steps < 1:
        raise ValueError(f"time_steps must be >= 1, got {time_steps}.")

    n_mfcc, t = mfcc.shape
    if t == time_steps:
        return mfcc
    if t > time_steps:
        return mfcc[:, :time_steps]
    pad = torch.zeros((n_mfcc, time_steps - t), dtype=mfcc.dtype)
    return torch.cat([mfcc, pad], dim=1)


class MFCCExtractor:
    """Extract MFCC features with a configured ``torchaudio`` transform.

    The transform is built once at construction and reused across clips.

    Args:
        sample_rate: Audio sample rate in Hz (paper: 16000).
        n_mfcc: Number of MFCC coefficients (paper: 40).
        window_ms: Analysis window length in ms (paper: 15).
        hop_ms: Hop / window shift in ms (paper: 4).
        n_fft: FFT size.
        f_min: Lowest mel-filter frequency in Hz.
        f_max: Highest mel-filter frequency in Hz.
        n_mels: Number of mel filters (must be >= ``n_mfcc``). Not from the paper.
        window_fn: Window name: ``"hann"`` (paper) or ``"hamming"``.

    Raises:
        ValueError: For an unknown ``window_fn`` or ``n_mels < n_mfcc``.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        window_ms: float = 15.0,
        hop_ms: float = 4.0,
        n_fft: int = 512,
        f_min: float = 0.0,
        f_max: float = 8000.0,
        n_mels: int = 80,
        window_fn: str = "hann",
    ) -> None:
        if window_fn not in _WINDOW_FNS:
            raise ValueError(
                f"Unknown window_fn {window_fn!r}. Expected one of {tuple(_WINDOW_FNS)}."
            )
        if n_mels < n_mfcc:
            raise ValueError(f"n_mels ({n_mels}) must be >= n_mfcc ({n_mfcc}).")

        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.win_length = max(1, round(sample_rate * window_ms / 1000))
        self.hop_length = max(1, round(sample_rate * hop_ms / 1000))
        self.n_fft = n_fft
        self.f_min = f_min
        self.f_max = f_max
        self.n_mels = n_mels
        self.window_fn = window_fn
        self._transform = self._build_transform()

    def _build_transform(self):
        import torch
        import torchaudio

        return torchaudio.transforms.MFCC(
            sample_rate=self.sample_rate,
            n_mfcc=self.n_mfcc,
            melkwargs={
                "n_fft": self.n_fft,
                "win_length": self.win_length,
                "hop_length": self.hop_length,
                "f_min": self.f_min,
                "f_max": self.f_max,
                "n_mels": self.n_mels,
                "window_fn": getattr(torch, _WINDOW_FNS[self.window_fn]),
            },
        )

    def extract(
        self, waveform: np.ndarray | torch.Tensor, *, time_steps: int | None = None
    ) -> torch.Tensor:
        """Compute MFCCs for a waveform, optionally padding/cropping the time axis.

        Args:
            waveform: 1-D ``(samples,)`` or 2-D ``(channels, samples)`` audio
                (averaged to mono if multi-channel).
            time_steps: If given, pad/crop the output to this many time frames.

        Returns:
            An ``(n_mfcc, time)`` float tensor.
        """
        mfcc = self._transform(_to_mono_waveform(waveform))
        if time_steps is not None:
            mfcc = pad_or_crop_time(mfcc, time_steps)
        return mfcc


def _to_mono_waveform(waveform: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Return a 1-D float32 mono waveform tensor (averaging channels if needed)."""
    import torch

    if isinstance(waveform, torch.Tensor):
        wav = waveform.detach().to(torch.float32)
    else:
        wav = torch.as_tensor(np.asarray(waveform), dtype=torch.float32)

    if wav.ndim == 2:
        wav = wav.mean(dim=0)
    elif wav.ndim != 1:
        raise ValueError(f"Expected a 1-D or 2-D waveform, got shape {tuple(wav.shape)}.")
    return wav
