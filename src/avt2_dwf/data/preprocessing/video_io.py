"""Read raw videos into RGB frames and an audio waveform.

This module performs *container demuxing* only: it turns a video file on disk
into in-memory arrays (frames + optional audio track). Feature extraction
(face crops, MFCC) lives in the sibling modules ``face_detection``,
``face_alignment`` and ``audio_features`` — chained by :mod:`pipeline`.

Three decode backends are supported, selected by name (config key
``configs/preprocessing/default.yaml`` -> ``video.reader``):

* ``decord``  -- fast; the project default for frames.
* ``av``      -- PyAV (ffmpeg bindings); the most complete (decodes audio too).
* ``opencv``  -- frames only, no audio; last-resort fallback.

All backends are imported lazily, so importing this module never requires the
optional preprocessing dependencies to be installed. When audio is requested
but the frame backend cannot provide it (opencv) or fails to (decord), we fall
back to PyAV for the audio track when PyAV is available.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ""}

# Backend priority used when reader="auto".
_READER_PRIORITY = ("decord", "av", "opencv")
# Logical reader name -> importable module name.
_READER_IMPORT = {"decord": "decord", "av": "av", "opencv": "cv2"}


@dataclass(frozen=True)
class VideoData:
    """Decoded contents of a single video file.

    Attributes:
        frames: RGB frames, shape ``(N, H, W, 3)``, dtype ``uint8``.
        fps: Frames per second of the video stream.
        audio: Mono waveform, shape ``(samples,)``, dtype ``float32`` in
            ``[-1, 1]``; ``None`` if no audio track was decoded.
        sample_rate: Audio sample rate in Hz; ``None`` when ``audio`` is ``None``.
        path: Source file path (kept for logging/debugging).
    """

    frames: np.ndarray
    fps: float
    audio: np.ndarray | None
    sample_rate: int | None
    path: str

    @property
    def num_frames(self) -> int:
        """Number of decoded video frames."""
        return int(self.frames.shape[0])

    @property
    def duration_seconds(self) -> float:
        """Duration estimated from frame count and fps (0.0 if fps unknown)."""
        return self.num_frames / self.fps if self.fps > 0 else 0.0


def available_readers() -> list[str]:
    """Return the decode backends importable in this environment.

    Returns:
        Subset of ``("decord", "av", "opencv")`` whose import succeeds, kept in
        priority order. Used by tests and by ``reader="auto"``.
    """
    return [
        name
        for name in _READER_PRIORITY
        if importlib.util.find_spec(_READER_IMPORT[name]) is not None
    ]


def read_video(
    path: Path | str,
    *,
    reader: str = "decord",
    with_audio: bool = True,
    target_sample_rate: int | None = None,
) -> VideoData:
    """Decode a video file into RGB frames and (optionally) an audio waveform.

    Args:
        path: Path to the video file.
        reader: Frame backend: ``"decord"``, ``"av"``, ``"opencv"`` or
            ``"auto"`` (first available in priority order).
        with_audio: If ``True``, also decode the audio track. opencv/decord
            delegate audio extraction to PyAV when available.
        target_sample_rate: Desired audio sample rate in Hz; ``None`` keeps the
            native rate.

    Returns:
        A :class:`VideoData` with frames ``(N, H, W, 3)`` uint8 RGB and, when
        available, a mono float32 waveform.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If ``reader`` is not a recognised backend name.
        ImportError: If the requested backend is not installed.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")

    if reader == "auto":
        avail = available_readers()
        if not avail:
            raise ImportError(
                "No video backend available. Install one with "
                "`pip install 'avt2-dwf[preprocessing]'`."
            )
        reader = avail[0]

    if reader not in _READER_IMPORT:
        raise ValueError(
            f"Unknown reader {reader!r}. Expected one of "
            f"{('auto', *_READER_IMPORT.keys())}."
        )

    dispatch = {"decord": _read_decord, "av": _read_pyav, "opencv": _read_opencv}
    frames, fps, audio, sample_rate = dispatch[reader](
        p, with_audio=with_audio, target_sample_rate=target_sample_rate
    )

    # Audio fallback: if requested but the frame backend did not provide it,
    # use PyAV (reliable ffmpeg demux) when it is installed.
    if (
        with_audio
        and audio is None
        and reader != "av"
        and importlib.util.find_spec("av") is not None
    ):
        audio, sample_rate = _read_audio_pyav(p, target_sample_rate)

    return VideoData(
        frames=frames, fps=fps, audio=audio, sample_rate=sample_rate, path=str(p)
    )


def _require(module: str, reader: str):
    """Import an optional backend module or raise a helpful ImportError.

    Args:
        module: Importable module name (e.g. ``"cv2"``).
        reader: Logical reader name, used in the error message.

    Returns:
        The imported module.

    Raises:
        ImportError: If the module is not installed.
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - exercised only when dep missing
        raise ImportError(
            f"The {reader!r} video backend requires the '{module}' package, "
            "which is not installed. Install it with "
            "`pip install 'avt2-dwf[preprocessing]'` or pass a different reader."
        ) from exc


def _read_decord(
    path: Path, *, with_audio: bool, target_sample_rate: int | None
) -> tuple[np.ndarray, float, None, None]:
    """Decode frames with decord. Audio is left to the PyAV fallback."""
    decord = _require("decord", "decord")
    vr = decord.VideoReader(str(path))
    fps = float(vr.get_avg_fps())
    frames = vr.get_batch(np.arange(len(vr))).asnumpy().astype(np.uint8)
    return frames, fps, None, None


def _read_opencv(
    path: Path, *, with_audio: bool, target_sample_rate: int | None
) -> tuple[np.ndarray, float, None, None]:
    """Decode frames with OpenCV (BGR -> RGB). OpenCV cannot read audio."""
    cv2 = _require("cv2", "opencv")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"opencv decoded 0 frames from {path}")
    return np.stack(frames).astype(np.uint8), fps, None, None


def _read_pyav(
    path: Path, *, with_audio: bool, target_sample_rate: int | None
) -> tuple[np.ndarray, float, np.ndarray | None, int | None]:
    """Decode frames (and optionally audio) with PyAV."""
    av = _require("av", "av")
    with av.open(str(path)) as container:
        vstream = container.streams.video[0]
        fps = float(vstream.average_rate) if vstream.average_rate else 0.0
        frames = np.stack(
            [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        ).astype(np.uint8)

    audio, sample_rate = (None, None)
    if with_audio:
        audio, sample_rate = _read_audio_pyav(path, target_sample_rate)
    return frames, fps, audio, sample_rate


def _read_audio_pyav(
    path: Path, target_sample_rate: int | None
) -> tuple[np.ndarray | None, int | None]:
    """Extract a mono float32 waveform with PyAV, resampled if requested.

    Returns ``(None, None)`` if the file has no audio stream.
    """
    av = _require("av", "av")
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None, None
        astream = container.streams.audio[0]
        out_rate = int(target_sample_rate) if target_sample_rate else int(astream.rate)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=out_rate)

        chunks: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))

    if not chunks:
        return None, out_rate
    return np.concatenate(chunks).astype(np.float32), out_rate


def _is_frame_file(path: Path) -> bool:
    return (
        path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in _IMAGE_EXTENSIONS
    )


def _frame_sort_key(name: str) -> tuple[int, object]:
    """Sort frame files numerically when possible (e.g. ``001`` < ``010`` < ``100``)."""
    nums = re.findall(r"\d+", name)
    return (0, int(nums[0])) if nums else (1, name)


def read_frames_dir(directory: Path | str) -> np.ndarray:
    """Read a directory of image frames into ``(N, H, W, 3)`` uint8 RGB.

    Frames are sorted numerically by filename (handles names without extension,
    e.g. VidTIMIT's ``001``, ``002``, ...). Used for datasets stored as image
    sequences rather than video containers.

    Raises:
        FileNotFoundError: If the directory contains no image frames.
    """
    from PIL import Image

    d = Path(directory)
    files = sorted((p for p in d.iterdir() if _is_frame_file(p)), key=lambda p: _frame_sort_key(p.name))
    if not files:
        raise FileNotFoundError(f"No image frames found in {d}")
    frames = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in files]
    return np.stack(frames)


def load_audio(
    path: Path | str, *, target_sample_rate: int | None = None
) -> tuple[np.ndarray, int]:
    """Load an audio file as a mono float32 waveform ``(samples,)`` + sample rate.

    Resamples to ``target_sample_rate`` if given. Used to pair a separate audio
    track (e.g. a sibling ``.wav``) with frames decoded elsewhere.

    PCM ``.wav`` files are read with the standard library: recent torchaudio releases
    (2.11 tested) route ``torchaudio.load`` through the optional ``torchcodec`` package. Other formats
    still go through ``torchaudio.load``.
    """
    import torch
    import torchaudio

    pcm = _read_pcm_wav(path)
    if pcm is not None:
        data, sr = pcm
        waveform = torch.from_numpy(data)
    else:
        waveform, sr = torchaudio.load(str(path))  # (channels, samples) float32
    if target_sample_rate and sr != int(target_sample_rate):
        waveform = torchaudio.functional.resample(waveform, sr, int(target_sample_rate))
        sr = int(target_sample_rate)
    return waveform.mean(dim=0).numpy().astype(np.float32), int(sr)


def _read_pcm_wav(path: Path | str) -> tuple[np.ndarray, int] | None:
    """Read an integer-PCM ``.wav`` as float32 ``(channels, samples)`` in [-1, 1].

    Returns ``None`` when the file is not a ``.wav`` or not integer PCM (e.g.
    float WAV), so the caller can fall back to ``torchaudio.load``. A truncated
    file (data shorter than its header says, last frame cut) keeps its whole
    frames only.
    """
    import wave

    if Path(path).suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as w:
            n_channels, width = w.getnchannels(), w.getsampwidth()
            sr, raw = w.getframerate(), w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return None
    raw = raw[: len(raw) - len(raw) % (n_channels * width)]  # drop a cut last frame
    if width == 1:  # 8-bit WAV is unsigned
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width in (2, 4):
        dtype = np.int16 if width == 2 else np.int32
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32) / float(-np.iinfo(dtype).min)
    else:  # 24-bit: leave it to torchaudio
        return None
    return np.ascontiguousarray(data.reshape(-1, n_channels).T), int(sr)
