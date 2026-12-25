"""Unit tests for avt2_dwf.data.preprocessing.video_io.

Most tests exercise the validation/dispatch logic and the VideoData container,
which require no optional backend. The end-to-end decode is covered by an
integration test guarded by ``pytest.importorskip("av")``: it synthesises a
small clip with PyAV and reads it back. That test is skipped where PyAV is not
installed (it is the validation gate wherever the preprocessing extras exist).
"""

from __future__ import annotations

import numpy as np
import pytest

from avt2_dwf.data.preprocessing.video_io import (
    VideoData,
    available_readers,
    read_video,
)


def test_available_readers_returns_known_subset() -> None:
    """available_readers reports a subset of the supported backends."""
    readers = available_readers()
    assert isinstance(readers, list)
    assert set(readers).issubset({"decord", "av", "opencv"})


def test_read_video_missing_file_raises() -> None:
    """A non-existent path fails fast with FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        read_video("does/not/exist.mp4")


def test_read_video_unknown_reader_raises(tmp_path) -> None:
    """An unrecognised reader name raises ValueError before any decode."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not a real video")
    with pytest.raises(ValueError, match="Unknown reader"):
        read_video(clip, reader="ffmpeg")


def test_read_video_unavailable_backend_raises_importerror(tmp_path) -> None:
    """Requesting an uninstalled backend raises a helpful ImportError."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not a real video")
    installed = set(available_readers())
    candidate = next(
        (r for r in ("decord", "av", "opencv") if r not in installed), None
    )
    if candidate is None:
        pytest.skip("all backends installed; cannot test the missing-backend path")
    with pytest.raises(ImportError):
        read_video(clip, reader=candidate, with_audio=False)


def test_videodata_properties() -> None:
    """num_frames and duration_seconds derive correctly (incl. fps=0 guard)."""
    frames = np.zeros((30, 8, 8, 3), dtype=np.uint8)
    vd = VideoData(frames=frames, fps=15.0, audio=None, sample_rate=None, path="x.mp4")
    assert vd.num_frames == 30
    assert vd.duration_seconds == pytest.approx(2.0)

    vd_unknown = VideoData(frames=frames, fps=0.0, audio=None, sample_rate=None, path="x")
    assert vd_unknown.duration_seconds == 0.0


def test_read_video_integration_pyav(tmp_path) -> None:
    """End-to-end decode of a synthetic clip; runs only where PyAV is installed."""
    av = pytest.importorskip("av")
    path = tmp_path / "synthetic.mp4"
    _write_synthetic_clip(av, path, n_frames=10, width=32, height=24, fps=10)

    vd = read_video(path, reader="av", with_audio=False)

    assert isinstance(vd, VideoData)
    assert vd.frames.dtype == np.uint8
    assert vd.frames.shape == (10, 24, 32, 3)
    assert vd.num_frames == 10
    assert vd.fps == pytest.approx(10, abs=1)


def _write_synthetic_clip(av, path, *, n_frames, width, height, fps) -> None:
    """Encode a tiny solid-colour clip used by the integration test."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(n_frames):
            arr = np.full((height, width, 3), (i * 25) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():  # flush encoder
            container.mux(packet)
