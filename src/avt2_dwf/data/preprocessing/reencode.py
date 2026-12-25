"""Re-encode decoded frames in H.264, to remove a file-format shortcut.

In DF-TIMIT the real clips are JPEG sequences and the fakes are H.264 videos, so a
detector can separate the classes by their format alone. The frames are encoded
and decoded again **in memory**, between reading a clip and detecting faces: source
files are only read, and the audio is left untouched.

The same step also applies robustness conditions to every clip, whatever its label:
compression (the H.264 conditions above, e.g. ``tous_crf32``) and the perturbations of
:data:`PERTURBATIONS` (Gaussian noise, resize round trip).
"""

from __future__ import annotations

import hashlib
import io

import numpy as np

# condition -> {label: CRF}; a label that is absent keeps its original frames.
CONDITIONS: dict[str, dict[str, int]] = {
    "vrais_h264": {"real": 23},
    "tous_crf23": {"real": 23, "fake": 23},
    "tous_crf32": {"real": 32, "fake": 32},
}
# Robustness conditions applied to all clips: name -> parameters. Kept apart from CONDITIONS,
# which is the set of H.264 conditions evaluated by default by the format-shortcut test.
PERTURBATIONS: dict[str, dict] = {
    "bruit_gauss_s8": {"kind": "noise", "sigma": 8.0},    # sigma in 0-255 pixel units
    "bruit_gauss_s16": {"kind": "noise", "sigma": 16.0},
    "redim_x0.5": {"kind": "resize", "scale": 0.5},       # down to half size, back up
    "redim_x0.25": {"kind": "resize", "scale": 0.25},
}
# Fixed encoder settings, the same for every condition.
CONTAINER, CODEC, PRESET, PIXEL_FORMAT, FPS = "avi", "libx264", "medium", "yuv420p", 25


def check_condition(condition: str) -> None:
    """Raise ``ValueError`` for an unknown condition name."""
    if condition not in CONDITIONS and condition not in PERTURBATIONS:
        known = sorted([*CONDITIONS, *PERTURBATIONS])
        raise ValueError(f"Unknown re-encoding condition {condition!r}. Expected one of {known}.")


def condition_params(condition: str) -> dict:
    """Everything that shapes the re-encoded frames (saved with the preprocessing parameters)."""
    check_condition(condition)
    if condition in PERTURBATIONS:
        return {"condition": condition, **PERTURBATIONS[condition]}
    return {"condition": condition, "crf": dict(CONDITIONS[condition]), "container": CONTAINER,
            "codec": CODEC, "preset": PRESET, "pix_fmt": PIXEL_FORMAT, "fps": FPS}


def encode_h264(frames: np.ndarray, crf: int) -> bytes:
    """Encode ``(N, H, W, 3)`` uint8 RGB frames (even H and W) as H.264, without audio."""
    import av

    buffer = io.BytesIO()
    with av.open(buffer, "w", format=CONTAINER) as out:
        stream = out.add_stream(CODEC, rate=FPS, options={"crf": str(crf), "preset": PRESET})
        stream.height, stream.width = frames.shape[1:3]
        stream.pix_fmt = PIXEL_FORMAT
        for frame in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")))
        out.mux(stream.encode())  # flush the encoder
    return buffer.getvalue()


def roundtrip_h264(frames: np.ndarray, crf: int) -> tuple[np.ndarray, int]:
    """Encode then decode ``frames``.

    Returns:
        The decoded frames (same shape) and the size of the encoded clip in bytes.

    Raises:
        RuntimeError: The decoded clip does not have the shape of the input.
    """
    import av

    data = encode_h264(frames, crf)
    with av.open(io.BytesIO(data)) as container:
        decoded = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])
    if decoded.shape != frames.shape:
        raise RuntimeError(f"H.264 round trip changed the shape: {frames.shape} -> {decoded.shape}")
    return decoded, len(data)


def add_gaussian_noise(frames: np.ndarray, sigma: float, *, seed: int) -> np.ndarray:
    """Add zero-mean Gaussian noise (``sigma`` in 0-255 pixel units) to uint8 frames."""
    noise = np.random.default_rng(seed).normal(0.0, sigma, frames.shape)
    return np.clip(np.rint(frames + noise), 0, 255).astype(np.uint8)


def resize_roundtrip(frames: np.ndarray, scale: float) -> np.ndarray:
    """Shrink every frame by ``scale`` then enlarge it back: same shape, less detail."""
    import cv2

    if not 0.0 < scale <= 1.0:
        raise ValueError(f"scale must be in (0, 1], got {scale}.")
    if scale == 1.0:
        return frames.copy()
    h, w = frames.shape[1:3]
    small = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.stack([
        cv2.resize(cv2.resize(f, small, interpolation=cv2.INTER_AREA), (w, h),
                   interpolation=cv2.INTER_LINEAR)
        for f in frames
    ])


def perturb_frames(frames: np.ndarray, condition: str, *, key: str) -> np.ndarray:
    """Apply the perturbation ``condition`` to ``(N, H, W, 3)`` uint8 frames.

    ``key`` (the clip id) seeds the noise, so every run and every model sees the same
    noisy clip. ``hash()`` is not used: it changes from one process to the next.
    """
    if condition not in PERTURBATIONS:
        raise ValueError(f"{condition!r} is not a perturbation: expected one of {sorted(PERTURBATIONS)}.")
    params = PERTURBATIONS[condition]
    if params["kind"] == "noise":
        seed = int.from_bytes(hashlib.sha256(f"{condition}:{key}".encode()).digest()[:8], "big")
        return add_gaussian_noise(frames, params["sigma"], seed=seed)
    return resize_roundtrip(frames, params["scale"])
