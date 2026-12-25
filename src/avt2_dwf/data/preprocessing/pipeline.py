"""Orchestrate the preprocessing pipeline: raw videos -> tensors on disk.

This is the logic behind ``scripts/preprocess.py``. For each raw video it runs read -> detect -> interpolate -> align
(faces) and MFCC (audio), then writes ``frames.pt`` / ``mfcc.pt`` and a
``metadata.csv`` manifest under ``data/processed/<dataset>/``.

Scope:
* **Splits and class balancing are NOT applied here** — they are applied at
  DataLoader build time (Phase 3) using :mod:`balance`, so the expensive media
  transform runs once and split/ratio choices stay flexible per experiment.
* The full aligned-face sequence is stored per video; **T=30 windowing is left
  to the dataset layer**.

The face detector is *injected* into :func:`process_clip` so the orchestration
is testable with a stub (MTCNN finds nothing on synthetic frames).
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from avt2_dwf.data.preprocessing.audio_features import MFCCExtractor
from avt2_dwf.data.preprocessing.clip_loop import (
    LoopStats,
    PreprocessingParamsChangedError,
    ProcessedClip,
    process_clips,
    save_clip,
)
from avt2_dwf.data.preprocessing.clip_source import (
    _DEFAULT_FAKE_MARKERS,
    _DEFAULT_REAL_MARKERS,
    ClipSpec,
    balanced_subset,
    discover_clips,
    discover_dfdc,
    discover_fakeavceleb,
    read_clip,
)
from avt2_dwf.data.preprocessing.face_alignment import align_faces
from avt2_dwf.data.preprocessing.face_detection import (
    BoundingBox,
    FaceDetector,
    interpolate_missing_boxes,
)
from avt2_dwf.data.preprocessing.manifest import write_manifest
from avt2_dwf.data.preprocessing.reencode import (
    CONDITIONS,
    PERTURBATIONS,
    condition_params,
    perturb_frames,
    roundtrip_h264,
)
from avt2_dwf.data.preprocessing.video_io import VideoData
from avt2_dwf.utils import ensure_dir, get_logger, resolve_device, set_seed

if TYPE_CHECKING:
    import numpy as np
    from omegaconf import DictConfig


__all__ = [
    "LoopStats",
    "PreprocessingParamsChangedError",
    "ProcessedClip",
    "process_clip",
    "process_clips",
    "preprocessing_params",
    "run_preprocessing",
    "save_clip",
    "write_manifest",
]


class _FaceDetectorLike(Protocol):
    """Structural type for anything exposing ``detect_video`` (incl. stubs)."""

    def detect_video(self, frames: np.ndarray) -> list[BoundingBox | None]: ...


def process_clip(
    video: VideoData,
    *,
    detector: _FaceDetectorLike,
    mfcc_extractor: MFCCExtractor,
    margin: float = 0.2,
    image_size: int = 224,
    align: bool = False,
    time_steps: int | None = None,
) -> ProcessedClip:
    """Turn one decoded video into aligned-face and MFCC tensors.

    Args:
        video: Decoded video (frames + audio) from :func:`read_video`.
        detector: Face detector exposing ``detect_video``.
        mfcc_extractor: Configured :class:`MFCCExtractor`.
        margin: Extra-context fraction around each face box.
        image_size: Output face square side.
        align: Forwarded to :func:`align_faces` (landmark alignment, not yet wired).
        time_steps: Optional fixed MFCC length (pad/crop).

    Returns:
        A :class:`ProcessedClip`.

    Raises:
        ValueError: If the video has no audio track, or no face is detected in
            any frame (raised by :func:`interpolate_missing_boxes`).
    """
    if video.audio is None:
        raise ValueError(f"No audio track in {video.path}; cannot compute MFCC.")

    boxes = interpolate_missing_boxes(detector.detect_video(video.frames))
    faces = align_faces(video.frames, boxes, margin=margin, image_size=image_size, align=align)
    mfcc = mfcc_extractor.extract(video.audio, time_steps=time_steps)
    return ProcessedClip(faces=faces, mfcc=mfcc)


def preprocessing_params(
    cfg: DictConfig, *, fake_markers: tuple[str, ...], real_markers: tuple[str, ...]
) -> dict:
    """Parameters that shape the tensors on disk, saved to check a later resume.

    The whole ``preprocessing`` group except ``resume``, plus the label markers.
    """
    from omegaconf import OmegaConf

    pp = OmegaConf.to_container(cfg.preprocessing, resolve=True)
    pp.pop("resume", None)
    return {"preprocessing": pp, "fake_markers": list(fake_markers),
            "real_markers": list(real_markers)}


def run_preprocessing(cfg: DictConfig, *, reencode: str | None = None) -> None:
    """Run the full pipeline over a dataset, driven by a composed Hydra config.

    Resumable: rerunning after a crash skips the clips already in ``metadata.csv``
    (set ``preprocessing.resume=false`` to redo everything). A resume is refused when a
    preprocessing parameter changed since those clips were made.

    ``reencode`` names a condition of :data:`~avt2_dwf.data.preprocessing.reencode.CONDITIONS`
    (the frames of the selected labels go through H.264 in memory before face detection) or of
    :data:`~avt2_dwf.data.preprocessing.reencode.PERTURBATIONS` (noise or resize on every
    clip). The tensors are written to ``<data.processed_root>_<condition>``.
    """
    log = get_logger("preprocess")
    set_seed(int(cfg.seed), bool(cfg.get("deterministic", False)))

    raw_root = Path(cfg.data.raw_root)
    out_path = Path(cfg.data.processed_root)
    if reencode:
        reencode_params = condition_params(reencode)  # fails fast on an unknown name
        out_path = out_path.with_name(f"{out_path.name}_{reencode}")
        if out_path.resolve().is_relative_to(raw_root.resolve()):
            raise ValueError(f"Re-encoded output {out_path} must not be inside {raw_root}.")
    out_root = ensure_dir(out_path)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset root not found: {raw_root}")

    # ============= INITIALIZATION =============
    log.info("=" * 70)
    log.info("STARTING PREPROCESSING PIPELINE")
    log.info("=" * 70)
    log.info("Raw root: %s", raw_root)
    log.info("Output root: %s", out_root)
    log.info("Seed: %s | Deterministic: %s", cfg.seed, cfg.get("deterministic", False))

    pp = cfg.preprocessing
    log.info("Video reader: %s | Face detector: %s | Image size: %sx%s",
             pp.video.reader, pp.face.detector, pp.face.image_size, pp.face.image_size)
    log.info("Audio: %d Hz, n_mfcc=%d, n_mels=%d, n_fft=%d",
             pp.audio.sample_rate, pp.audio.n_mfcc, pp.audio.n_mels, pp.audio.n_fft)

    # ============= LOADING MODELS =============
    device = resolve_device(str(cfg.get("device", "cpu")))
    log.info("-" * 70)
    log.info("Compute device: %s (S3FD runs here)", device)
    log.info("Loading face detector...")
    t0_detector = time.time()
    detector = FaceDetector(
        pp.face.detector, device=device, min_confidence=float(pp.face.min_confidence)
    )
    log.info("✓ Face detector loaded in %.2f sec", time.time() - t0_detector)

    log.info("Loading MFCC extractor...")
    t0_mfcc = time.time()
    mfcc_extractor = MFCCExtractor(
        sample_rate=int(pp.audio.sample_rate),
        n_mfcc=int(pp.audio.n_mfcc),
        window_ms=float(pp.audio.window_ms),
        hop_ms=float(pp.audio.hop_ms),
        n_fft=int(pp.audio.n_fft),
        f_min=float(pp.audio.fmin),
        f_max=float(pp.audio.fmax),
        n_mels=int(pp.audio.n_mels),
        window_fn=str(pp.audio.window_fn),
    )
    log.info("✓ MFCC extractor loaded in %.2f sec", time.time() - t0_mfcc)

    fake_markers = tuple(cfg.data.get("fake_markers", _DEFAULT_FAKE_MARKERS))
    real_markers = tuple(cfg.data.get("real_markers", _DEFAULT_REAL_MARKERS))
    log.info("Fake markers: %s", fake_markers)
    log.info("Real markers: %s", real_markers)

    # ============= DISCOVERING CLIPS =============
    log.info("-" * 70)
    log.info("Discovering clips...")
    # DFDC labels live in metadata.json (not path markers) -> dedicated discovery.
    if str(cfg.data.get("name", "")) == "dfdc":
        log.info("DFDC layout: reading labels from metadata.json")
        clips = discover_dfdc(raw_root)
    elif str(cfg.data.get("name", "")) == "fakeavceleb":
        log.info("FakeAVCeleb layout: labels from the category folders")
        clips = discover_fakeavceleb(raw_root)
    else:
        clips = discover_clips(raw_root, fake_markers=fake_markers, real_markers=real_markers)
    log.info("✓ Found %d clip(s) under %s", len(clips), raw_root)

    max_clips = cfg.data.get("max_clips", None)
    if max_clips:
        clips = balanced_subset(clips, int(max_clips))
        log.info("Subset (max_clips=%s): processing %d clip(s)", max_clips, len(clips))

    encoded_kb: dict[str, list[float]] = {}  # KB per frame of the re-encoded clips

    def process_one(spec: ClipSpec) -> ProcessedClip:
        video = read_clip(
            spec, reader=str(pp.video.reader), target_sample_rate=int(pp.audio.sample_rate)
        )
        log.debug("  ↳ %s: %d frames @ %.1f fps", spec.clip_id, video.frames.shape[0], video.fps)
        crf = CONDITIONS[reencode].get(spec.label) if reencode in CONDITIONS else None
        if reencode in PERTURBATIONS:
            frames = perturb_frames(video.frames, reencode, key=spec.clip_id)
            video = dataclasses.replace(video, frames=frames)
        elif crf is not None:
            frames, size = roundtrip_h264(video.frames, crf)
            video = dataclasses.replace(video, frames=frames)
            encoded_kb.setdefault(spec.label, []).append(size / 1e3 / len(frames))
        return process_clip(
            video,
            detector=detector,
            mfcc_extractor=mfcc_extractor,
            margin=float(pp.face.margin),
            image_size=int(pp.face.image_size),
            align=bool(pp.face.align),
        )

    resume = bool(pp.get("resume", True))
    params = preprocessing_params(cfg, fake_markers=fake_markers, real_markers=real_markers)
    if reencode:  # only then, so that existing output directories can still be resumed
        params["reencode"] = reencode_params
    if not clips:
        log.warning("No clips found under %s.", raw_root)
        process_clips([], out_root, process_one, resume=resume, params=params, log=log)
        return

    # ============= PROCESSING LOOP =============
    log.info("-" * 70)
    log.info("PROCESSING VIDEOS...")
    log.info("-" * 70)
    t0_loop = time.time()
    _, stats = process_clips(clips, out_root, process_one, resume=resume, params=params, log=log)
    log.info("✓ Wrote manifest to %s", out_root / "metadata.csv")

    # ============= FINAL STATISTICS =============
    loop_time = time.time() - t0_loop
    log.info("=" * 70)
    log.info("PREPROCESSING COMPLETE")
    log.info("=" * 70)
    log.info("Time elapsed: %.1f sec (%.1f sec/clip avg)",
             loop_time, loop_time / max(1, len(clips)))
    log.info("")
    log.info("SUMMARY:")
    log.info("  Clips found:      %d", len(clips))
    log.info("  Successfully processed: %d", stats.processed)
    log.info("  Resumed (already done): %d", stats.resumed)
    log.info("  Skipped (no label):     %d", stats.no_label)
    log.info("  Errors:                 %d (see skipped.csv)", stats.errors)
    log.info("")
    n_manifest = max(1, sum(stats.labels.values()))
    log.info("CLASS DISTRIBUTION (clips in manifest):")
    log.info("  Real:  %d (%.1f%%)", stats.labels["real"], 100 * stats.labels["real"] / n_manifest)
    log.info("  Fake:  %d (%.1f%%)", stats.labels["fake"], 100 * stats.labels["fake"] / n_manifest)
    log.info("")
    for label, values in encoded_kb.items():
        log.info("Re-encoded %s clips: %.2f KB per frame (mean of %d processed in this run)",
                 label, sum(values) / len(values), len(values))
    log.info("OUTPUT: %s", out_root)
    log.info("=" * 70)
