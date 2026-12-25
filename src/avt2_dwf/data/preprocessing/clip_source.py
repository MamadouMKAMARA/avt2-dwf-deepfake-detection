"""Discover and read clips from a raw dataset root (format-aware).

A *clip* pairs a visual source with an audio source. DF-TIMIT stores these in two
layouts, both handled here (plus plain video containers for generic inputs):

* **VidTIMIT (real)** — frames are JPEG sequences: ``<subject>/video/<sentence>/``
  (numbered images) with a sibling ``<subject>/audio/<sentence>.wav``.
* **DeepfakeTIMIT (fake)** — ``<sentence>-video-<target>.avi`` (video only) with a
  sibling ``<sentence>.wav`` in the same directory.
* **Generic** — any video container (``.mp4`` …) with embedded audio.

Labels are inferred from directory-name markers (``real``/``fake`` etc.). Paths
are kept **relative without resolving symlinks** so the symlinked
``data/raw/dftimit/{real,fake}`` layout works (a symlink target lives outside
``raw_root``, so ``Path.resolve()`` would escape it).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from avt2_dwf.data.preprocessing.video_io import (
    VideoData,
    load_audio,
    read_frames_dir,
    read_video,
)

_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
_DEFAULT_FAKE_MARKERS = ("fake", "synthesis", "deepfake", "higher_quality", "lower_quality")
_DEFAULT_REAL_MARKERS = ("real", "original", "vidtimit")
_FRAMES_DIR_FPS = 25.0  # VidTIMIT image sequences carry no fps; assume 25 (to confirm)

# Dataset-name tokens that immediately precede the speaker code in a clip_id.
_SPEAKER_MARKERS = ("vidtimit", "deepfaketimit")
# TIMIT-style speaker code: gender letter + initials + digit, e.g. "fadg0", "mabw0".
_SPEAKER_RE = re.compile(r"^[mf][a-z]{2,}[0-9]+$")

# VoxCeleb2 identity folder name used by FakeAVCeleb: "id" + 5 digits, e.g. "id00076".
_IDENTITY_RE = re.compile(r"(?<![A-Za-z0-9])id\d{5}(?!\d)")

# FakeAVCeleb category directory -> label. Only RealVideo-RealAudio is genuine;
# the three other categories (fake video and/or fake audio) are deepfakes.
_FAKEAVCELEB_CATEGORIES = {
    "realvideo-realaudio": "real",
    "fakevideo-realaudio": "fake",
    "realvideo-fakeaudio": "fake",
    "fakevideo-fakeaudio": "fake",
}


@dataclass(frozen=True)
class ClipSpec:
    """One clip to preprocess.

    Attributes:
        clip_id: Filesystem-safe id (path parts joined by ``__``).
        label: ``"real"`` / ``"fake"`` / ``None`` (no marker matched -> skip).
        frames_path: Frame source — a directory (``frames_dir``) or a file (``video``).
        audio_path: Sibling audio file, or ``None`` (audio then read from the container).
        kind: ``"frames_dir"`` or ``"video"``.
        rel_path: ``frames_path`` relative to the raw root (for the manifest).
    """

    clip_id: str
    label: str | None
    frames_path: Path
    audio_path: Path | None
    kind: str
    rel_path: str


def derive_clip_id(path: Path | str, raw_root: Path | str) -> str:
    """Filesystem-safe id from ``path`` relative to ``raw_root`` (no symlink resolution)."""
    rel = Path(os.path.relpath(path, raw_root)).with_suffix("")
    return "__".join(rel.parts)


def derive_speaker(clip_id: str, *, markers: tuple[str, ...] = _SPEAKER_MARKERS) -> str:
    """Extract the DF-TIMIT speaker code from a ``clip_id`` (for grouped splits).

    Clip ids encode the path with parts joined by ``__`` (see
    :func:`derive_clip_id`). The speaker code (e.g. ``fadg0``) is the token
    *following* the dataset-name marker — ``vidtimit`` for VidTIMIT reals,
    ``deepfaketimit`` for DeepfakeTIMIT fakes — so a speaker's real **and** fake
    clips map to the same group. This is what an identity-grouped split needs to
    avoid the same person appearing in both train and test (speaker leakage).

    Falls back to a TIMIT-style code pattern (``[mf]…0``), then to the whole
    ``clip_id`` (each clip its own group -> grouping degrades to a no-op).

    Args:
        clip_id: Filesystem-safe clip id (parts joined by ``__``).
        markers: Dataset-name tokens that precede the speaker code.

    Returns:
        The speaker code, or a graceful fallback.
    """
    parts = clip_id.split("__")
    lower = [p.lower() for p in parts]
    for marker in markers:
        if marker in lower:
            idx = lower.index(marker)
            if idx + 1 < len(parts):
                return parts[idx + 1]
    for part in parts:
        if _SPEAKER_RE.match(part):
            return part
    return clip_id


def derive_identities(clip_id: str) -> set[str]:
    """Identities (``idXXXXX``) named in a FakeAVCeleb ``clip_id``: folder and file name.

    A real clip names one identity (its folder). A fake can name a second one in its file
    name (source and target), which links the two for an identity-grouped split. Returns an
    empty set when none is found.
    """
    return set(_IDENTITY_RE.findall(clip_id))


def derive_label(
    path: Path | str,
    raw_root: Path | str,
    *,
    fake_markers: tuple[str, ...] = _DEFAULT_FAKE_MARKERS,
    real_markers: tuple[str, ...] = _DEFAULT_REAL_MARKERS,
) -> str | None:
    """Infer ``"fake"``/``"real"`` from directory names in the path, else ``None``."""
    parts = {p.lower() for p in Path(os.path.relpath(path, raw_root)).parts}
    if parts & {m.lower() for m in fake_markers}:
        return "fake"
    if parts & {m.lower() for m in real_markers}:
        return "real"
    return None


def fakeavceleb_label(path_or_category: str) -> str | None:
    """Map a FakeAVCeleb category (or a path containing it) to ``"real"``/``"fake"``.

    FakeAVCeleb organises clips by category — only **RealVideo-RealAudio** is
    genuine; **FakeVideo-RealAudio**, **RealVideo-FakeAudio** and
    **FakeVideo-FakeAudio** are deepfakes. The category appears as a path
    component, so a substring match on the (lower-cased) path is enough.

    Args:
        path_or_category: A FakeAVCeleb category name or any path containing it.

    Returns:
        ``"real"`` / ``"fake"``, or ``None`` if no category matched.
    """
    s = str(path_or_category).lower()
    for category, label in _FAKEAVCELEB_CATEGORIES.items():
        if category in s:
            return label
    return None


def discover_videos(
    raw_root: Path | str, *, extensions: tuple[str, ...] = _VIDEO_EXTENSIONS
) -> list[Path]:
    """Return sorted video *file* paths under ``raw_root`` matching ``extensions``."""
    root = Path(raw_root)
    exts = {e.lower() for e in extensions}
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)


def _sibling_wav(video_path: Path) -> Path | None:
    """Return the sibling ``.wav`` for a DeepfakeTIMIT-style ``<sentence>-video-*.avi``."""
    stem = video_path.stem
    sentence = stem.split("-video-")[0] if "-video-" in stem else stem
    wav = video_path.parent / f"{sentence}.wav"
    return wav if wav.is_file() else None


def _make_spec(
    frames_path: Path,
    audio_path: Path | None,
    kind: str,
    root: Path,
    fake_markers: tuple[str, ...],
    real_markers: tuple[str, ...],
) -> ClipSpec:
    return ClipSpec(
        clip_id=derive_clip_id(frames_path, root),
        label=derive_label(frames_path, root, fake_markers=fake_markers, real_markers=real_markers),
        frames_path=frames_path,
        audio_path=audio_path,
        kind=kind,
        rel_path=os.path.relpath(frames_path, root),
    )


def discover_clips(
    raw_root: Path | str,
    *,
    fake_markers: tuple[str, ...] = _DEFAULT_FAKE_MARKERS,
    real_markers: tuple[str, ...] = _DEFAULT_REAL_MARKERS,
) -> list[ClipSpec]:
    """Discover clips under ``raw_root`` (VidTIMIT frame dirs, .avi+wav, plain videos).

    Follows symlinks (the ``data/raw/dftimit`` layout uses them). Clips are
    deduplicated by id and returned sorted by id.
    """
    root = Path(raw_root)
    specs: dict[str, ClipSpec] = {}
    exts = {e.lower() for e in _VIDEO_EXTENSIONS}

    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dpath = Path(dirpath)
        # VidTIMIT-style: a 'video' dir whose parent also holds an 'audio' dir.
        if dpath.name == "video" and (dpath.parent / "audio").is_dir():
            audio_dir = dpath.parent / "audio"
            for sentence in dirnames:
                wav = audio_dir / f"{sentence}.wav"
                if wav.is_file():  # excludes head/head2/head3 (no audio)
                    spec = _make_spec(dpath / sentence, wav, "frames_dir", root, fake_markers, real_markers)
                    specs[spec.clip_id] = spec
        # Video files (DeepfakeTIMIT .avi + generic containers).
        for fn in filenames:
            p = dpath / fn
            if p.suffix.lower() in exts:
                spec = _make_spec(p, _sibling_wav(p), "video", root, fake_markers, real_markers)
                specs[spec.clip_id] = spec

    return [specs[k] for k in sorted(specs)]


def dfdc_label(label: str) -> str:
    """Map a DFDC ``metadata.json`` label to ``"real"``/``"fake"`` (``FAKE`` -> fake)."""
    return "fake" if str(label).upper() == "FAKE" else "real"


def discover_dfdc(raw_root: Path | str) -> list[ClipSpec]:
    """Discover DFDC clips from the ``metadata.json`` files (Kaggle DFDC layout).

    Each DFDC part directory holds many ``.mp4`` plus one ``metadata.json`` mapping
    ``"<file>.mp4" -> {"label": "REAL"|"FAKE", "original": <source.mp4 for fakes>, ...}``.
    Labels come from that file (path markers don't apply to DFDC). Audio is read from
    the container (``kind="video"``, no sibling wav). Missing files are skipped.

    Args:
        raw_root: Root holding one or more DFDC part directories.

    Returns:
        Clips sorted by id, deduplicated.
    """
    root = Path(raw_root)
    specs: dict[str, ClipSpec] = {}
    for meta_path in root.rglob("metadata.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        part_dir = meta_path.parent
        for fname, info in meta.items():
            video = part_dir / fname
            if video.suffix.lower() not in _VIDEO_EXTENSIONS or not video.is_file():
                continue
            spec = ClipSpec(
                clip_id=derive_clip_id(video, root),
                label=dfdc_label(info.get("label", "")),
                frames_path=video,
                audio_path=None,  # audio embedded in the .mp4
                kind="video",
                rel_path=os.path.relpath(video, root),
            )
            specs[spec.clip_id] = spec
    return [specs[k] for k in sorted(specs)]


def discover_fakeavceleb(raw_root: Path | str) -> list[ClipSpec]:
    """Discover FakeAVCeleb clips: one video file each, labelled by its category folder.

    Only ``RealVideo-RealAudio`` is real (see :func:`fakeavceleb_label`). Audio is read from
    the container. Files outside the four categories are left out.

    Returns:
        Clips sorted by id, deduplicated.
    """
    root = Path(raw_root)
    specs: dict[str, ClipSpec] = {}
    for video in discover_videos(root):
        rel = os.path.relpath(video, root)  # the category must come from below the root
        label = fakeavceleb_label(rel)
        if label is None:
            continue
        specs[derive_clip_id(video, root)] = ClipSpec(
            clip_id=derive_clip_id(video, root), label=label, frames_path=video,
            audio_path=None, kind="video", rel_path=rel,
        )
    return [specs[k] for k in sorted(specs)]


def balanced_subset(clips: list[ClipSpec], max_clips: int) -> list[ClipSpec]:
    """Return at most ``max_clips`` clips, round-robin across labels (kept order).

    Useful for a quick first run: takes a label-balanced slice (e.g. some real +
    some fake) rather than the first N of a single class.
    """
    if max_clips is None or max_clips <= 0 or len(clips) <= max_clips:
        return clips
    by_label: dict[str | None, list[ClipSpec]] = {}
    for clip in clips:
        by_label.setdefault(clip.label, []).append(clip)
    pools = [iter(v) for v in by_label.values()]
    out: list[ClipSpec] = []
    while len(out) < max_clips:
        progressed = False
        for pool in pools:
            nxt = next(pool, None)
            if nxt is not None:
                out.append(nxt)
                progressed = True
                if len(out) >= max_clips:
                    break
        if not progressed:
            break
    return sorted(out, key=lambda c: c.clip_id)


def read_clip(
    spec: ClipSpec, *, reader: str = "auto", target_sample_rate: int | None = None
) -> VideoData:
    """Decode a :class:`ClipSpec` into a :class:`VideoData` (frames + audio)."""
    if spec.kind == "frames_dir":
        frames = read_frames_dir(spec.frames_path)
        audio, sr = load_audio(spec.audio_path, target_sample_rate=target_sample_rate)
        return VideoData(frames, _FRAMES_DIR_FPS, audio, sr, str(spec.frames_path))

    if spec.audio_path is not None:  # video container + sibling wav (DeepfakeTIMIT)
        vd = read_video(spec.frames_path, reader=reader, with_audio=False)
        audio, sr = load_audio(spec.audio_path, target_sample_rate=target_sample_rate)
        return VideoData(vd.frames, vd.fps, audio, sr, str(spec.frames_path))

    return read_video(spec.frames_path, reader=reader, target_sample_rate=target_sample_rate)
