"""Fault-tolerant, resumable loop over clips.

:func:`process_clips` runs a per-clip function over a clip list. A clip that raises is
logged and skipped; each finished clip is appended to ``metadata.csv`` at once (see
:mod:`manifest`), so a crashed run can be resumed without redoing finished clips.
The preprocessing parameters are saved next to the manifest (``preprocessing_params.json``):
a resumed run whose parameters differ is refused, so old tensors are never mixed with new
ones. Kept apart from :mod:`pipeline` so it can be tested without a face detector.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from avt2_dwf.data.preprocessing.manifest import (
    MANIFEST_FIELDS,
    IncrementalManifest,
    load_done_records,
    write_manifest,
)
from avt2_dwf.utils import ensure_dir, get_logger

PARAMS_NAME = "preprocessing_params.json"

if TYPE_CHECKING:
    import torch

    from avt2_dwf.data.preprocessing.clip_source import ClipSpec


@dataclass(frozen=True)
class ProcessedClip:
    """The tensors produced from one video.

    Attributes:
        faces: ``(N, 3, image_size, image_size)`` uint8 RGB.
        mfcc: ``(n_mfcc, time)`` float MFCC features.
    """

    faces: torch.Tensor
    mfcc: torch.Tensor


def save_clip(out_dir: Path | str, faces: torch.Tensor, mfcc: torch.Tensor) -> None:
    """Write ``frames.pt`` and ``mfcc.pt`` into ``out_dir`` (created if needed)."""
    import torch

    out = ensure_dir(out_dir)
    torch.save(faces, out / "frames.pt")
    torch.save(mfcc, out / "mfcc.pt")


class PreprocessingParamsChangedError(RuntimeError):
    """A resumed run would reuse clips made with other preprocessing parameters."""


def _normalize(value: object) -> object:
    """JSON-ready copy where ints and floats compare equal (``15`` == ``15.0``)."""
    if isinstance(value, Mapping):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return value


def _changed_keys(old: object, new: object, prefix: str = "") -> list[str]:
    """Dotted paths whose value differs between two normalized parameter trees."""
    if isinstance(old, dict) and isinstance(new, dict):
        keys = sorted(set(old) | set(new))
        return [k for key in keys
                for k in _changed_keys(old.get(key), new.get(key), f"{prefix}{key}.")]
    return [] if old == new else [prefix.rstrip(".") or "<root>"]


def _write_params(path: Path, params: object) -> None:
    """Write ``params`` as JSON atomically (temp file then rename)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _check_params(
    out_root: Path, params: Mapping, *, reusing: bool, log: logging.Logger
) -> None:
    """Refuse to reuse clips made with other parameters, then record the current ones.

    Raises:
        PreprocessingParamsChangedError: ``reusing`` is true and ``preprocessing_params.json``
            holds different values. Nothing is written in that case.
    """
    path = out_root / PARAMS_NAME
    current = _normalize(params)
    if reusing:
        if not path.is_file():
            log.warning("Resume: no %s from the previous run, parameters cannot be "
                        "checked; recording the current ones.", PARAMS_NAME)
        else:
            changed = _changed_keys(json.loads(path.read_text()), current)
            if changed:
                raise PreprocessingParamsChangedError(
                    f"Preprocessing parameters changed since the clips in {out_root} were made "
                    f"({', '.join(changed)}). Set preprocessing.resume=false to redo every clip, "
                    "or use another data.processed_root."
                )
    _write_params(path, current)


@dataclass
class LoopStats:
    """Counters of one :func:`process_clips` run.

    Attributes:
        processed: Clips processed in this run.
        resumed: Clips skipped because a previous run already finished them.
        no_label: Clips skipped because no label marker matched.
        failed: ``{"id", "reason"}`` of clips that raised (logged, then skipped).
        labels: Label counts over all clips in the manifest (resumed included).
    """

    processed: int = 0
    resumed: int = 0
    no_label: int = 0
    failed: list[dict] = field(default_factory=list)
    labels: dict[str, int] = field(default_factory=lambda: {"real": 0, "fake": 0})

    @property
    def errors(self) -> int:
        """Number of clips that failed."""
        return len(self.failed)


def process_clips(
    clips: list[ClipSpec],
    out_root: Path | str,
    process_one: Callable[[ClipSpec], ProcessedClip],
    *,
    resume: bool = True,
    params: Mapping | None = None,
    log: logging.Logger | None = None,
) -> tuple[list[dict], LoopStats]:
    """Process ``clips`` one by one; a failing clip is logged and skipped.

    Fault tolerance: any ``Exception`` from ``process_one`` (corrupted
    file, no face, GPU or disk error...) is logged with the clip id and the loop moves
    on. Each finished clip is written to ``out_root/metadata.csv`` at once, so an
    interrupted run can be resumed: with ``resume=True`` clips already listed there
    (and whose tensors are on disk) are not redone; failed clips are retried.

    With ``params``, the run's preprocessing parameters are compared with the ones saved
    by the previous run before any clip is reused, and saved for the next one.
    An empty ``clips`` list (e.g. a wrong ``data.raw_root``) never wipes an existing
    manifest when ``resume`` is true.

    Args:
        clips: Clips to process, in order.
        out_root: Processed-data root (``<id>/frames.pt``, ``<id>/mfcc.pt``, manifest).
        process_one: Reads and transforms one clip.
        resume: Reuse the clips finished by a previous run.
        params: Parameters that shape the tensors (face, audio, video, label markers).
            ``None`` skips the check.
        log: Logger (default: the ``preprocess`` logger).

    Returns:
        The manifest records (in ``clips`` order) and the run's :class:`LoopStats`.
        Failed and unlabelled clips are also written to ``out_root/skipped.csv``.

    Raises:
        PreprocessingParamsChangedError: ``resume`` would reuse clips made with other ``params``.
    """
    log = log or get_logger("preprocess")
    out_root = Path(out_root)
    manifest_path = out_root / "metadata.csv"
    if not clips:
        if resume and manifest_path.is_file():
            log.warning("No clips to process: %s kept as is (check data.raw_root).",
                        manifest_path)
        else:
            write_manifest([], manifest_path)
        return [], LoopStats()

    wanted = {c.clip_id for c in clips}
    done = load_done_records(manifest_path, out_root) if resume else {}
    by_id = {cid: rec for cid, rec in done.items() if cid in wanted}
    if params is not None:
        _check_params(ensure_dir(out_root), params, reusing=bool(by_id), log=log)
    if by_id:
        log.info("Resume: %d clip(s) already processed, skipped.", len(by_id))

    stats = LoopStats()
    skipped: list[dict] = []
    with IncrementalManifest(manifest_path, by_id.values()) as manifest:
        for idx, spec in enumerate(clips, 1):
            if spec.label is None:
                log.warning("[%d/%d] ✗ No label for %s (no marker matched), skipped",
                            idx, len(clips), spec.clip_id)
                stats.no_label += 1
                skipped.append({"id": spec.clip_id, "reason": "no_label"})
                continue
            if spec.clip_id in by_id:
                stats.resumed += 1
                continue

            t0 = time.time()
            try:
                clip = process_one(spec)
                save_clip(out_root / spec.clip_id, clip.faces, clip.mfcc)
            except Exception as exc:  # noqa: BLE001 - one bad clip must not stop the run
                reason = f"{type(exc).__name__}: {exc}"
                log.error("[%d/%d] ✗ %s skipped: %s", idx, len(clips), spec.clip_id, reason)
                stats.failed.append({"id": spec.clip_id, "reason": reason})
                skipped.append({"id": spec.clip_id, "reason": reason})
                continue

            record = {
                "id": spec.clip_id,
                "label": spec.label,
                "path": spec.rel_path,
                "num_frames": int(clip.faces.shape[0]),
                "mfcc_time": int(clip.mfcc.shape[1]),
            }
            manifest.append(record)
            by_id[spec.clip_id] = record
            stats.processed += 1
            log.info("[%d/%d] ✓ %s [%s] in %.2f sec", idx, len(clips), spec.clip_id,
                     spec.label, time.time() - t0)

    records = [by_id[c.clip_id] for c in clips if c.clip_id in by_id]
    write_manifest(records, manifest_path, fieldnames=MANIFEST_FIELDS)
    write_manifest(skipped, out_root / "skipped.csv", fieldnames=("id", "reason"))
    for rec in records:
        stats.labels[rec["label"]] += 1
    return records, stats
