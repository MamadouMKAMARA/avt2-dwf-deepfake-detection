"""Leak checks on a train/val/test split of a manifest.

Three checks, made on the same split the data loader builds:

* **speaker overlap**: an identity (as given by ``group_fn``) present in two splits. Leak.
* **duplicate files**: one file hash present in two splits. Leak. The hash is the manifest's
  ``sha256`` column when every record has one, else the SHA-256 of ``root / path``: of the
  file, or, for a folder of images (VidTIMIT), of the sorted names and hashes of the files it
  holds. Otherwise the check is reported as not made.
* **format gap**: a manifest field (codec, bitrate, resolution) whose values for the real clips
  and for the fake clips do not overlap (disjoint sets, or disjoint numeric ranges). A model
  could separate the classes by that field alone, as with JPEG vs H.264 in DF-TIMIT.
  Warning, not a leak. The manifest does not carry these fields (its columns are fixed and
  resuming a run checks them), so with ``root`` they are read from the source files (PyAV for
  videos, Pillow for image folders). Without ``root`` and without the columns: not checked.

A field or a hash that cannot be read is listed in ``not_checked``: it never counts as passed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from avt2_dwf.data.splits import make_grouped_splits, make_splits

FORMAT_FIELDS: tuple[str, ...] = ("codec", "bitrate", "resolution")
HASH_CHECK = "file hash"


@dataclass
class LeakReport:
    """Result of :func:`check_splits`.

    Attributes:
        speaker_overlap: identity -> sorted splits holding it (two or more).
        duplicate_hashes: file hash -> sorted splits holding it (two or more).
        format_gaps: field -> ``{label: values}`` for the fields that separate the labels.
        not_checked: checks that could not be made (missing fields, no hash, no files).
    """

    speaker_overlap: dict[str, list[str]] = field(default_factory=dict)
    duplicate_hashes: dict[str, list[str]] = field(default_factory=dict)
    format_gaps: dict[str, dict[str, list]] = field(default_factory=dict)
    not_checked: list[str] = field(default_factory=list)

    @property
    def leaks(self) -> bool:
        """True when an identity or a file is in two splits."""
        return bool(self.speaker_overlap or self.duplicate_hashes)

    def lines(self) -> list[str]:
        """Human-readable report, one finding per line."""
        out = [f"LEAK speaker {k} in {', '.join(v)}" for k, v in self.speaker_overlap.items()]
        out += [
            f"LEAK file hash {k[:12]} in {', '.join(v)}" for k, v in self.duplicate_hashes.items()
        ]
        out += [f"WARNING format gap on {k}: {v}" for k, v in self.format_gaps.items()]
        out += [f"NOT CHECKED {name}" for name in self.not_checked]
        return out or ["no leak found"]


def _spread(splits_of: dict[str, set[str]]) -> dict[str, list[str]]:
    return {k: sorted(v) for k, v in splits_of.items() if len(v) > 1}


def hash_path(path: Path) -> str | None:
    """SHA-256 of a file, or of a folder (sorted relative names and file hashes); ``None`` if absent."""
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if path.is_dir():
        digest = hashlib.sha256()
        for item in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(f"{item.relative_to(path).as_posix()}:".encode())
            digest.update(hashlib.sha256(item.read_bytes()).digest())
        return digest.hexdigest()
    return None


def probe_format(path: Path) -> dict:
    """``codec``, ``bitrate`` (bit/s) and ``resolution`` (``WxH``) of a video file or image folder.

    Missing information is left out (an image folder has no bitrate). Unreadable: ``{}``.
    """
    try:
        if path.is_dir():
            from PIL import Image

            first = next(p for p in sorted(path.rglob("*")) if p.is_file())
            with Image.open(first) as image:
                return {
                    "codec": (image.format or first.suffix[1:]).lower(),
                    "resolution": f"{image.width}x{image.height}",
                }
        import av

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            info = {
                "codec": stream.codec_context.name,
                "resolution": f"{stream.codec_context.width}x{stream.codec_context.height}",
            }
            bitrate = stream.bit_rate or container.bit_rate
            if bitrate:
                info["bitrate"] = int(bitrate)
            return info
    except Exception:  # noqa: BLE001 - an unreadable file is "not checked", not a crash
        return {}


def _file_hashes(splits: dict[str, list[dict]], hash_field: str, root: Path | None) -> dict | None:
    """``(split, hash)`` pairs, or ``None`` when the hash cannot be known for every record."""
    records = [(name, r) for name, recs in splits.items() for r in recs]
    if records and all(r.get(hash_field) for _, r in records):
        return {(name, str(r[hash_field])) for name, r in records}
    if root is None:
        return None
    pairs = set()
    for name, r in records:
        digest = hash_path(root / str(r.get("path", "")))
        if digest is None:
            return None
        pairs.add((name, digest))
    return pairs


def _values_by_label(records: list[dict], name: str) -> dict[str, list] | None:
    values: dict[str, set] = {}
    for r in records:
        if r.get(name) not in (None, ""):
            values.setdefault(str(r["label"]), set()).add(r[name])
    if len(values) < 2:  # a gap needs values for both labels
        return None
    return {k: sorted(v, key=str) for k, v in values.items()}


def _is_gap(by_label: dict[str, list]) -> bool:
    if len(by_label) < 2:
        return False
    groups = list(by_label.values())
    try:
        ranges = [(min(float(v) for v in g), max(float(v) for v in g)) for g in groups]
    except (TypeError, ValueError):
        sets = [set(map(str, g)) for g in groups]
        return not set.intersection(*sets)
    return max(lo for lo, _ in ranges) > min(hi for _, hi in ranges)


def _present(record: dict) -> dict:
    return {k: v for k, v in record.items() if v not in (None, "")}


def check_splits(
    splits: dict[str, list[dict]],
    *,
    group_fn: Callable[[dict], object],
    root: Path | str | None = None,
    hash_field: str = "sha256",
    format_fields: Sequence[str] = FORMAT_FIELDS,
) -> LeakReport:
    """Run the three checks on ``splits`` (``{"train": [...], "val": [...], "test": [...]}``).

    Args:
        splits: Records of each split (dicts with ``label``, and optionally ``path``,
            ``sha256``, ``codec``, ``bitrate``, ``resolution``).
        group_fn: Record -> identity (the function the grouped split uses).
        root: Folder that ``path`` is relative to, to hash the files when the manifest has no hash.
        hash_field: Manifest column holding a file hash.
        format_fields: Manifest columns compared between labels.
    """
    report = LeakReport()

    seen: dict[str, set[str]] = {}
    for name, recs in splits.items():
        for r in recs:
            seen.setdefault(str(group_fn(r)), set()).add(name)
    report.speaker_overlap = _spread(seen)

    pairs = _file_hashes(splits, hash_field, Path(root) if root is not None else None)
    if pairs is None:
        report.not_checked.append(HASH_CHECK)
    else:
        by_hash: dict[str, set[str]] = {}
        for name, digest in pairs:
            by_hash.setdefault(digest, set()).add(name)
        report.duplicate_hashes = _spread(by_hash)

    everything = [r for recs in splits.values() for r in recs]
    if root is not None and any(
        all(r.get(name) in (None, "") for r in everything) for name in format_fields
    ):
        everything = [
            {**probe_format(Path(root) / str(r.get("path", ""))), **_present(r)} for r in everything
        ]
    for name in format_fields:
        by_label = _values_by_label(everything, name)
        if by_label is None:
            report.not_checked.append(name)
        elif _is_gap(by_label):
            report.format_gaps[name] = by_label
    return report


def check_manifest(
    records: Sequence[dict],
    *,
    ratios: tuple[float, float, float],
    seed: int,
    group_fn: Callable[[dict], object],
    group_split: bool = True,
    root: Path | str | None = None,
) -> LeakReport:
    """Split ``records`` as the data loader does, then :func:`check_splits` the result.

    ``group_split=False`` checks the label-stratified split, which does not keep an identity
    in one split (kept to show the leak it causes).

    Raises:
        ValueError: ``ratios`` does not sum to 1.
    """
    if group_split:
        splits = make_grouped_splits(records, ratios=ratios, seed=seed, group_fn=group_fn)
    else:
        splits = make_splits(records, ratios=ratios, seed=seed)
    return check_splits(splits, group_fn=group_fn, root=root)
