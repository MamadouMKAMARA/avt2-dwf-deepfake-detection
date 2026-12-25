"""Manifest (``metadata.csv``) I/O, including the incremental writer used to resume.

A long preprocessing run (DFDC, FakeAVCeleb on a cluster) must survive a
crash (disk quota, GPU error, job time limit) without redoing the clips already done.
Each clip's row is appended and flushed to disk right *after* its tensors are saved, so
after a crash the manifest lists only clips whose ``frames.pt`` / ``mfcc.pt`` are complete.
A rerun reads it back with :func:`load_done_records` and skips those clips.
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from avt2_dwf.utils import ensure_dir

MANIFEST_FIELDS: tuple[str, ...] = ("id", "label", "path", "num_frames", "mfcc_time")
CLIP_FILES: tuple[str, ...] = ("frames.pt", "mfcc.pt")
_LABELS = ("real", "fake")
_INT_FIELDS = ("num_frames", "mfcc_time")


def write_manifest(
    records: list[dict], csv_path: Path | str, *, fieldnames: Sequence[str] | None = None
) -> None:
    """Write manifest ``records`` to ``csv_path``, atomically.

    The file is written next to its target then renamed over it, so a crash while
    writing never leaves a half-written manifest.

    Args:
        records: Rows to write (list of dicts).
        csv_path: Destination CSV.
        fieldnames: Header; defaults to the keys of the first record, or
            ``id, label, path`` when there are no records.
    """
    path = Path(csv_path)
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = list(records[0].keys()) if records else ["id", "label", "path"]
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def load_done_records(csv_path: Path | str, out_root: Path | str) -> dict[str, dict]:
    """Return the manifest rows whose clip is complete on disk, keyed by clip id.

    A row is dropped (so its clip is redone) when it is the unterminated last line of
    a crashed run, has a missing or malformed field, or when one of its tensor files
    (:data:`CLIP_FILES`) is missing under ``out_root / <id>``.

    Args:
        csv_path: Existing manifest (a missing file means nothing is done).
        out_root: Processed-data root holding one folder per clip.

    Returns:
        ``{clip_id: record}`` with integer ``num_frames`` / ``mfcc_time``.
    """
    path = Path(csv_path)
    if not path.is_file():
        return {}
    text = path.read_text()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]  # drop the line cut by a crash

    done: dict[str, dict] = {}
    for row in csv.DictReader(io.StringIO(text, newline="")):
        record = _parse_row(row)
        if record is not None and _tensors_on_disk(Path(out_root) / record["id"]):
            done[record["id"]] = record
    return done


def _parse_row(row: dict) -> dict | None:
    """Validate one CSV row; return a typed record or ``None`` if unusable."""
    if any(not row.get(key) for key in MANIFEST_FIELDS) or row["label"] not in _LABELS:
        return None
    record = {key: row[key] for key in MANIFEST_FIELDS}
    try:
        for key in _INT_FIELDS:
            record[key] = int(record[key])
    except ValueError:
        return None
    return record


def _tensors_on_disk(clip_dir: Path) -> bool:
    return all((clip_dir / name).is_file() for name in CLIP_FILES)


class IncrementalManifest:
    """Append-only manifest: one row flushed to disk per finished clip.

    Opening it (re)writes the file with ``records`` (the clips kept from a previous
    run), then each :meth:`append` adds one row and forces it to disk.

    Args:
        csv_path: Manifest path.
        records: Rows to start from.
    """

    def __init__(self, csv_path: Path | str, records: Iterable[dict] = ()) -> None:
        self.path = Path(csv_path)
        write_manifest(list(records), self.path, fieldnames=MANIFEST_FIELDS)
        self._fh = self.path.open("a", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=list(MANIFEST_FIELDS))

    def append(self, record: dict) -> None:
        """Add one row and make sure it reached the disk."""
        self._writer.writerow(record)
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        """Close the underlying file."""
        self._fh.close()

    def __enter__(self) -> IncrementalManifest:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
