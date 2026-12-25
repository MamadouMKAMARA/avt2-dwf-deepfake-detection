"""Tests for the fault-tolerant, resumable preprocessing loop.

No real media and no face detector: ``process_one`` is a stub that returns small
tensors, and a "corrupted clip" is simulated by a stub that raises like a decoder
would on a broken file.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import pytest

from avt2_dwf.data.preprocessing.clip_source import ClipSpec
from avt2_dwf.data.preprocessing.manifest import (
    MANIFEST_FIELDS,
    IncrementalManifest,
    load_done_records,
    write_manifest,
)
from avt2_dwf.data.preprocessing.pipeline import (
    PreprocessingParamsChangedError,
    ProcessedClip,
    process_clips,
)

torch = pytest.importorskip("torch")

_LOG = logging.getLogger("test_manifest")


def _spec(clip_id: str, label: str | None = "real") -> ClipSpec:
    path = Path("/raw") / f"{clip_id}.mp4"
    return ClipSpec(clip_id, label, path, None, "video", f"{clip_id}.mp4")


def _clips() -> list[ClipSpec]:
    return [_spec("a", "real"), _spec("b", "fake"), _spec("c", "real"), _spec("d", "fake")]


class _Stub:
    """Records which clips were processed; raises on ``corrupt`` ids."""

    def __init__(self, corrupt: tuple[str, ...] = (), crash_on: str | None = None) -> None:
        self.corrupt = corrupt
        self.crash_on = crash_on
        self.calls: list[str] = []

    def __call__(self, spec: ClipSpec) -> ProcessedClip:
        self.calls.append(spec.clip_id)
        if spec.clip_id == self.crash_on:  # whole process dies (job killed, OOM...)
            raise KeyboardInterrupt
        if spec.clip_id in self.corrupt:
            raise RuntimeError(f"Invalid data found when processing input: {spec.clip_id}")
        return ProcessedClip(
            faces=torch.zeros((3, 3, 8, 8), dtype=torch.uint8),
            mfcc=torch.zeros((4, 5)),
        )


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def test_corrupted_clip_is_logged_and_skipped(tmp_path, caplog) -> None:
    stub = _Stub(corrupt=("b",))
    with caplog.at_level(logging.ERROR, logger="test_manifest"):
        records, stats = process_clips(_clips(), tmp_path, stub, log=_LOG)

    assert [r["id"] for r in records] == ["a", "c", "d"]
    assert stats.processed == 3 and stats.errors == 1
    assert stats.failed == [
        {"id": "b", "reason": "RuntimeError: Invalid data found when processing input: b"}
    ]
    assert "b" in caplog.text and "RuntimeError" in caplog.text
    assert [r["id"] for r in _rows(tmp_path / "metadata.csv")] == ["a", "c", "d"]
    assert not (tmp_path / "b").exists()
    assert _rows(tmp_path / "skipped.csv") == [
        {"id": "b", "reason": "RuntimeError: Invalid data found when processing input: b"}
    ]


def test_unlabelled_clip_is_skipped_without_processing(tmp_path) -> None:
    stub = _Stub()
    clips = [_spec("a"), _spec("x", label=None)]
    records, stats = process_clips(clips, tmp_path, stub, log=_LOG)
    assert stub.calls == ["a"]
    assert stats.no_label == 1
    assert [r["id"] for r in records] == ["a"]


def test_crash_keeps_finished_clips_and_resume_skips_them(tmp_path) -> None:
    with pytest.raises(KeyboardInterrupt):
        process_clips(_clips(), tmp_path, _Stub(crash_on="c"), log=_LOG)

    # The manifest was written as the run went: a and b are on disk and listed.
    assert [r["id"] for r in _rows(tmp_path / "metadata.csv")] == ["a", "b"]

    second = _Stub()
    records, stats = process_clips(_clips(), tmp_path, second, log=_LOG)
    assert second.calls == ["c", "d"]  # a and b are not redone
    assert stats.resumed == 2 and stats.processed == 2
    assert [r["id"] for r in records] == ["a", "b", "c", "d"]
    rows = _rows(tmp_path / "metadata.csv")
    assert [r["id"] for r in rows] == ["a", "b", "c", "d"]
    assert list(rows[0]) == list(MANIFEST_FIELDS)


def test_failed_clip_is_retried_on_resume(tmp_path) -> None:
    process_clips(_clips(), tmp_path, _Stub(corrupt=("b",)), log=_LOG)
    second = _Stub()
    _, stats = process_clips(_clips(), tmp_path, second, log=_LOG)
    assert second.calls == ["b"]
    assert stats.resumed == 3 and stats.processed == 1 and stats.errors == 0


def test_resume_false_redoes_everything(tmp_path) -> None:
    process_clips(_clips(), tmp_path, _Stub(), log=_LOG)
    second = _Stub()
    process_clips(_clips(), tmp_path, second, resume=False, log=_LOG)
    assert second.calls == ["a", "b", "c", "d"]


_PARAMS = {"preprocessing": {"face": {"image_size": 224, "margin": 0.2}, "audio": {"n_mfcc": 40}}}


def _params(**face) -> dict:
    return {"preprocessing": {**_PARAMS["preprocessing"],
                              "face": {**_PARAMS["preprocessing"]["face"], **face}}}


def test_resume_refused_when_a_parameter_changed(tmp_path) -> None:
    """Resuming after ``image_size`` 224 -> 112 used to keep the 224 crops silently."""
    process_clips(_clips()[:2], tmp_path, _Stub(), params=_params(), log=_LOG)
    manifest_before = (tmp_path / "metadata.csv").read_bytes()

    stub = _Stub()
    with pytest.raises(PreprocessingParamsChangedError, match=r"preprocessing\.face\.image_size"):
        process_clips(_clips(), tmp_path, stub, params=_params(image_size=112), log=_LOG)
    assert stub.calls == []  # nothing reused, nothing redone
    assert (tmp_path / "metadata.csv").read_bytes() == manifest_before

    # Same values written differently (15 vs 15.0) are not a change.
    third = _Stub()
    process_clips(_clips(), tmp_path, third, params=_params(margin=0.2, image_size=224.0), log=_LOG)
    assert third.calls == ["c", "d"]

    # resume=false redoes every clip and records the new parameters.
    fourth = _Stub()
    process_clips(_clips(), tmp_path, fourth, resume=False, params=_params(image_size=112),
                  log=_LOG)
    assert fourth.calls == ["a", "b", "c", "d"]
    fifth = _Stub()
    process_clips(_clips(), tmp_path, fifth, params=_params(image_size=112), log=_LOG)
    assert fifth.calls == []


def test_no_clips_found_keeps_existing_manifest(tmp_path, caplog) -> None:
    """A wrong ``data.raw_root`` (no clip found) used to rewrite metadata.csv empty."""
    process_clips(_clips(), tmp_path, _Stub(), log=_LOG)
    before = (tmp_path / "metadata.csv").read_bytes()

    with caplog.at_level(logging.WARNING, logger="test_manifest"):
        records, stats = process_clips([], tmp_path, _Stub(), log=_LOG)
    assert records == [] and stats.processed == 0
    assert (tmp_path / "metadata.csv").read_bytes() == before
    assert "data.raw_root" in caplog.text

    second = _Stub()
    process_clips(_clips(), tmp_path, second, log=_LOG)
    assert second.calls == []  # the next, corrected run resumes everything

    # Without resume (or without a manifest yet), an empty run still writes the header.
    process_clips([], tmp_path / "fresh", _Stub(), log=_LOG)
    assert (tmp_path / "fresh" / "metadata.csv").read_text().splitlines() == ["id,label,path"]


def test_load_done_records_drops_incomplete_rows(tmp_path) -> None:
    for clip_id in ("a", "b"):
        (tmp_path / clip_id).mkdir()
        (tmp_path / clip_id / "frames.pt").write_bytes(b"x")
        (tmp_path / clip_id / "mfcc.pt").write_bytes(b"x")
    (tmp_path / "b" / "mfcc.pt").unlink()  # tensors incomplete -> redo
    manifest = tmp_path / "metadata.csv"
    manifest.write_text(
        "id,label,path,num_frames,mfcc_time\n"
        "a,real,a.mp4,3,5\n"
        "b,fake,b.mp4,3,5\n"
        "a2,real,a2.mp4,3"  # truncated last line (crash mid-write), no newline
    )
    done = load_done_records(manifest, tmp_path)
    assert done == {
        "a": {"id": "a", "label": "real", "path": "a.mp4", "num_frames": 3, "mfcc_time": 5}
    }


def test_load_done_records_without_manifest(tmp_path) -> None:
    assert load_done_records(tmp_path / "metadata.csv", tmp_path) == {}


def test_incremental_manifest_rows_are_on_disk_before_close(tmp_path) -> None:
    path = tmp_path / "metadata.csv"
    start = {"id": "a", "label": "real", "path": "a.mp4", "num_frames": 3, "mfcc_time": 5}
    with IncrementalManifest(path, [start]) as manifest:
        manifest.append({**start, "id": "b"})
        assert [r["id"] for r in _rows(path)] == ["a", "b"]


def test_write_manifest_is_atomic_and_keeps_explicit_header(tmp_path) -> None:
    path = tmp_path / "metadata.csv"
    write_manifest([], path, fieldnames=MANIFEST_FIELDS)
    with path.open(newline="") as fh:
        assert next(csv.reader(fh)) == list(MANIFEST_FIELDS)
    assert [p.name for p in tmp_path.iterdir()] == ["metadata.csv"]  # no temp file left
