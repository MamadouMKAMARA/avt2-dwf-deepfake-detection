"""Leak checks on synthetic manifests, with and without leaks."""

from __future__ import annotations

import pytest

from avt2_dwf.data.leak_checks import HASH_CHECK, check_manifest, check_splits
from avt2_dwf.data.preprocessing.clip_source import derive_speaker
from avt2_dwf.data.splits import make_grouped_splits, make_splits


def _speaker(record: dict) -> str:
    return derive_speaker(str(record["id"]))


def _manifest(n_speakers: int = 12, **extra) -> list[dict]:
    records = []
    for s in range(n_speakers):
        for i in range(3):
            for label, dataset in (("real", "vidtimit"), ("fake", "deepfaketimit")):
                records.append(
                    {
                        "id": f"{label}__{dataset}__fab{s}0__s{i}",
                        "label": label,
                        "path": f"{label}/{s}/{i}",
                        **extra.get(label, {}),
                    }
                )
    return records


def test_grouped_split_has_no_leak() -> None:
    report = check_manifest(_manifest(), ratios=(0.7, 0.1, 0.2), seed=0, group_fn=_speaker)
    assert not report.leaks
    assert report.speaker_overlap == {} and report.duplicate_hashes == {}


def test_stratified_split_leaks_speakers() -> None:
    report = check_manifest(
        _manifest(), ratios=(0.7, 0.1, 0.2), seed=0, group_fn=_speaker, group_split=False
    )
    assert report.leaks
    assert report.speaker_overlap
    for splits in report.speaker_overlap.values():
        assert len(splits) > 1


def test_same_speaker_in_two_splits_is_named() -> None:
    splits = {
        "train": [{"id": "real__vidtimit__fab00__s1", "label": "real"}],
        "val": [{"id": "fake__deepfaketimit__fab00__s2", "label": "fake"}],
        "test": [{"id": "real__vidtimit__mxyz0__s1", "label": "real"}],
    }
    report = check_splits(splits, group_fn=_speaker)
    assert report.speaker_overlap == {"fab00": ["train", "val"]}


def test_identical_hash_across_splits_is_found() -> None:
    records = _manifest(sha256="")
    for i, r in enumerate(records):
        r["sha256"] = f"h{i}"
    splits = make_grouped_splits(records, group_fn=_speaker, seed=0)
    train_clip = splits["train"][0]
    splits["test"].append({**splits["test"][0], "id": "copy", "sha256": train_clip["sha256"]})
    report = check_splits(splits, group_fn=_speaker)
    assert report.duplicate_hashes == {train_clip["sha256"]: ["test", "train"]}
    assert report.leaks


def test_same_hash_inside_one_split_is_not_a_leak() -> None:
    splits = {
        "train": [
            {"id": "a__fab00", "label": "real", "sha256": "x"},
            {"id": "b__fab00", "label": "fake", "sha256": "x"},
        ],
        "val": [{"id": "c__fab10", "label": "real", "sha256": "y"}],
        "test": [{"id": "d__fab20", "label": "fake", "sha256": "z"}],
    }
    assert check_splits(splits, group_fn=lambda r: r["id"].split("__")[1]).duplicate_hashes == {}


def test_hashes_are_computed_from_files_under_root(tmp_path) -> None:
    for name, content in (("a.mp4", b"same"), ("b.mp4", b"same"), ("c.mp4", b"other")):
        (tmp_path / name).write_bytes(content)
    splits = {
        "train": [{"id": "a__s1", "label": "real", "path": "a.mp4"}],
        "val": [{"id": "c__s2", "label": "fake", "path": "c.mp4"}],
        "test": [{"id": "b__s3", "label": "fake", "path": "b.mp4"}],
    }
    report = check_splits(splits, group_fn=lambda r: r["id"], root=tmp_path)
    assert list(report.duplicate_hashes.values()) == [["test", "train"]]
    assert "file hash" not in report.not_checked


def test_without_hash_or_root_the_check_is_reported_as_not_made() -> None:
    report = check_manifest(_manifest(), ratios=(0.7, 0.1, 0.2), seed=0, group_fn=_speaker)
    assert "file hash" in report.not_checked


def test_format_gap_between_labels_is_flagged() -> None:
    extra = {
        "real": {"codec": "mjpeg", "bitrate": 900, "resolution": "512x384"},
        "fake": {"codec": "h264", "bitrate": 90, "resolution": "512x384"},
    }
    report = check_manifest(_manifest(**extra), ratios=(0.7, 0.1, 0.2), seed=0, group_fn=_speaker)
    assert set(report.format_gaps) == {"codec", "bitrate"}  # resolution is shared
    assert report.format_gaps["codec"] == {"real": ["mjpeg"], "fake": ["h264"]}
    assert not report.leaks  # a warning, not a leak
    assert "codec" in "\n".join(report.lines())


def test_same_formats_for_both_labels_are_not_flagged() -> None:
    shared = {"codec": "h264", "bitrate": 100, "resolution": "512x384"}
    report = check_manifest(
        _manifest(real=shared, fake=dict(shared)), ratios=(0.7, 0.1, 0.2), seed=0, group_fn=_speaker
    )
    assert report.format_gaps == {}
    assert report.not_checked == ["file hash"]


def test_missing_format_fields_are_not_checked_not_passed() -> None:
    report = check_manifest(_manifest(), ratios=(0.7, 0.1, 0.2), seed=0, group_fn=_speaker)
    assert {"codec", "bitrate", "resolution"} <= set(report.not_checked)
    assert report.format_gaps == {}


def test_check_splits_on_make_splits_input_type() -> None:
    splits = make_splits(_manifest(), seed=1)
    assert isinstance(check_splits(splits, group_fn=_speaker).speaker_overlap, dict)
    with pytest.raises(ValueError, match="ratios"):
        check_manifest(_manifest(), ratios=(0.5, 0.1, 0.1), seed=0, group_fn=_speaker)


def _image_folder(root, name: str, content: bytes, size=(16, 8)) -> None:
    import io

    from PIL import Image

    folder = root / name
    folder.mkdir(parents=True)
    for i in range(3):
        buffer = io.BytesIO()
        Image.new("RGB", size, (content[0] + i, 0, 0)).save(buffer, "JPEG")
        (folder / f"{i:03d}.jpg").write_bytes(buffer.getvalue())


def test_image_folders_are_hashed_by_content(tmp_path) -> None:
    _image_folder(tmp_path, "a", b"\x10")
    _image_folder(tmp_path, "b", b"\x10")  # same frames as a
    _image_folder(tmp_path, "c", b"\x80")
    splits = {
        "train": [{"id": "a__s1", "label": "real", "path": "a"}],
        "val": [{"id": "c__s2", "label": "real", "path": "c"}],
        "test": [{"id": "b__s3", "label": "real", "path": "b"}],
    }
    report = check_splits(splits, group_fn=lambda r: r["id"], root=tmp_path)
    assert list(report.duplicate_hashes.values()) == [["test", "train"]]
    assert HASH_CHECK not in report.not_checked


def test_format_is_read_from_sources_when_the_manifest_lacks_it(tmp_path) -> None:
    pytest.importorskip("av")
    from tests.test_reencode import _frames, _require_x264

    _require_x264()
    from avt2_dwf.data.preprocessing.reencode import encode_h264

    _image_folder(tmp_path, "real_clip", b"\x10", size=(48, 32))
    (tmp_path / "fake_clip.avi").write_bytes(encode_h264(_frames(5), 23))
    splits = {
        "train": [{"id": "r__s1", "label": "real", "path": "real_clip"}],
        "val": [{"id": "f__s2", "label": "fake", "path": "fake_clip.avi"}],
        "test": [],
    }
    report = check_splits(splits, group_fn=lambda r: r["id"], root=tmp_path)
    assert report.format_gaps["codec"] == {"real": ["jpeg"], "fake": ["h264"]}
    assert "bitrate" in report.not_checked  # image folders have none: not "passed"
    assert "resolution" not in report.format_gaps  # both 48x32: shared


def test_a_field_known_for_one_label_only_is_not_checked() -> None:
    records = _manifest(real={"codec": "jpeg"})
    report = check_manifest(records, ratios=(0.7, 0.1, 0.2), seed=0, group_fn=_speaker)
    assert "codec" in report.not_checked and "codec" not in report.format_gaps
