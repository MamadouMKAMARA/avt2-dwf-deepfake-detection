"""Unit tests for build_dataloader (Phase 3c), on synthetic .pt fixtures."""

from __future__ import annotations

import csv

import pytest
import torch
from omegaconf import OmegaConf

from avt2_dwf.data.dataloaders import build_dataloader, read_manifest
from avt2_dwf.data.preprocessing.balance import class_counts


def _write_clip(root, clip_id: str, *, n: int = 10, n_mfcc: int = 40, time: int = 60) -> None:
    clip_dir = root / clip_id
    clip_dir.mkdir(parents=True)
    torch.save(torch.zeros((n, 3, 8, 8), dtype=torch.uint8), clip_dir / "frames.pt")
    torch.save(torch.randn(n_mfcc, time), clip_dir / "mfcc.pt")


@pytest.fixture
def processed_root(tmp_path):
    """14 fake + 6 real clips (imbalanced) + metadata.csv."""
    records = []
    for i in range(14):
        cid = f"fake__{i}"
        _write_clip(tmp_path, cid)
        records.append({"id": cid, "label": "fake", "path": f"{cid}.mp4"})
    for i in range(6):
        cid = f"real__{i}"
        _write_clip(tmp_path, cid)
        records.append({"id": cid, "label": "real", "path": f"{cid}.mp4"})
    with (tmp_path / "metadata.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "label", "path"])
        writer.writeheader()
        writer.writerows(records)
    return tmp_path


def _cfg(processed_root) -> OmegaConf:
    return OmegaConf.create(
        {
            "seed": 0,
            "data": {
                "name": "dftimit",
                "processed_root": str(processed_root),
                "train_split": 0.7, "val_split": 0.1, "test_split": 0.2,
                "balance_test": True,
                "group_split": False,  # these tests check shapes/sizes/balance, not grouping
                "n_frames": 8, "frame_stride": 1,
                "batch_size": 4, "num_workers": 0, "pin_memory": False,
                "shuffle_train": True, "persistent_workers": False,
            },
            "model": {"audio_transformer": {"time_steps": 50}},
        }
    )


def test_train_batch_shapes(processed_root) -> None:
    """A train batch has the expected shapes/dtypes; labels are 0/1."""
    loader = build_dataloader(_cfg(processed_root), "train")
    batch = next(iter(loader))
    assert batch["video"].shape == (4, 8, 3, 8, 8)
    assert batch["video"].dtype == torch.float32
    assert batch["audio"].shape == (4, 40, 50)
    assert batch["label"].shape == (4,)
    assert set(batch["label"].tolist()).issubset({0, 1})


def test_split_sizes(processed_root) -> None:
    """7:1:2 over 20 clips (stratified): 14 train / 2 val / 4 test (pre-balance)."""
    cfg = _cfg(processed_root)
    cfg.data.balance_test = False
    assert len(build_dataloader(cfg, "train").dataset) == 14
    assert len(build_dataloader(cfg, "val").dataset) == 2
    assert len(build_dataloader(cfg, "test").dataset) == 4


def test_test_split_balanced_1to1(processed_root) -> None:
    """With balance_test, the test set is 1:1 real/fake."""
    loader = build_dataloader(_cfg(processed_root), "test")
    labels = [r["label"] for r in loader.dataset.records]
    counts = class_counts(labels)
    assert counts.get("real", 0) == counts.get("fake", 0)
    assert counts.get("real", 0) >= 1


@pytest.fixture
def grouped_root(tmp_path):
    """10 speakers, each with 1 real + 1 fake clip (DF-TIMIT-style ids) + manifest."""
    records = []
    for s in range(10):
        spk = f"fab{s}0"
        for cid, label in (
            (f"real__vidtimit__{spk}__video__sa1", "real"),
            (f"fake__hq__deepfaketimit__{spk}__sa1-video-fram1", "fake"),
        ):
            _write_clip(tmp_path, cid)
            records.append({"id": cid, "label": label, "path": f"{cid}.mp4"})
    with (tmp_path / "metadata.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "label", "path"])
        writer.writeheader()
        writer.writerows(records)
    return tmp_path


def test_grouped_split_no_speaker_leak_via_dataloader(grouped_root) -> None:
    """Default grouped split: no speaker is shared across train/val/test loaders."""
    from avt2_dwf.data.preprocessing.clip_source import derive_speaker

    cfg = _cfg(grouped_root)
    cfg.data.group_split = True
    cfg.data.balance_test = False  # keep every test clip to inspect speakers
    speakers = {
        split: {derive_speaker(r["id"]) for r in build_dataloader(cfg, split).dataset.records}
        for split in ("train", "val", "test")
    }
    assert speakers["train"].isdisjoint(speakers["test"])
    assert speakers["train"].isdisjoint(speakers["val"])
    assert speakers["val"].isdisjoint(speakers["test"])


def test_invalid_split_raises(processed_root) -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        build_dataloader(_cfg(processed_root), "holdout")


def test_read_manifest_missing(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Manifest not found"):
        read_manifest(tmp_path / "metadata.csv")


def test_batch_feeds_model(processed_root) -> None:
    """Capstone: a dataloader batch flows through AVT2DWF -> logits (B, 2)."""
    from avt2_dwf.models import AVT2DWF, DWF, AudioTransformer, Classifier, FaceTransformer

    loader = build_dataloader(_cfg(processed_root), "train")
    batch = next(iter(loader))  # video (4,8,3,8,8), audio (4,40,50)

    dim = 16
    model = AVT2DWF(
        FaceTransformer(image_size=8, patch_size=4, n_frames=8, embed_dim=dim, depth=1, num_heads=4),
        AudioTransformer(n_mfcc=40, time_steps=50, patch_size=(10, 10), embed_dim=dim, depth=1, num_heads=4),
        DWF(embed_dim=dim, num_heads=4, num_layers=1),
        Classifier(in_dim=2 * dim, hidden_dim=8, num_classes=2),
    )
    logits = model(batch["video"], batch["audio"])
    assert logits.shape == (batch["label"].shape[0], 2)
