"""Tests for the results registry: temporary folders only."""

from __future__ import annotations

import csv

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from avt2_dwf.evaluation import evaluator as evaluator_mod
from avt2_dwf.evaluation.registry import append_to_registry, registry_row
from tests.test_evaluator import _small_model, _ToyEvalDataset


def _rows(path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def test_append_creates_file_then_appends(tmp_path) -> None:
    path = tmp_path / "results" / "registry.csv"
    append_to_registry(path, {"run_id": "r1", "auc": 0.9})
    append_to_registry(path, {"run_id": "r2", "auc": 0.8})
    assert _rows(path) == [{"run_id": "r1", "auc": "0.9"}, {"run_id": "r2", "auc": "0.8"}]


def test_append_with_new_column_widens_header(tmp_path) -> None:
    path = tmp_path / "registry.csv"
    append_to_registry(path, {"run_id": "r1", "auc": 0.9})
    append_to_registry(path, {"run_id": "r2", "auc": 0.8, "eer": 0.1})
    assert _rows(path) == [
        {"run_id": "r1", "auc": "0.9", "eer": ""},
        {"run_id": "r2", "auc": "0.8", "eer": "0.1"},
    ]
    assert [p.name for p in tmp_path.iterdir()] == ["registry.csv"]  # no temp file left


def test_registry_row_fields() -> None:
    row = registry_row(
        run_id="dftimit", split="test", seed=42, git_sha="cafe", ckpt_git_sha=None,
        checkpoint="/x/best.pt", metrics={"acc": 0.5, "auc": 0.75},
    )
    assert list(row)[:7] == [
        "timestamp", "run_id", "split", "seed", "git_sha", "ckpt_git_sha", "checkpoint"
    ]
    assert row["ckpt_git_sha"] == "" and row["acc"] == 0.5 and row["auc"] == 0.75


def test_run_evaluation_appends_a_registry_row(tmp_path, monkeypatch) -> None:
    """End to end with a toy model and loader: one row per evaluation."""
    import avt2_dwf.data.dataloaders as dataloaders_mod
    from avt2_dwf.models.avt2_dwf import AVT2DWF

    model = _small_model()
    ckpt_dir = tmp_path / "outputs" / "checkpoints" / "toy"
    ckpt_dir.mkdir(parents=True)
    torch.save(
        {"model": model.state_dict(), "epoch": 3, "best": 0.7, "git_sha": "abc1234"},
        ckpt_dir / "best.pt",
    )
    monkeypatch.setattr(
        dataloaders_mod, "build_dataloader", lambda cfg, split: DataLoader(_ToyEvalDataset(), 4)
    )
    monkeypatch.setattr(AVT2DWF, "from_config", classmethod(lambda cls, cfg: _small_model()))
    monkeypatch.setattr(evaluator_mod, "git_sha", lambda: "cafe999")
    registry = tmp_path / "results" / "registry.csv"
    cfg = OmegaConf.create(
        {
            "seed": 7,
            "device": "cpu",
            "run_name": "toy",
            "data": {"name": "dftimit"},
            "model": {},
            "paths": {"output_root": str(tmp_path / "outputs"), "registry": str(registry)},
        }
    )

    metrics = evaluator_mod.run_evaluation(cfg, split="test")
    evaluator_mod.run_evaluation(cfg, split="val")

    rows = _rows(registry)
    assert [r["split"] for r in rows] == ["test", "val"]
    row = rows[0]
    assert row["run_id"] == "toy" and row["seed"] == "7"
    assert row["git_sha"] == "cafe999" and row["ckpt_git_sha"] == "abc1234"
    assert row["checkpoint"] == str(ckpt_dir / "best.pt")
    assert float(row["auc"]) == pytest.approx(metrics["auc"])
    assert float(row["acc"]) == pytest.approx(metrics["acc"])
