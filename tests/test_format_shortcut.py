"""Tests of the format-shortcut evaluation on synthetic scores and tensors."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from avt2_dwf.data.preprocessing.manifest import write_manifest
from avt2_dwf.evaluation import evaluator, format_shortcut
from avt2_dwf.evaluation.format_shortcut import (
    check_same_clips,
    condition_root,
    speaker_bootstrap,
)


def test_condition_root() -> None:
    assert condition_root("data/processed/dftimit", "orig").name == "dftimit"
    assert condition_root("data/processed/dftimit", "tous_crf23").name == "dftimit_tous_crf23"
    with pytest.raises(ValueError, match="Unknown re-encoding condition"):
        condition_root("x", "nope")


def test_speaker_bootstrap_pairs_conditions() -> None:
    labels = np.tile([0, 1], 8)
    speakers = np.repeat(["a", "b", "c", "d"], 4)
    perfect = labels.astype(float)

    results = speaker_bootstrap(
        labels, {"orig": perfect, "tous_crf23": -perfect}, speakers, n_draws=50
    )

    assert results["orig"]["auc"] == 1.0
    assert results["orig"]["ci95_diff_orig"] == [0.0, 0.0]
    assert results["tous_crf23"]["auc"] == 0.0
    assert results["tous_crf23"]["ci95_diff_orig"] == [-1.0, -1.0]
    assert results["tous_crf23"]["median_score_fake"] == -1.0


def _records(n_speakers: int = 10) -> list[dict]:
    records = []
    for i in range(n_speakers):
        for dataset, label in (("vidtimit", "real"), ("deepfaketimit", "fake")):
            records.append({"id": f"{label}__{dataset}__fab{i}__sa1", "label": label,
                            "path": "x", "num_frames": 4, "mfcc_time": 8})
    return records


def _write_processed(root, records) -> None:
    for record in records:
        clip = root / record["id"]
        clip.mkdir(parents=True)
        value = 1 if record["label"] == "fake" else 0
        torch.save(torch.full((4, 3, 8, 8), value, dtype=torch.uint8), clip / "frames.pt")
        torch.save(torch.zeros(4, 8), clip / "mfcc.pt")
    write_manifest(records, root / "metadata.csv")


def test_different_clip_lists_are_refused(tmp_path) -> None:
    _write_processed(tmp_path / "a", _records())
    _write_processed(tmp_path / "b", _records()[:-1])

    with pytest.raises(ValueError, match="same clips"):
        check_same_clips({"orig": tmp_path / "a", "tous_crf23": tmp_path / "b"})


def test_run_format_shortcut_writes_results(tmp_path, monkeypatch) -> None:
    for name in ("dftimit", "dftimit_tous_crf23"):
        _write_processed(tmp_path / name, _records())

    class MeanModel(torch.nn.Module):
        def forward(self, video, audio):
            score = video.float().flatten(1).mean(1)
            return torch.stack([torch.zeros_like(score), score], dim=1)

    monkeypatch.setattr(evaluator, "load_model", lambda *a: (MeanModel(), tmp_path, {}))
    cfg = OmegaConf.create({
        "seed": 42, "device": "cpu", "conditions": ["orig", "tous_crf23"], "run_name": "r",
        "paths": {"output_root": str(tmp_path / "outputs")},
        "model": {"face_transformer": {"pretrained": "imagenet"},
                  "audio_transformer": {"time_steps": 8}},
        "data": {"name": "dftimit", "processed_root": str(tmp_path / "dftimit"),
                 "train_split": 0.7, "val_split": 0.1, "test_split": 0.2, "balance_test": True,
                 "group_split": True, "n_frames": 4, "frame_stride": 1, "batch_size": 2,
                 "num_workers": 0},
    })

    results = format_shortcut.run_format_shortcut(cfg)

    out = tmp_path / "outputs" / "format_shortcut" / "r"
    assert json.loads((out / "results.json").read_text()) == results
    assert results["tous_crf23"]["auc"] == 1.0
    with open(out / "scores.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["condition"] for r in rows} == {"orig", "tous_crf23"}
    assert cfg.data.processed_root == str(tmp_path / "dftimit")
    assert cfg.model.face_transformer.pretrained is None
