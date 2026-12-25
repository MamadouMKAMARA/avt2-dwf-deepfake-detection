"""Tests of the speaker interval and of the run comparison (synthetic data, temp folders)."""

from __future__ import annotations

import csv

import numpy as np
import pytest
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from avt2_dwf.evaluation import evaluator as evaluator_mod
from avt2_dwf.evaluation.compare import (
    latest_rows,
    markdown_table,
    read_registry,
    run_comparison,
)
from avt2_dwf.evaluation.format_shortcut import speaker_interval
from avt2_dwf.evaluation.registry import append_to_registry, registry_row
from tests.test_evaluator import _small_model, _ToyEvalDataset


def _scores(n_speakers: int, per_speaker: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    speakers = np.repeat([f"s{i}" for i in range(n_speakers)], per_speaker)
    labels = np.tile([0, 1], n_speakers * per_speaker // 2)
    scores = labels + rng.normal(0, 1.0, labels.size)
    return labels, scores, speakers


def test_speaker_interval_with_enough_speakers() -> None:
    labels, scores, speakers = _scores(10)
    out = speaker_interval(labels, scores, speakers, n_draws=200)
    assert out["n_speakers"] == 10
    assert out["reason"] is None
    low, high = out["ci95"]
    assert 0.0 <= low < high <= 1.0
    assert out["ci95"] == speaker_interval(labels, scores, speakers, n_draws=200)["ci95"]


def test_speaker_interval_refused_with_one_speaker() -> None:
    labels, scores, _ = _scores(1)
    out = speaker_interval(labels, scores, np.array(["only"] * labels.size))
    assert out["ci95"] is None
    assert out["n_speakers"] == 1
    assert "speaker" in out["reason"]


def test_speaker_interval_refused_with_few_speakers_and_one_class() -> None:
    labels, scores, speakers = _scores(4)
    assert speaker_interval(labels, scores, speakers)["ci95"] is None
    labels, scores, speakers = _scores(10)
    out = speaker_interval(np.zeros_like(labels), scores, speakers)
    assert out["ci95"] is None and "class" in out["reason"]


def _inverted_speaker_data(n_per_speaker: int = 40, seed: int = 0):
    """5 speakers; the scores of the last one rank the clips the wrong way round."""
    rng = np.random.default_rng(seed)
    speakers = np.repeat([f"s{i}" for i in range(5)], n_per_speaker)
    labels = np.tile([0, 1], 5 * n_per_speaker // 2)
    scores = (2 * labels - 1) * 2.0 + rng.normal(0, 0.5, labels.size)
    scores[speakers == "s4"] *= -1
    return labels, scores, speakers


def test_speaker_interval_is_wide_when_one_speaker_disagrees() -> None:
    """Resampling clips would give a narrow interval; resampling speakers must not."""
    import torch

    from avt2_dwf.evaluation.metrics import auc, bootstrap_ci

    labels, scores, speakers = _inverted_speaker_data()
    out = speaker_interval(labels, scores, speakers, n_draws=400)
    low, high = out["ci95"]
    assert high - low > 0.2

    clips = bootstrap_ci(torch.tensor(scores), torch.tensor(labels), auc, n_resamples=400)
    assert clips.high - clips.low < 0.15  # what drawing clips would have said
    assert (high - low) > 2 * (clips.high - clips.low)


def test_speaker_interval_refused_when_too_many_draws_miss_a_class() -> None:
    # fakes only in s0-s1, reals only in s2-s4: about 9 % of the draws hold one class
    speakers = np.repeat([f"s{i}" for i in range(5)], 10)
    labels = np.where(np.isin(speakers, ["s0", "s1"]), 1, 0)
    scores = labels + np.random.default_rng(0).normal(0, 1, labels.size)
    out = speaker_interval(labels, scores, speakers, n_draws=1000)
    assert out["ci95"] is None
    assert 0 < out["n_valid_draws"] < 950 and out["n_draws"] == 1000
    assert "resamples" in out["reason"]
    # and the same data is accepted when the bar is lowered
    assert speaker_interval(labels, scores, speakers, n_draws=1000, min_valid=0.5)["ci95"]


def test_valid_draw_counts_reach_the_registry(tmp_path, monkeypatch) -> None:
    import torch

    import avt2_dwf.data.dataloaders as dataloaders_mod
    from avt2_dwf.models.avt2_dwf import AVT2DWF

    class _Speakers(_ToyEvalDataset):
        def __init__(self) -> None:
            super().__init__(40)
            self.records = [{"id": f"real__vidtimit__fab{i // 4}__s{i}"} for i in range(40)]

    ckpt_dir = tmp_path / "outputs" / "checkpoints" / "toy"
    ckpt_dir.mkdir(parents=True)
    torch.save({"model": _small_model().state_dict()}, ckpt_dir / "best.pt")
    monkeypatch.setattr(
        dataloaders_mod, "build_dataloader", lambda cfg, split: DataLoader(_Speakers(), 8)
    )
    monkeypatch.setattr(AVT2DWF, "from_config", classmethod(lambda cls, cfg: _small_model()))
    registry = tmp_path / "registry.csv"
    evaluator_mod.run_evaluation(_cfg(tmp_path, registry), split="test")
    row = read_registry(registry)[0]
    assert row["speaker_ci_draws"] == "1000"
    assert 950 <= int(row["speaker_ci_valid_draws"]) <= 1000


def _cfg(tmp_path, registry):
    return OmegaConf.create(
        {
            "seed": 7,
            "device": "cpu",
            "run_name": "toy",
            "data": {"name": "dftimit"},
            "model": {},
            "paths": {"output_root": str(tmp_path / "outputs"), "registry": str(registry)},
        }
    )


def test_run_evaluation_writes_interval_columns_and_predictions(tmp_path, monkeypatch) -> None:
    import torch

    import avt2_dwf.data.dataloaders as dataloaders_mod
    from avt2_dwf.models.avt2_dwf import AVT2DWF

    class _Speakers(_ToyEvalDataset):
        def __init__(self) -> None:
            super().__init__(40)
            self.records = [{"id": f"real__vidtimit__fab{i // 4}__s{i}"} for i in range(40)]

    model = _small_model()
    ckpt_dir = tmp_path / "outputs" / "checkpoints" / "toy"
    ckpt_dir.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "epoch": 1, "best": 0.5}, ckpt_dir / "best.pt")
    monkeypatch.setattr(
        dataloaders_mod, "build_dataloader", lambda cfg, split: DataLoader(_Speakers(), 8)
    )
    monkeypatch.setattr(AVT2DWF, "from_config", classmethod(lambda cls, cfg: _small_model()))
    registry = tmp_path / "results" / "registry.csv"

    evaluator_mod.run_evaluation(_cfg(tmp_path, registry), split="test")

    row = read_registry(registry)[0]
    assert row["n_test_speakers"] == "10"
    assert row["auc_ci95_speaker_low"] != "" and row["auc_ci95_speaker_high"] != ""
    assert row["speaker_ci_reason"] == ""
    with open(row["predictions"], newline="") as fh:
        preds = list(csv.DictReader(fh))
    assert len(preds) == 40 and {"id", "label", "speaker", "margin_fake"} <= set(preds[0])


def test_run_evaluation_refuses_interval_with_one_speaker(tmp_path, monkeypatch) -> None:
    import torch

    import avt2_dwf.data.dataloaders as dataloaders_mod
    from avt2_dwf.models.avt2_dwf import AVT2DWF

    class _One(_ToyEvalDataset):
        def __init__(self) -> None:
            super().__init__(20)
            self.records = [{"id": f"real__vidtimit__fab0__s{i}"} for i in range(20)]

    ckpt_dir = tmp_path / "outputs" / "checkpoints" / "toy"
    ckpt_dir.mkdir(parents=True)
    torch.save({"model": _small_model().state_dict()}, ckpt_dir / "best.pt")
    monkeypatch.setattr(
        dataloaders_mod, "build_dataloader", lambda cfg, split: DataLoader(_One(), 8)
    )
    monkeypatch.setattr(AVT2DWF, "from_config", classmethod(lambda cls, cfg: _small_model()))
    registry = tmp_path / "registry.csv"

    evaluator_mod.run_evaluation(_cfg(tmp_path, registry), split="test")

    row = read_registry(registry)[0]
    assert row["n_test_speakers"] == "1"
    assert row["auc_ci95_speaker_low"] == "" and row["auc_ci95_speaker_high"] == ""
    assert "speaker" in row["speaker_ci_reason"]


def _write_predictions(path, seed: int) -> None:
    labels, scores, speakers = _scores(10, seed=seed)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "label", "speaker", "margin_fake"])
        writer.writerows(zip(range(labels.size), labels, speakers, scores, strict=True))


def _fake_registry(tmp_path, *, predictions_for_a: bool = False):
    registry = tmp_path / "registry.csv"
    pred = tmp_path / "preds_b.csv"
    _write_predictions(pred, seed=3)
    pred_a = tmp_path / "preds_a.csv"
    _write_predictions(pred_a, seed=4)

    def add(run, split, auc, **extra):
        row = registry_row(
            run_id=run,
            split=split,
            seed=0,
            git_sha=None,
            ckpt_git_sha=None,
            checkpoint="x",
            metrics={"auc": auc, "eer": 0.2, **extra},
        )
        append_to_registry(registry, row)

    add("a", "test", 0.60)  # old row without interval columns
    add(
        "a",
        "test",
        0.70,
        auc_ci95_speaker_low=0.55,
        auc_ci95_speaker_high=0.85,
        n_test_speakers=12,  # latest row of "a"
        predictions=str(pred_a) if predictions_for_a else "",
    )
    add(
        "b",
        "test",
        0.80,
        auc_ci95_speaker_low="",
        auc_ci95_speaker_high="",
        n_test_speakers=1,
        speaker_ci_reason="1 speaker: interval refused",
        predictions=str(pred),
    )
    add("b", "val", 0.99)
    return registry


def test_latest_rows_keeps_last_row_per_run_and_split(tmp_path) -> None:
    rows = latest_rows(read_registry(_fake_registry(tmp_path)), ["a", "b"], "test")
    assert [r["run_id"] for r in rows] == ["a", "b"]
    assert float(rows[0]["auc"]) == 0.70


def test_latest_rows_unknown_run_is_an_error(tmp_path) -> None:
    with pytest.raises(ValueError, match="zzz"):
        latest_rows(read_registry(_fake_registry(tmp_path)), ["zzz"], "test")


def test_markdown_table_shows_interval_or_reason(tmp_path) -> None:
    rows = latest_rows(read_registry(_fake_registry(tmp_path)), ["a", "b"], "test")
    table = markdown_table(rows)
    lines = table.splitlines()
    assert lines[0].startswith("| run") and lines[1].startswith("|---")
    assert "0.700" in lines[2] and "[0.550, 0.850]" in lines[2] and "12" in lines[2]
    assert "refused" in lines[3] and "0.800" in lines[3]


def test_run_comparison_writes_table_and_roc(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "out"
    result = run_comparison(_fake_registry(tmp_path), ["a", "b"], "test", out)
    assert (out / "comparison.md").read_text().startswith("| run")
    assert (out / "roc.png").stat().st_size > 0
    assert result["roc_runs"] == ["b"]  # "a" has no per-clip predictions
    assert result["roc_skipped"] == {"a": "no per-clip predictions"}


def test_run_comparison_without_predictions_skips_figure(tmp_path) -> None:
    out = tmp_path / "out"
    result = run_comparison(_fake_registry(tmp_path), ["a"], "test", out)
    assert not (out / "roc.png").exists()
    assert result["roc_runs"] == []


def test_run_comparison_draws_two_superimposed_curves(tmp_path, monkeypatch) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib.axes

    plotted = []
    original = matplotlib.axes.Axes.plot
    monkeypatch.setattr(
        matplotlib.axes.Axes,
        "plot",
        lambda self, *a, **k: plotted.append(k.get("label")) or original(self, *a, **k),
    )
    out = tmp_path / "out"
    result = run_comparison(
        _fake_registry(tmp_path, predictions_for_a=True), ["a", "b"], "test", out
    )
    assert result["roc_runs"] == ["a", "b"] and result["roc_skipped"] == {}
    assert [label.split()[0] for label in plotted if label] == ["a", "b"]
    assert (out / "roc.png").stat().st_size > 0
