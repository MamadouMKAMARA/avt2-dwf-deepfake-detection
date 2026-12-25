"""Tests du suivi d'expérience : Tracker jsonl branché dans Trainer.fit (14.1)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from torch import nn
from torch.utils.data import DataLoader

from avt2_dwf.training.optim import build_optimizer
from avt2_dwf.training.tracking import (
    JSONL_NAME,
    JsonlTracker,
    NullTracker,
    Tracker,
    build_tracker,
)
from avt2_dwf.training.trainer import Trainer
from tests.test_trainer import _small_model, _ToyDataset


def _trainer(ckpt_dir, *, max_epochs: int, tracker=None) -> Trainer:
    model = _small_model()
    return Trainer(
        model,
        build_optimizer({"name": "adamw", "lr": 1e-3}, model),
        None,
        nn.CrossEntropyLoss(),
        device="cpu",
        ckpt_dir=ckpt_dir,
        max_epochs=max_epochs,
        monitor="val_acc",
        mode="max",
        log_every_n_steps=0,
        tracker=tracker,
    )


def _loader() -> DataLoader:
    return DataLoader(_ToyDataset(), batch_size=4, shuffle=False)


def _read(path) -> list[dict]:
    # parse_constant refuse NaN/Infinity : le fichier doit être du JSON strict.
    def _strict(name):
        raise ValueError(name)

    return [json.loads(line, parse_constant=_strict) for line in path.read_text().splitlines()]


def test_fit_writes_expected_jsonl(tmp_path) -> None:
    ckpt = tmp_path / "ckpt"
    history = _trainer(ckpt, max_epochs=2).fit(_loader(), _loader())

    rows = _read(ckpt / JSONL_NAME)
    assert [r["kind"] for r in rows] == ["params", "metrics", "metrics"]
    params = rows[0]["params"]
    assert params["start_epoch"] == 0 and params["max_epochs"] == 2
    assert params["monitor"] == "val_acc" and params["device"] == "cpu"
    assert "git_sha" in params

    metrics = rows[1:]
    assert [r["step"] for r in metrics] == [0, 1]
    for row, rec in zip(metrics, history, strict=True):
        assert set(row) == {
            "time",
            "kind",
            "step",
            "train_loss",
            "val_acc",
            "val_auc",
            "val_loss",
            "lr",
        }
        assert row["lr"] == pytest.approx(1e-3)
        for key in ("train_loss", "val_acc", "val_auc", "val_loss"):
            assert row[key] == pytest.approx(rec[key])


def test_resume_appends_to_same_jsonl(tmp_path) -> None:
    ckpt = tmp_path / "ckpt"
    _trainer(ckpt, max_epochs=1).fit(_loader(), _loader())
    _trainer(ckpt, max_epochs=2).fit(_loader(), _loader())  # reprend à l'époque 1

    rows = _read(ckpt / JSONL_NAME)
    assert [r["kind"] for r in rows] == ["params", "metrics", "params", "metrics"]
    assert rows[2]["params"]["start_epoch"] == 1
    assert [r["step"] for r in rows if r["kind"] == "metrics"] == [0, 1]


def test_null_tracker_writes_nothing(tmp_path) -> None:
    ckpt = tmp_path / "ckpt"
    _trainer(ckpt, max_epochs=1, tracker=NullTracker()).fit(_loader(), _loader())
    assert not (ckpt / JSONL_NAME).exists()
    assert (ckpt / "last.pt").is_file()


def test_tracker_closed_even_on_error(tmp_path) -> None:
    class _Spy(NullTracker):
        closed = False

        def close(self) -> None:
            self.closed = True

    class _Boom:
        def __iter__(self):
            raise RuntimeError("boom")

    spy = _Spy()
    assert isinstance(spy, Tracker)
    with pytest.raises(RuntimeError, match="boom"):
        _trainer(tmp_path / "ckpt", max_epochs=1, tracker=spy).fit(_Boom())
    assert spy.closed


def test_jsonl_tracker_non_finite_becomes_null(tmp_path) -> None:
    path = tmp_path / "sub" / "m.jsonl"
    tracker = JsonlTracker(path)
    tracker.log_metrics({"val_auc": float("nan"), "best": float("-inf"), "acc": 0.5}, step=3)
    (row,) = _read(path)
    assert row["val_auc"] is None and row["best"] is None
    assert row["acc"] == 0.5 and row["step"] == 3


def test_build_tracker_falls_back_to_jsonl(tmp_path, caplog) -> None:
    log = logging.getLogger("test_tracking")
    with caplog.at_level(logging.WARNING, logger="test_tracking"):
        tracker = build_tracker({"use_wandb": True, "use_tensorboard": False}, tmp_path, log)
    assert isinstance(tracker, JsonlTracker)
    assert tracker.path == tmp_path / JSONL_NAME
    assert "use_wandb" in caplog.text and "jsonl" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="test_tracking"):
        build_tracker({}, tmp_path, log)
    assert caplog.text == ""


def test_run_training_writes_jsonl(tmp_path, monkeypatch) -> None:
    """run_training branche le tracker jsonl dans le dossier stable des checkpoints."""
    from omegaconf import OmegaConf

    import avt2_dwf.data.dataloaders as dataloaders_mod
    from avt2_dwf.models.avt2_dwf import AVT2DWF
    from avt2_dwf.training.trainer import run_training

    monkeypatch.setattr(dataloaders_mod, "build_dataloader", lambda cfg, split: _loader())
    monkeypatch.setattr(AVT2DWF, "from_config", classmethod(lambda cls, cfg: _small_model()))
    training = OmegaConf.load(Path(__file__).parents[1] / "configs" / "training" / "default.yaml")
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "device": "cpu",
            "run_name": "toy",
            "data": {"name": "dftimit"},
            "model": {},
            "training": OmegaConf.merge(training, {"epochs": 1, "log_every_n_steps": 0}),
            "paths": {"output_root": str(tmp_path / "outputs")},
            "logging": {"use_wandb": False, "use_tensorboard": False},
        }
    )

    history = run_training(cfg)

    rows = _read(tmp_path / "outputs" / "checkpoints" / "toy" / JSONL_NAME)
    assert [r["kind"] for r in rows] == ["params", "metrics"]
    assert rows[1]["train_loss"] == pytest.approx(history[0]["train_loss"])


class _Killed(BaseException):
    """Arrêt brutal simulé (SIGKILL/SIGTERM) : pas une Exception, rien ne l'attrape."""


def test_epoch_line_written_before_last_checkpoint(tmp_path, monkeypatch) -> None:
    """Job tué pendant la sauvegarde last.pt de l'époque 1 : sa ligne jsonl est déjà sur disque."""
    ckpt = tmp_path / "ckpt"
    real_save = Trainer._save
    seen: list[list[int]] = []

    def _save(self, name, epoch, best):
        # ce que le fichier contient au moment du checkpoint
        rows = _read(ckpt / JSONL_NAME)
        seen.append([r["step"] for r in rows if r["kind"] == "metrics"])
        if name == "last.pt" and epoch == 1:
            raise _Killed
        return real_save(self, name, epoch, best)

    monkeypatch.setattr(Trainer, "_save", _save)
    with pytest.raises(_Killed):
        _trainer(ckpt, max_epochs=3).fit(_loader(), _loader())

    rows = _read(ckpt / JSONL_NAME)
    assert [r["step"] for r in rows if r["kind"] == "metrics"] == [0, 1]
    assert seen[0] == [0]  # déjà là avant le premier last.pt
    assert seen[-1] == [0, 1]


def test_resume_after_kill_replays_epoch_last_line_wins(tmp_path, monkeypatch) -> None:
    """Tué entre la ligne jsonl et last.pt : la reprise refait l'époque, le step est en double."""
    ckpt = tmp_path / "ckpt"
    real_save = Trainer._save

    def _save(self, name, epoch, best):
        if name == "last.pt" and epoch == 1:
            raise _Killed
        return real_save(self, name, epoch, best)

    with monkeypatch.context() as m:
        m.setattr(Trainer, "_save", _save)
        with pytest.raises(_Killed):
            _trainer(ckpt, max_epochs=2).fit(_loader(), _loader())
    _trainer(ckpt, max_epochs=2).fit(_loader(), _loader())  # reprend à l'époque 1

    rows = _read(ckpt / JSONL_NAME)
    assert [r["kind"] for r in rows] == ["params", "metrics", "metrics", "params", "metrics"]
    assert rows[3]["params"]["start_epoch"] == 1
    assert [r["step"] for r in rows if r["kind"] == "metrics"] == [0, 1, 1]


def test_jsonl_tracker_fsyncs_each_line(tmp_path, monkeypatch) -> None:
    import avt2_dwf.training.tracking as tracking_mod

    calls: list[int] = []
    real_fsync = tracking_mod.os.fsync
    monkeypatch.setattr(tracking_mod.os, "fsync", lambda fd: (calls.append(fd), real_fsync(fd)))
    tracker = JsonlTracker(tmp_path / "m.jsonl")
    tracker.log_params({"a": 1})
    tracker.log_metrics({"acc": 0.5}, step=0)
    assert len(calls) == 2
