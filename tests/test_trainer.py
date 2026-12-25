"""Tests for the training loop, resume and overfit sanity (Phase 9b)."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from avt2_dwf.models import AVT2DWF, DWF, AudioTransformer, Classifier, FaceTransformer
from avt2_dwf.training.optim import build_optimizer
from avt2_dwf.training.trainer import Trainer, resolve_device


class _ToyDataset(Dataset):
    """Linearly separable toy clips: class 1 = high values, class 0 = low."""

    def __init__(self, n_per_class: int = 6) -> None:
        torch.manual_seed(0)
        self.items: list[dict] = []
        for label in (0, 1):
            base = 1.0 if label == 1 else -1.0
            for _ in range(n_per_class):
                self.items.append(
                    {
                        "video": base + 0.01 * torch.randn(4, 3, 8, 8),
                        "audio": base + 0.01 * torch.randn(40, 50),
                        "label": torch.tensor(label, dtype=torch.long),
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def _small_model() -> nn.Module:
    dim = 16
    return AVT2DWF(
        FaceTransformer(image_size=8, patch_size=4, n_frames=4, embed_dim=dim, depth=1, num_heads=4),
        AudioTransformer(n_mfcc=40, time_steps=50, patch_size=(10, 10), embed_dim=dim, depth=1, num_heads=4),
        DWF(embed_dim=dim, num_heads=4, num_layers=1),
        Classifier(in_dim=2 * dim, hidden_dim=8, num_classes=2),
    )


def _loader() -> DataLoader:
    return DataLoader(_ToyDataset(), batch_size=4, shuffle=True)


def _make_trainer(tmp_path, *, max_epochs: int):
    model = _small_model()
    return Trainer(
        model,
        build_optimizer({"name": "adamw", "lr": 1e-3}, model),
        None,
        nn.CrossEntropyLoss(),
        device="cpu",
        ckpt_dir=tmp_path / "ckpt",
        max_epochs=max_epochs,
        monitor="val_acc",
        mode="max",
        log_every_n_steps=0,
    )


def test_resolve_device_falls_back_to_cpu() -> None:
    assert resolve_device("cuda") in ("cpu", "cuda")  # cpu when no GPU
    assert resolve_device("cpu") == "cpu"


def test_fit_runs_and_checkpoints(tmp_path) -> None:
    loader = _loader()
    history = _make_trainer(tmp_path, max_epochs=2).fit(loader, loader)
    assert len(history) == 2
    assert (tmp_path / "ckpt" / "last.pt").is_file()


def test_resume_continues_from_last_epoch(tmp_path) -> None:
    loader = _loader()
    _make_trainer(tmp_path, max_epochs=2).fit(loader, loader)  # epochs 0,1
    history = _make_trainer(tmp_path, max_epochs=4).fit(loader, loader)  # resume -> 2,3
    assert [h["epoch"] for h in history] == [2, 3]


def test_overfit_tiny_dataset(tmp_path) -> None:
    """Sanity (M3): the loop drives train accuracy high on separable data."""
    loader = _loader()
    trainer = _make_trainer(tmp_path, max_epochs=50)
    trainer.fit(loader, loader)
    acc = trainer.validate(loader)["val_acc"]
    assert acc >= 0.9


def test_save_resolved_config(tmp_path) -> None:
    """The resolved config is written next to the checkpoints and reloads identically."""
    from omegaconf import OmegaConf

    from avt2_dwf.training.trainer import save_resolved_config

    cfg = OmegaConf.create({"seed": 42, "model": {"embed_dim": 384}})
    path = save_resolved_config(cfg, tmp_path / "ckpt")
    assert path.is_file()
    assert OmegaConf.load(path) == cfg


# --- guard-rails ------------------------------------------------------------------


def test_checkpoint_records_git_sha(tmp_path, monkeypatch) -> None:
    import avt2_dwf.training.trainer as trainer_mod

    monkeypatch.setattr(trainer_mod, "git_sha", lambda: "abc1234")
    loader = _loader()
    _make_trainer(tmp_path, max_epochs=1).fit(loader, loader)
    for name in ("last.pt", "best.pt"):
        state = torch.load(tmp_path / "ckpt" / name, weights_only=False)
        assert state["git_sha"] == "abc1234"


def test_warn_if_config_changed_on_resume(tmp_path, caplog) -> None:
    import logging

    from omegaconf import OmegaConf

    from avt2_dwf.training.trainer import save_resolved_config, warn_if_config_changed

    ckpt = tmp_path / "ckpt"
    old = OmegaConf.create({"seed": 42, "training": {"lr": 1e-4, "epochs": 10}})
    save_resolved_config(old, ckpt)
    (ckpt / "last.pt").write_bytes(b"")  # a run to resume exists
    new = OmegaConf.create({"seed": 42, "training": {"lr": 3e-4, "epochs": 10}, "extra": 1})
    log = logging.getLogger("test_resume_guard")
    with caplog.at_level(logging.WARNING, logger="test_resume_guard"):
        changes = warn_if_config_changed(new, ckpt, log)
    assert changes == ["extra: <absent> -> 1", "training.lr: 0.0001 -> 0.0003"]
    assert "config differs" in caplog.text
    # identical config -> no warning
    assert warn_if_config_changed(old, ckpt, log) == []


def test_warn_if_config_changed_silent_without_resume(tmp_path) -> None:
    import logging

    from omegaconf import OmegaConf

    from avt2_dwf.training.trainer import save_resolved_config, warn_if_config_changed

    ckpt = tmp_path / "ckpt"
    save_resolved_config(OmegaConf.create({"seed": 1}), ckpt)  # config but no last.pt
    changes = warn_if_config_changed(OmegaConf.create({"seed": 2}), ckpt, logging.getLogger("t"))
    assert changes == []
