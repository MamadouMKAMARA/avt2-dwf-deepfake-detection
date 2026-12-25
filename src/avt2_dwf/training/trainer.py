"""Training loop with checkpointing and resume (Phase 9b).

`Trainer` runs the epoch loop (train -> validate -> schedule -> checkpoint ->
early stop) and supports **resume**: the full state (model, optimizer,
scheduler, epoch, best metric, RNG) is saved to a *stable* run directory each
epoch, so a killed/relaunched job continues where it stopped (job time limit,
see ``slurm/train.sbatch``).

`run_training(cfg)` is the orchestration entry point behind ``scripts/train.py``.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from avt2_dwf.evaluation.metrics import compute_metrics
from avt2_dwf.training.tracking import JSONL_NAME, JsonlTracker, build_tracker
from avt2_dwf.utils import ensure_dir, get_logger, resolve_device
from avt2_dwf.utils.git import git_sha

if TYPE_CHECKING:
    from collections.abc import Iterable

    from omegaconf import DictConfig
    from torch.utils.data import DataLoader

    from avt2_dwf.training.tracking import Tracker


def save_resolved_config(cfg: DictConfig, ckpt_dir: Path | str) -> Path:
    """Écrire la config résolue à côté des checkpoints (reproductibilité).

    Permet de recharger le modèle plus tard avec la **même** architecture, sans avoir à se
    souvenir des overrides (ex. ``model=avt2_dwf_small``).
    """
    from omegaconf import OmegaConf

    path = ensure_dir(ckpt_dir) / "config.yaml"
    OmegaConf.save(config=cfg, f=path)
    return path


def warn_if_config_changed(cfg: DictConfig, ckpt_dir: Path | str, log) -> list[str]:
    """Au resume, avertir si la config diffère de celle sauvée à côté du checkpoint.

    À appeler **avant** :func:`save_resolved_config` (qui l'écrase). Silencieux s'il n'y a
    rien à reprendre (pas de ``last.pt``) ou pas de config sauvée. Renvoie les écarts.
    """
    from omegaconf import OmegaConf

    from avt2_dwf.utils.config import config_changes

    ckpt_dir = Path(ckpt_dir)
    saved = ckpt_dir / "config.yaml"
    if not ((ckpt_dir / "last.pt").is_file() and saved.is_file()):
        return []
    changes = config_changes(OmegaConf.load(saved), cfg)
    if changes:
        log.warning(
            "Resume: config differs from the checkpoint's (%d key(s)): %s",
            len(changes), "; ".join(changes),
        )
    return changes


def _is_improvement(value: float | None, best: float, mode: str) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return value > best if mode == "max" else value < best


class Trainer:
    """Epoch loop with validation, checkpointing, resume and early stopping.

    Args:
        model, optimizer, scheduler, loss_fn: training components.
        device: torch device string.
        ckpt_dir: **stable** directory for ``last.pt`` / ``best.pt`` (enables resume).
        max_epochs, grad_clip, mixed_precision: training controls.
        monitor: metric key to track (e.g. ``"val_auc"``); mode ``"max"``/``"min"``.
        patience: early-stopping patience (``None`` disables).
        logger: optional logger.
        tracker: experiment tracker (default: jsonl ``metrics.jsonl`` in ``ckpt_dir``;
            pass ``NullTracker()`` to disable).
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        loss_fn,
        *,
        device: str = "cpu",
        ckpt_dir: Path | str = "checkpoints",
        max_epochs: int = 1,
        grad_clip: float | None = 1.0,
        mixed_precision: bool = False,
        monitor: str = "val_auc",
        mode: str = "max",
        patience: int | None = None,
        log_every_n_steps: int = 50,
        logger=None,
        tracker: Tracker | None = None,
    ) -> None:
        self.device = device
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.ckpt_dir = ensure_dir(ckpt_dir)
        self.max_epochs = max_epochs
        self.grad_clip = grad_clip
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.log_every_n_steps = log_every_n_steps
        self.log = logger or get_logger("train")
        self.amp = mixed_precision and device.startswith("cuda")
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self.git_sha = git_sha()  # provenance du code, enregistrée dans chaque checkpoint
        self.tracker = tracker if tracker is not None else JsonlTracker(self.ckpt_dir / JSONL_NAME)

    # --- core loops -------------------------------------------------------

    def train_one_epoch(self, loader: Iterable) -> float:
        self.model.train()
        total, count = 0.0, 0
        for step, batch in enumerate(loader):
            video, audio, labels = self._move(batch)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=self.amp):
                logits = self.model(video, audio)
                loss = self.loss_fn(logits, labels)
            self.scaler.scale(loss).backward()
            if self.grad_clip:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            bs = labels.size(0)
            total += loss.item() * bs
            count += bs
            if self.log_every_n_steps and step % self.log_every_n_steps == 0:
                self.log.info("  step %d — loss %.4f", step, loss.item())
        return total / max(count, 1)

    @torch.no_grad()
    def validate(self, loader: Iterable) -> dict[str, float]:
        self.model.eval()
        logits_all, labels_all = [], []
        total, count = 0.0, 0
        for batch in loader:
            video, audio, labels = self._move(batch)
            logits = self.model(video, audio)
            total += self.loss_fn(logits, labels).item() * labels.size(0)
            count += labels.size(0)
            logits_all.append(logits.cpu())
            labels_all.append(labels.cpu())
        if not logits_all:
            return {"val_acc": float("nan"), "val_auc": float("nan"), "val_loss": float("nan")}
        metrics = compute_metrics(torch.cat(logits_all), torch.cat(labels_all))
        return {"val_acc": metrics["acc"], "val_auc": metrics["auc"], "val_loss": total / count}

    def fit(self, train_loader: DataLoader, val_loader: DataLoader | None = None) -> list[dict]:
        start_epoch, best = self._maybe_resume()
        epochs_no_improve = 0
        history: list[dict] = []
        self.tracker.log_params(
            {
                "git_sha": self.git_sha,
                "start_epoch": start_epoch,
                "max_epochs": self.max_epochs,
                "monitor": self.monitor,
                "mode": self.mode,
                "device": self.device,
            }
        )

        try:
            for epoch in range(start_epoch, self.max_epochs):
                train_loss = self.train_one_epoch(train_loader)
                metrics = self.validate(val_loader) if val_loader is not None else {}
                lr = self.optimizer.param_groups[0]["lr"]  # lr de l'époque, avant le pas du scheduler
                if self.scheduler is not None:
                    self.scheduler.step()

                # Ligne jsonl d'abord : un job tué juste après last.pt ne perd pas l'époque.
                # S'il est tué entre les deux, la reprise refait l'époque : même step deux
                # fois dans le jsonl, la dernière ligne fait foi.
                record = {"epoch": epoch, "train_loss": train_loss, **metrics}
                history.append(record)
                self.tracker.log_metrics({"train_loss": train_loss, **metrics, "lr": lr}, step=epoch)
                self.log.info(
                    "epoch %d — train_loss %.4f%s", epoch, train_loss,
                    "".join(f" — {k} {v:.4f}" for k, v in metrics.items()),
                )

                monitored = metrics.get(self.monitor)
                improved = _is_improvement(monitored, best, self.mode)
                self._save("last.pt", epoch, best if not improved else monitored)
                if improved:
                    best = monitored
                    self._save("best.pt", epoch, best)
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if self.patience is not None and epochs_no_improve >= self.patience:
                    self.log.info(
                        "Early stopping at epoch %d (no improvement in %d).", epoch, self.patience
                    )
                    break
        finally:
            self.tracker.close()
        return history

    # --- helpers ----------------------------------------------------------

    def _move(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            batch["video"].to(self.device),
            batch["audio"].to(self.device),
            batch["label"].to(self.device),
        )

    def _save(self, name: str, epoch: int, best: float) -> None:
        torch.save(
            {
                "epoch": epoch,
                "best": best,
                "git_sha": self.git_sha,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                "rng": {
                    "torch": torch.get_rng_state(),
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
            },
            self.ckpt_dir / name,
        )

    def _maybe_resume(self) -> tuple[int, float]:
        """Resume from ``last.pt`` if present; else start fresh."""
        last = self.ckpt_dir / "last.pt"
        worst = float("-inf") if self.mode == "max" else float("inf")
        if not last.is_file():
            return 0, worst

        # Own checkpoint (trusted): it stores numpy/python RNG states, refused by the
        # weights_only=True default of torch >= 2.6.
        state = torch.load(last, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state.get("scheduler") is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        rng = state.get("rng")
        if rng is not None:
            # map_location may have moved the RNG ByteTensor to GPU; it must be on CPU.
            torch.set_rng_state(rng["torch"].cpu())
            np.random.set_state(rng["numpy"])
            random.setstate(rng["python"])
        self.log.info("Resumed from %s at epoch %d.", last, state["epoch"])
        return state["epoch"] + 1, state.get("best", worst)


def run_training(cfg: DictConfig) -> list[dict]:
    """Build everything from the composed config and run training."""
    from avt2_dwf.data.dataloaders import build_dataloader
    from avt2_dwf.models.avt2_dwf import AVT2DWF
    from avt2_dwf.training.losses import build_loss
    from avt2_dwf.training.optim import build_optimizer, build_scheduler
    from avt2_dwf.utils import set_seed

    log = get_logger("train")
    set_seed(int(cfg.seed), bool(cfg.get("deterministic", False)))
    device = resolve_device(str(cfg.get("device", "cpu")))
    log.info("Training on device: %s", device)

    train_loader = build_dataloader(cfg, "train")
    val_loader = build_dataloader(cfg, "val")

    model = AVT2DWF.from_config(cfg.model)
    if bool(cfg.training.get("freeze_face_backbone", False)):
        from avt2_dwf.models.pretrained import freeze_face_backbone

        if model.face_encoder is None:
            raise ValueError("freeze_face_backbone needs a model with a face encoder.")
        freeze_face_backbone(model.face_encoder, freeze=True)
    loss_fn = build_loss(cfg.training.loss)
    optimizer = build_optimizer(cfg.training.optimizer, model)
    scheduler = build_scheduler(cfg.training.scheduler, optimizer, epochs=int(cfg.training.epochs))

    run_name = str(cfg.get("run_name", cfg.data.name))
    ckpt_dir = Path(cfg.paths.output_root) / "checkpoints" / run_name
    early = cfg.training.early_stopping

    trainer = Trainer(
        model, optimizer, scheduler, loss_fn,
        device=device,
        ckpt_dir=ckpt_dir,
        max_epochs=int(cfg.training.epochs),
        grad_clip=float(cfg.training.gradient_clip),
        mixed_precision=bool(cfg.training.mixed_precision),
        monitor=str(cfg.training.checkpoint.monitor),
        mode=str(cfg.training.checkpoint.mode),
        patience=int(early.patience) if bool(early.enabled) else None,
        log_every_n_steps=int(cfg.training.get("log_every_n_steps", 50)),
        logger=log,
        tracker=build_tracker(cfg.get("logging", {}), ckpt_dir, log),
    )
    warn_if_config_changed(cfg, ckpt_dir, log)  # avant que la config sauvée soit écrasée
    save_resolved_config(cfg, ckpt_dir)  # config résolue à côté de best.pt/last.pt
    return trainer.fit(train_loader, val_loader)
