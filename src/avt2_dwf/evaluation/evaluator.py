"""Évaluation d'un modèle sur un DataLoader (paper III.C) : ACC + AUC.

`evaluate` boucle sur un loader (eval, no_grad), agrège logits + labels et calcule les
métriques. `run_evaluation` recharge un checkpoint et évalue sur un split (test par défaut,
rééquilibré 1:1) — protocole de la Table II.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from avt2_dwf.data.dataloaders import group_fn_for_dataset, read_manifest
from avt2_dwf.data.preprocessing.clip_source import derive_speaker
from avt2_dwf.evaluation.format_shortcut import speaker_interval
from avt2_dwf.evaluation.metrics import compute_metrics
from avt2_dwf.evaluation.registry import append_to_registry, registry_row
from avt2_dwf.utils import ensure_dir, get_logger, resolve_device, set_seed
from avt2_dwf.utils.git import git_sha

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from torch import nn
    from torch.utils.data import DataLoader


@torch.no_grad()
def predict_logits(
    model: nn.Module, dataloader: DataLoader, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Logits ``(N, C)`` and labels ``(N,)`` of ``model`` on ``dataloader`` (``None`` if empty)."""
    model.eval()
    model.to(device)
    logits_all, labels_all = [], []
    for batch in dataloader:
        logits = model(batch["video"].to(device), batch["audio"].to(device))
        logits_all.append(logits.cpu())
        labels_all.append(batch["label"])
    if not logits_all:
        return None
    return torch.cat(logits_all), torch.cat(labels_all)


def metrics_from(predictions: tuple[torch.Tensor, torch.Tensor] | None) -> dict[str, float]:
    """Metrics of :func:`predict_logits` output (nan ``acc`` and ``auc`` when empty)."""
    if predictions is None:
        return {"acc": float("nan"), "auc": float("nan")}
    return compute_metrics(*predictions)


def evaluate(model: nn.Module, dataloader: DataLoader, device: str = "cpu") -> dict[str, float]:
    """Évaluer ``model`` sur ``dataloader`` → ``{"acc": ..., "auc": ...}``."""
    return metrics_from(predict_logits(model, dataloader, device))


def speaker_columns(
    loader: DataLoader,
    predictions: tuple[torch.Tensor, torch.Tensor] | None,
    out_csv: Path,
    group_fn: Callable[[dict], object] | None = None,
) -> dict:
    """Interval over test speakers, speaker count and per-clip scores written to ``out_csv``.

    ``group_fn`` maps a record to its speaker (default: the DF-TIMIT speaker code).
    The columns are the registry's: the interval is empty (with its reason) when it is
    refused, and so is the count when the loader does not say which clips it holds.
    """
    records = getattr(loader.dataset, "records", None)
    if predictions is None or records is None:
        return {"n_test_speakers": "", "auc_ci95_speaker_low": "", "auc_ci95_speaker_high": "",
                "speaker_ci_reason": "no per-clip records: interval not computed",
                "speaker_ci_valid_draws": "", "speaker_ci_draws": "", "predictions": ""}
    logits, labels = predictions
    ids = [str(r["id"]) for r in records]
    group_fn = group_fn or (lambda record: derive_speaker(str(record["id"])))
    speakers = np.array([str(group_fn(r)) for r in records])
    margins = (logits[:, 1] - logits[:, 0]).float().numpy()  # fake - real, as format_shortcut
    labels_np = labels.numpy()
    interval = speaker_interval(labels_np, margins, speakers)
    ensure_dir(out_csv.parent)
    with out_csv.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "label", "speaker", "margin_fake"])
        writer.writerows(zip(ids, labels_np.tolist(), speakers, margins.tolist(), strict=True))
    low, high = interval["ci95"] or ("", "")
    return {"n_test_speakers": interval["n_speakers"], "auc_ci95_speaker_low": low,
            "auc_ci95_speaker_high": high, "speaker_ci_reason": interval["reason"] or "",
            "speaker_ci_valid_draws": interval["n_valid_draws"],
            "speaker_ci_draws": interval["n_draws"], "predictions": str(out_csv)}


def load_model(cfg: DictConfig, checkpoint: str, device: str) -> tuple[nn.Module, Path, dict]:
    """Construire le modèle de ``cfg.model`` et charger les poids du run ``cfg.run_name``.

    Returns:
        ``(modèle, chemin du checkpoint, état sauvegardé par le Trainer)``.
    """
    from avt2_dwf.models.avt2_dwf import AVT2DWF

    model = AVT2DWF.from_config(cfg.model)
    run_name = str(cfg.get("run_name", cfg.data.name))
    ckpt = Path(cfg.paths.output_root) / "checkpoints" / run_name / checkpoint
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {ckpt}")
    # Own Trainer checkpoint (trusted): holds RNG states that weights_only=True refuses.
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    return model, ckpt, state


def run_evaluation(
    cfg: DictConfig, *, split: str = "test", checkpoint: str = "best.pt"
) -> dict[str, float]:
    """Recharger un checkpoint et évaluer sur ``split`` (config composée Hydra).

    Le modèle est reconstruit depuis ``cfg.model`` (passer la **même** config qu'à
    l'entraînement, ex. ``model=avt2_dwf_small`` ; voir aussi le ``config.yaml`` sauvé près
    du checkpoint).

    Chaque appel ajoute une ligne au registre ``cfg.paths.registry`` :
    run, split, graine, SHA git du code et du checkpoint, chemin du checkpoint, métriques,
    intervalle de l'AUC par locuteur (refusé avec sa raison s'il y a trop peu de locuteurs),
    nombre de locuteurs de test et chemin des scores par clip (``outputs/predictions/``).
    Pas de clé ``paths.registry`` → pas de registre.
    """
    from avt2_dwf.data.dataloaders import build_dataloader

    log = get_logger("evaluate")
    set_seed(int(cfg.seed), bool(cfg.get("deterministic", False)))
    device = resolve_device(str(cfg.get("device", "cpu")))

    loader = build_dataloader(cfg, split)

    model, ckpt, state = load_model(cfg, checkpoint, device)
    run_name = str(cfg.get("run_name", cfg.data.name))
    log.info(
        "Chargé %s (epoch %s, best val_auc %.4f)",
        ckpt, state.get("epoch"), state.get("best", float("nan")),
    )

    predictions = predict_logits(model, loader, device)
    metrics = metrics_from(predictions)
    log.info("[%s] ACC = %.4f | AUC = %.4f", split, metrics["acc"], metrics["auc"])

    registry = cfg.paths.get("registry")
    if registry:
        out_csv = Path(cfg.paths.output_root) / "predictions" / run_name / f"{split}_{Path(ckpt).stem}.csv"
        processed = cfg.data.get("processed_root")
        manifest = Path(str(processed)) / "metadata.csv" if processed else None
        full = read_manifest(manifest) if manifest and manifest.is_file() else list(
            getattr(loader.dataset, "records", []))
        extra = speaker_columns(
            loader, predictions, out_csv, group_fn_for_dataset(str(cfg.data.name), full)
        )
        log.info("Speakers: %s | interval: %s", extra["n_test_speakers"],
                 (extra["auc_ci95_speaker_low"], extra["auc_ci95_speaker_high"])
                 if extra["auc_ci95_speaker_low"] != "" else extra["speaker_ci_reason"])
        row = registry_row(
            run_id=run_name,
            split=split,
            seed=int(cfg.seed),
            git_sha=git_sha(),
            ckpt_git_sha=state.get("git_sha"),
            checkpoint=ckpt,
            metrics={**metrics, **extra},
        )
        log.info("Registre : %s", append_to_registry(registry, row))
    return metrics
