"""Contrôles de fuite sur le manifeste d'un jeu prétraité (split identique à celui du DataLoader).

Point d'entrée Hydra mince -> délègue à :func:`avt2_dwf.data.leak_checks.check_manifest`.
Code de sortie 1 si un locuteur ou un fichier est dans deux splits ; un écart de format entre
labels (codec, débit, résolution) est signalé sans faire échouer.

Usage :
    python scripts/check_leaks.py data=dftimit
    python scripts/check_leaks.py data=fakeavceleb +raw_root=<dossier des fichiers sources>
"""

from __future__ import annotations

import sys

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Contrôler le split de ``data.processed_root`` (``+raw_root`` : fichiers à hacher)."""
    from pathlib import Path

    from avt2_dwf.data.dataloaders import group_fn_for_dataset, read_manifest
    from avt2_dwf.data.leak_checks import check_manifest

    records = read_manifest(Path(cfg.data.processed_root) / "metadata.csv")
    report = check_manifest(
        records,
        ratios=(float(cfg.data.train_split), float(cfg.data.val_split), float(cfg.data.test_split)),
        seed=int(cfg.seed),
        group_fn=group_fn_for_dataset(str(cfg.data.name), records),
        group_split=bool(cfg.data.get("group_split", True)),
        root=cfg.get("raw_root"),
    )
    print("\n".join(report.lines()))
    if report.leaks:
        sys.exit(1)


if __name__ == "__main__":
    main()
