"""Comparer des runs lus dans le registre des résultats (tableau Markdown + courbes ROC).

Point d'entrée Hydra mince -> délègue à :func:`avt2_dwf.evaluation.compare.run_comparison`.

Usage :
    python scripts/compare_runs.py '+runs=[run_a,run_b]'
    python scripts/compare_runs.py '+runs=[run_a,run_b]' +split=val +output=outputs/compare
Écrit comparison.md (et roc.png si les prédictions par clip existent) dans le dossier de sortie.
"""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Comparer les runs ``+runs=[...]`` sur ``+split`` (test par défaut)."""
    from avt2_dwf.evaluation.compare import run_comparison

    runs = [str(r) for r in cfg.get("runs", [])]
    if not runs:
        raise SystemExit("Missing +runs=[run_a,run_b] (see --help).")
    output = Path(cfg.get("output", Path(str(cfg.paths.output_root)) / "compare"))
    result = run_comparison(cfg.paths.registry, runs, str(cfg.get("split", "test")), output)
    print((output / "comparison.md").read_text())
    for run, reason in result["roc_skipped"].items():
        print(f"ROC: {run} skipped ({reason})")


if __name__ == "__main__":
    main()
