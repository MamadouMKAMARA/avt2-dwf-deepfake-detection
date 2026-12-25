"""Évaluer un checkpoint AVT2-DWF sur le test (ACC + AUC, protocole Table II).

Point d'entrée Hydra mince → délègue à
:func:`avt2_dwf.evaluation.evaluator.run_evaluation`.

Usage :
    python scripts/evaluate.py model=avt2_dwf_small                    # best.pt sur le test
    python scripts/evaluate.py model=avt2_dwf_small +split=val +checkpoint=last.pt
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Évaluer pour la config composée."""
    from avt2_dwf.evaluation.evaluator import run_evaluation

    run_evaluation(
        cfg,
        split=str(cfg.get("split", "test")),
        checkpoint=str(cfg.get("checkpoint", "best.pt")),
    )


if __name__ == "__main__":
    main()
