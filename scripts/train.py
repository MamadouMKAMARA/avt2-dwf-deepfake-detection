"""Train AVT2-DWF.

Thin Hydra entry point: parses the config and delegates to
:func:`avt2_dwf.training.trainer.run_training`. Resume is automatic from ``OUTPUT_ROOT/checkpoints/<run>``
(job time limit — relaunch the job to continue; see slurm/train.sbatch).

Usage:
    python scripts/train.py +experiment=intra_dftimit
    python scripts/train.py data=dftimit training.optimizer.lr=5e-5
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run training for the composed config."""
    from avt2_dwf.training.trainer import run_training

    run_training(cfg)


if __name__ == "__main__":
    main()
