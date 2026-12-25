"""Precompute frames + MFCC tensors for a dataset.

Thin Hydra entry point: it only parses the config and delegates to
:func:`avt2_dwf.data.preprocessing.pipeline.run_preprocessing` (no business
logic here .

Usage:
    python scripts/preprocess.py                 # default dataset (dftimit)
    python scripts/preprocess.py data=fakeavceleb
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run preprocessing for the composed config."""
    from avt2_dwf.data.preprocessing.pipeline import run_preprocessing

    run_preprocessing(cfg)


if __name__ == "__main__":
    main()
