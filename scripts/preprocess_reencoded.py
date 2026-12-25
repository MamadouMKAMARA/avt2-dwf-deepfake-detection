"""Preprocess a dataset after re-encoding its frames in H.264 (format-shortcut test).

Same pipeline as ``scripts/preprocess.py``, with one extra step in memory between
reading a clip and detecting faces. Source files are never written and the audio
is unchanged.

Usage:
    python scripts/preprocess_reencoded.py +reencode=<condition> [Hydra overrides]

Robustness conditions on every clip (same output folder rule): bruit_gauss_s8, bruit_gauss_s16
(Gaussian noise, sigma in pixel units), redim_x0.5, redim_x0.25 (resize round trip). For compression
use tous_crf32.

Conditions (libx264, preset medium, yuv420p, 25 fps):
    tous_crf23   real and fake clips re-encoded at CRF 23
    vrais_h264   real clips only, at CRF 23; fake clips keep their original frames
    tous_crf32   real and fake clips re-encoded at CRF 32 (strong compression)

Tensors go to <data.processed_root>_<condition>, for example
data/processed/dftimit_tous_crf23. Pass that directory as data.processed_root to
scripts/train.py or scripts/evaluate.py.

``--help`` prints this message; ``--hydra-help`` prints Hydra's own options.
"""

from __future__ import annotations

import sys

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run preprocessing with the requested re-encoding."""
    from avt2_dwf.data.preprocessing.pipeline import run_preprocessing

    condition = cfg.get("reencode")
    if not condition:
        raise SystemExit("Missing +reencode=<condition> (see --help).")
    run_preprocessing(cfg, reencode=str(condition))


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):
        print(__doc__)
    else:
        main()
