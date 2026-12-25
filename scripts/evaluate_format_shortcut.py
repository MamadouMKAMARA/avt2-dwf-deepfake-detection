"""Evaluate one checkpoint on the original and the re-encoded test clips.

Preprocess first, on the same raw clips:
    python scripts/preprocess.py
    python scripts/preprocess_reencoded.py +reencode=<condition>   # once per condition

Then:
    python scripts/evaluate_format_shortcut.py +run_name=<run> [Hydra overrides]

Options:
    "+conditions=[orig,tous_crf23]" default: orig, vrais_h264, tous_crf23, tous_crf32
    +checkpoint=last.pt             default: best.pt

Reports, per condition, the test AUC with a 95% interval obtained by resampling the
test speakers (1000 draws, seed 0, same draws for all conditions) and, against
``orig``, the interval of the AUC difference. Writes results.json and scores.csv
under <paths.output_root>/format_shortcut/<run>/. ``data.processed_root`` names the
original directory. Pass the same model and seed as for training: the seed sets
the test split.

``--help`` prints this message; ``--hydra-help`` prints Hydra's own options.
"""

from __future__ import annotations

import sys

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run the comparison for the composed config."""
    from avt2_dwf.evaluation.format_shortcut import run_format_shortcut

    run_format_shortcut(cfg, checkpoint=str(cfg.get("checkpoint", "best.pt")))


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):
        print(__doc__)
    else:
        main()
