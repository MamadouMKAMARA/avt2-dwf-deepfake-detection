"""Tester une vidéo de ton choix : Real/Fake + poids DWF (démo). Point d'entrée Hydra mince.

Usage :
    python scripts/predict.py model=avt2_dwf +run_name=avt2_dwf_grouped_imagenet_lr2e-5 \
        +video=/chemin/vers/ma_video.mp4

La vidéo doit avoir un **visage visible** et une **piste audio**. ⚠️ Démo, pas un détecteur fiable
(le modèle généralise mal hors DF-TIMIT — cf. cross-dataset).
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    from avt2_dwf.evaluation.predict import predict_video

    video = cfg.get("video", None)
    if not video:
        raise SystemExit(
            "Passe une vidéo : python scripts/predict.py model=avt2_dwf "
            "+run_name=avt2_dwf_grouped_imagenet_lr2e-5 +video=/chemin/video.mp4"
        )
    predict_video(cfg, str(video), checkpoint=str(cfg.get("checkpoint", "best.pt")))


if __name__ == "__main__":
    main()
