"""Inférence sur une vidéo arbitraire : Real/Fake + poids DWF (démo / interprétabilité).

⚠️ **Démo, pas un détecteur fiable.** Le modèle est entraîné sur DF-TIMIT et **généralise mal**
hors-domaine (cf. l'expérience cross-dataset : AUC 0,998 → 0,587). À présenter comme une démonstration
du pipeline + de la pondération DWF, pas comme un outil de détection en production.

Contraintes sur la vidéo d'entrée : un **visage visible** (pour S3FD) **et** une **piste audio**
(pour les MFCC). Le prétraitement (S3FD + MFCC) et le fenêtrage/normalisation sont **identiques** à
ceux de l'entraînement (mêmes fonctions que :class:`ClipDataset` en mode évaluation).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from avt2_dwf.data.datasets.base import select_clip_indices
from avt2_dwf.data.preprocessing.audio_features import MFCCExtractor, pad_or_crop_time
from avt2_dwf.data.preprocessing.face_detection import FaceDetector
from avt2_dwf.data.preprocessing.pipeline import process_clip
from avt2_dwf.data.preprocessing.video_io import read_video
from avt2_dwf.data.transforms import normalize_audio, normalize_video
from avt2_dwf.models.avt2_dwf import AVT2DWF
from avt2_dwf.utils import get_logger, resolve_device

if TYPE_CHECKING:
    from omegaconf import DictConfig


@torch.no_grad()
def predict_video(cfg: DictConfig, video_path: str, *, checkpoint: str = "best.pt") -> dict:
    """Prédire Real/Fake pour une vidéo + renvoyer les poids DWF.

    Args:
        cfg: Config Hydra composée (utilise ``preprocessing``, ``data``, ``model``, ``run_name``, ``paths``).
        video_path: Chemin de la vidéo (.mp4 …) avec visage + audio.
        checkpoint: Nom du checkpoint sous ``OUTPUT_ROOT/checkpoints/<run_name>/``.

    Returns:
        ``{"label", "prob_fake", "prob_real", "w_face", "w_audio", "n_faces"}``.
    """
    log = get_logger("predict")
    device = resolve_device(str(cfg.get("device", "cpu")))
    pp = cfg.preprocessing

    # 1) Décodage (frames + audio au sample rate des MFCC).
    log.info("Lecture de la vidéo : %s", video_path)
    video = read_video(
        str(video_path),
        reader=str(pp.video.reader),
        with_audio=True,
        target_sample_rate=int(pp.audio.sample_rate),
    )

    # 2) Même prétraitement qu'à l'entraînement (S3FD + MFCC).
    detector = FaceDetector(
        str(pp.face.detector), device=device, min_confidence=float(pp.face.min_confidence)
    )
    mfcc_extractor = MFCCExtractor(
        sample_rate=int(pp.audio.sample_rate),
        n_mfcc=int(pp.audio.n_mfcc),
        window_ms=float(pp.audio.window_ms),
        hop_ms=float(pp.audio.hop_ms),
        n_fft=int(pp.audio.n_fft),
        f_min=float(pp.audio.fmin),
        f_max=float(pp.audio.fmax),
        n_mels=int(pp.audio.n_mels),
        window_fn=str(pp.audio.window_fn),
    )
    clip = process_clip(
        video, detector=detector, mfcc_extractor=mfcc_extractor, image_size=int(pp.face.image_size)
    )

    # 3) Fenêtrage centré + normalisation — identique à ClipDataset(training=False).
    n_frames = int(cfg.data.n_frames)
    stride = int(cfg.data.frame_stride)
    time_steps = int(cfg.model.audio_transformer.time_steps)
    needed = (n_frames - 1) * stride + 1
    start = max(0, clip.faces.shape[0] - needed) // 2  # centré, déterministe
    idx = select_clip_indices(clip.faces.shape[0], n_frames, stride=stride, start=start)
    video_t = normalize_video(clip.faces[idx])
    audio_t = normalize_audio(pad_or_crop_time(clip.mfcc, time_steps))

    # 4) Modèle + checkpoint.
    model = AVT2DWF.from_config(cfg.model).to(device).eval()
    run_name = str(cfg.get("run_name", cfg.data.name))
    ckpt = Path(cfg.paths.output_root) / "checkpoints" / run_name / checkpoint
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {ckpt}")
    # Own Trainer checkpoint (trusted): holds RNG states that weights_only=True refuses.
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])

    # 5) Forward + poids DWF (W_F = visage, W_A = audio).
    logits, weights = model(
        video_t.unsqueeze(0).to(device), audio_t.unsqueeze(0).to(device), return_weights=True
    )
    prob = torch.softmax(logits, dim=-1)[0]
    w = weights[0]
    result = {
        "label": "FAKE" if float(prob[1]) >= float(prob[0]) else "REAL",
        "prob_fake": float(prob[1]),
        "prob_real": float(prob[0]),
        "w_face": float(w[0]),
        "w_audio": float(w[1]),
        "n_faces": int(clip.faces.shape[0]),
    }
    log.info(
        "Prédiction : %s  (P(fake)=%.3f)  |  poids DWF → visage=%.2f / audio=%.2f  |  %d frames visage",
        result["label"], result["prob_fake"], result["w_face"], result["w_audio"], result["n_faces"],
    )
    log.warning("Rappel : démo seulement — modèle entraîné sur DF-TIMIT, généralisation hors-domaine faible.")
    return result
