"""Dev tool: run the preprocessing pipeline on ONE video and save visual outputs.

Not part of the Hydra training pipeline — a quick way to eyeball that face
detection/alignment and MFCC extraction work on a real clip (e.g. your own
webcam video). All logic lives in ``src/``; this script just calls it and saves
PNGs so you can look at the result.

Usage:
    conda run -n avt2-dwf python scripts/inspect_clip.py path/to/your_video.mp4 [out_dir] [max_frames]

Outputs (in out_dir, default outputs/inspect/):
    faces.png  — a strip of aligned 224x224 face crops
    mfcc.png   — the MFCC features as a heatmap
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from avt2_dwf.data.preprocessing.audio_features import MFCCExtractor
from avt2_dwf.data.preprocessing.face_alignment import align_faces
from avt2_dwf.data.preprocessing.face_detection import FaceDetector, interpolate_missing_boxes
from avt2_dwf.data.preprocessing.video_io import available_readers, read_video


def _save_face_strip(faces: torch.Tensor, path: Path, k: int = 8) -> None:
    """Save up to ``k`` evenly-spaced face crops as a horizontal strip."""
    n = faces.shape[0]
    idx = np.linspace(0, n - 1, min(k, n)).astype(int)
    imgs = [faces[i].permute(1, 2, 0).cpu().numpy().astype("uint8") for i in idx]
    Image.fromarray(np.concatenate(imgs, axis=1)).save(path)


def _save_mfcc(mfcc: torch.Tensor, path: Path) -> None:
    """Save the MFCC ``(n_mfcc, time)`` as a normalised grayscale heatmap."""
    x = mfcc.cpu().numpy()
    x = (x - x.min()) / (np.ptp(x) + 1e-8)
    img = Image.fromarray((x * 255).astype("uint8"))  # (n_mfcc, time)
    img.resize((min(1000, img.width * 2), img.height * 4), Image.NEAREST).save(path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    path = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/inspect")
    max_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    out.mkdir(parents=True, exist_ok=True)

    print(f"readers available: {available_readers()}")
    video = read_video(path, reader="auto", target_sample_rate=16000)
    audio_shape = None if video.audio is None else tuple(video.audio.shape)
    print(
        f"decoded: frames {tuple(video.frames.shape)}, fps {video.fps:.1f}, "
        f"audio {audio_shape}, sr {video.sample_rate}"
    )

    # Subsample frames for a fast CPU inspection.
    frames = video.frames
    if frames.shape[0] > max_frames:
        idx = np.linspace(0, frames.shape[0] - 1, max_frames).astype(int)
        frames = frames[idx]
        print(f"subsampled to {frames.shape[0]} frames for inspection")

    detector = FaceDetector("auto", device="cpu")
    boxes = detector.detect_video(frames)
    n_found = sum(b is not None for b in boxes)
    print(f"faces detected in {n_found}/{len(boxes)} frames (detector: {detector.detector})")

    if n_found == 0:
        print("No face detected — skipping alignment (is the face visible / large enough?).")
    else:
        faces = align_faces(frames, interpolate_missing_boxes(boxes), margin=0.2, image_size=224)
        print(f"aligned faces: {tuple(faces.shape)} (uint8)")
        _save_face_strip(faces, out / "faces.png")
        print(f"  -> {out / 'faces.png'}")

    if video.audio is not None:
        mfcc = MFCCExtractor(sample_rate=video.sample_rate or 16000).extract(video.audio)
        print(f"mfcc: {tuple(mfcc.shape)}")
        _save_mfcc(mfcc, out / "mfcc.png")
        print(f"  -> {out / 'mfcc.png'}")
    else:
        print("No audio track — skipping MFCC (record with sound for the audio branch).")


if __name__ == "__main__":
    main()
