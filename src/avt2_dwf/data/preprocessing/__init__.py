"""Preprocessing pipeline: raw media -> tensors on disk."""

from avt2_dwf.data.preprocessing.audio_features import (
    MFCCExtractor,
    pad_or_crop_time,
)
from avt2_dwf.data.preprocessing.balance import (
    balance_indices,
    balance_records,
    class_counts,
)
from avt2_dwf.data.preprocessing.clip_source import (
    ClipSpec,
    balanced_subset,
    derive_clip_id,
    derive_label,
    discover_clips,
    discover_videos,
    read_clip,
)
from avt2_dwf.data.preprocessing.face_alignment import (
    align_faces,
    compute_square_box,
    crop_to_square,
    resize_face,
)
from avt2_dwf.data.preprocessing.face_detection import (
    BoundingBox,
    FaceDetector,
    available_detectors,
    interpolate_missing_boxes,
    select_largest,
)
from avt2_dwf.data.preprocessing.video_io import (
    VideoData,
    available_readers,
    load_audio,
    read_frames_dir,
    read_video,
)

__all__ = [
    "BoundingBox",
    "ClipSpec",
    "FaceDetector",
    "MFCCExtractor",
    "VideoData",
    "align_faces",
    "available_detectors",
    "available_readers",
    "balance_indices",
    "balance_records",
    "balanced_subset",
    "class_counts",
    "compute_square_box",
    "crop_to_square",
    "derive_clip_id",
    "derive_label",
    "discover_clips",
    "discover_videos",
    "interpolate_missing_boxes",
    "load_audio",
    "pad_or_crop_time",
    "read_clip",
    "read_frames_dir",
    "read_video",
    "resize_face",
    "select_largest",
]
