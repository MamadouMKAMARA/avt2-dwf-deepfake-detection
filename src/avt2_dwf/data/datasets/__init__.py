"""Torch datasets over the precomputed clips."""

from avt2_dwf.data.datasets.base import ClipDataset, select_clip_indices
from avt2_dwf.data.datasets.dftimit import DFTIMITDataset

__all__ = ["ClipDataset", "DFTIMITDataset", "select_clip_indices"]
