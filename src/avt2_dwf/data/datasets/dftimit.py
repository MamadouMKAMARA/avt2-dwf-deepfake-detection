"""DeepfakeTIMIT dataset (paper section III.A).

Thin specialisation of :class:`~avt2_dwf.data.datasets.base.ClipDataset` for
DF-TIMIT, the smallest dataset (used first to validate the whole pipeline). The
clips are produced by the preprocessing pipeline under
``<processed_root>/<id>/{frames.pt, mfcc.pt}`` with labels ``real``/``fake``.
"""

from __future__ import annotations

from avt2_dwf.data.datasets.base import ClipDataset


class DFTIMITDataset(ClipDataset):
    """DF-TIMIT clips (labels ``real`` -> 0, ``fake`` -> 1).

    Behaviour is identical to :class:`ClipDataset`; this subclass is the named
    entry point selected by ``cfg.data.name == "dftimit"`` and a place to hold
    any DF-TIMIT-specific behaviour later (e.g. LQ/HQ handling).
    """
