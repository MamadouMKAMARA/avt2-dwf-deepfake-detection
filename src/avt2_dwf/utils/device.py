"""Device resolution helper."""

from __future__ import annotations


def resolve_device(want: str) -> str:
    """Return ``want`` unless CUDA is requested but unavailable (then ``"cpu"``).

    Lets the same config run on a GPU node (``cuda``) and on a CPU-only machine
    (falls back to ``cpu``) without changes.
    """
    import torch

    if want.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return want
