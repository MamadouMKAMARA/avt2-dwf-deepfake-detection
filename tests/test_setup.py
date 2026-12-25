"""Smoke tests verifying the project scaffold is correctly wired."""

from __future__ import annotations

import importlib


def test_package_imports() -> None:
    """The top-level package imports and exposes a version string."""
    import avt2_dwf

    assert avt2_dwf.__version__ == "0.1.0"


def test_submodules_import() -> None:
    """All declared submodules import without error."""
    modules = [
        "avt2_dwf.data",
        "avt2_dwf.data.preprocessing",
        "avt2_dwf.data.datasets",
        "avt2_dwf.models",
        "avt2_dwf.models.components",
        "avt2_dwf.training",
        "avt2_dwf.evaluation",
        "avt2_dwf.utils",
    ]
    for mod in modules:
        importlib.import_module(mod)


def test_utils_public_api() -> None:
    """Public utilities are re-exported from avt2_dwf.utils."""
    from avt2_dwf.utils import (
        CONFIGS_ROOT,
        DATA_ROOT,
        OUTPUTS_ROOT,
        PROJECT_ROOT,
        ensure_dir,
        get_logger,
        set_seed,
    )

    assert callable(set_seed)
    assert callable(get_logger)
    assert callable(ensure_dir)
    assert PROJECT_ROOT.is_dir()
    assert CONFIGS_ROOT.is_dir()
    # data/ and outputs/ may or may not exist on disk depending on the user's setup
    assert DATA_ROOT.parent == PROJECT_ROOT
    assert OUTPUTS_ROOT.parent == PROJECT_ROOT


def test_set_seed_is_reproducible() -> None:
    """Calling set_seed twice yields the same random draws."""
    import numpy as np

    from avt2_dwf.utils import set_seed

    set_seed(42)
    a = np.random.rand(5)

    set_seed(42)
    b = np.random.rand(5)

    assert np.allclose(a, b)


def test_logger_is_idempotent() -> None:
    """get_logger returns a logger with exactly one handler, even on repeated calls."""
    from avt2_dwf.utils import get_logger

    logger1 = get_logger("test")
    logger2 = get_logger("test")

    assert logger1 is logger2
    assert len(logger1.handlers) == 1
