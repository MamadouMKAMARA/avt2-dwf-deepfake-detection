"""Logging configuration."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "avt2_dwf", level: int = logging.INFO) -> logging.Logger:
    """Return a configured stdout logger. Idempotent across calls.

    Args:
        name: Logger name (typically ``__name__``).
        level: Logging level (default INFO).

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger
