"""Path management utilities."""

from __future__ import annotations

from pathlib import Path

# Project root: this file is at src/avt2_dwf/utils/io.py -> 3 parents up.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
CONFIGS_ROOT = PROJECT_ROOT / "configs"
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"


def ensure_dir(path: Path | str) -> Path:
    """Create the directory if it does not exist; return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
