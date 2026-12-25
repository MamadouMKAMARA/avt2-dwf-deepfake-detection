"""Git provenance helper: which code produced a checkpoint."""

from __future__ import annotations

import subprocess
from pathlib import Path

from avt2_dwf.utils.io import PROJECT_ROOT


def git_sha(cwd: Path | str | None = None) -> str | None:
    """Return the ``HEAD`` commit SHA of the repository at ``cwd`` (project root by default).

    Returns ``None`` when git is missing or ``cwd`` is not inside a git work tree
    (e.g. a copy of the code on a cluster without ``.git``): provenance is best
    effort and must never stop a run.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd or PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None
