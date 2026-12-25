"""Results registry: one CSV row per evaluation.

``run_evaluation`` appends to ``paths.registry`` (``results/registry.csv`` by default,
git-ignored): which run, which code, which seed, which checkpoint, which metrics. The
file is created when missing; if a row brings a new metric column, the header is widened
and earlier rows get an empty cell.
"""

from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from pathlib import Path

from avt2_dwf.utils import ensure_dir

REGISTRY_FIELDS: tuple[str, ...] = (
    "timestamp", "run_id", "split", "seed", "git_sha", "ckpt_git_sha", "checkpoint"
)


def registry_row(
    *,
    run_id: str,
    split: str,
    seed: int,
    git_sha: str | None,
    ckpt_git_sha: str | None,
    checkpoint: Path | str,
    metrics: dict[str, float | int | str],
) -> dict:
    """Build one registry row: provenance fields first, then the metrics.

    Args:
        run_id: Training run name (checkpoint folder).
        split: Evaluated split.
        seed: Seed of the evaluation.
        git_sha: Commit of the evaluating code (``None`` -> empty).
        ckpt_git_sha: Commit recorded in the checkpoint by the Trainer (``None`` -> empty).
        checkpoint: Checkpoint path.
        metrics: Scalar metrics, and any extra column (interval, counts, paths).
    """
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "split": split,
        "seed": seed,
        "git_sha": git_sha or "",
        "ckpt_git_sha": ckpt_git_sha or "",
        "checkpoint": str(checkpoint),
    }
    row.update(metrics)
    return row


def append_to_registry(path: Path | str, row: dict) -> Path:
    """Append ``row`` to the CSV registry at ``path`` (created if missing).

    Returns:
        The registry path.
    """
    path = Path(path)
    ensure_dir(path.parent)
    rows: list[dict] = []
    header: list[str] = []
    if path.is_file():
        with path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            header = list(reader.fieldnames or [])
            if not set(row) <= set(header):
                rows = list(reader)

    if header and set(row) <= set(header):
        with path.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=header, restval="").writerow(row)
        return path

    header += [key for key in row if key not in header]
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, restval="")
        writer.writeheader()
        writer.writerows([*rows, row])
    os.replace(tmp, path)
    return path
