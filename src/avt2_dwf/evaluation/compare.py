"""Compare evaluation runs read from the results registry.

``results/registry.csv`` (see :mod:`avt2_dwf.evaluation.registry`) has one row per
evaluation. For the runs asked for, the last row of each (run, split) is kept, written as a
Markdown table (AUC, EER, speaker interval) and, when the rows point to per-clip
predictions, drawn as ROC curves on one figure.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from avt2_dwf.utils import ensure_dir

NO_PREDICTIONS = "no per-clip predictions"


def read_registry(path: Path | str) -> list[dict]:
    """Rows of the registry, in file order (empty cells stay empty strings)."""
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def latest_rows(rows: list[dict], runs: list[str], split: str) -> list[dict]:
    """The last row of each of ``runs`` on ``split``, in the order of ``runs``.

    Raises:
        ValueError: A run has no row on that split.
    """
    last: dict[str, dict] = {}
    for row in rows:
        if row.get("split") == split:
            last[row["run_id"]] = row  # later rows replace earlier ones
    missing = [r for r in runs if r not in last]
    if missing:
        raise ValueError(f"No registry row on split {split!r} for run(s): {', '.join(missing)}")
    return [last[r] for r in runs]


def _num(value: str | None, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}" if value not in (None, "") else "n/a"


def _interval(row: dict) -> str:
    low, high = row.get("auc_ci95_speaker_low", ""), row.get("auc_ci95_speaker_high", "")
    if low != "" and high != "":
        return f"[{float(low):.3f}, {float(high):.3f}]"
    return row.get("speaker_ci_reason") or "n/a"


def markdown_table(rows: list[dict]) -> str:
    """Markdown table: run, split, AUC, EER, interval over test speakers, speaker count."""
    lines = [
        "| run | split | AUC | EER | IC 95 % (locuteurs) | locuteurs de test |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['run_id']} | {row['split']} | {_num(row.get('auc'))} | "
            f"{_num(row.get('eer'))} | {_interval(row)} | {row.get('n_test_speakers') or 'n/a'} |"
        )
    return "\n".join(lines) + "\n"


def _read_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    labels, margins = [], []
    with path.open(newline="") as fh:
        for rec in csv.DictReader(fh):
            labels.append(int(rec["label"]))
            margins.append(float(rec["margin_fake"]))
    return np.array(labels), np.array(margins)


def roc_figure(rows: list[dict], out_path: Path) -> tuple[list[str], dict[str, str]]:
    """Draw the ROC curves of the rows that have readable per-clip predictions.

    Returns:
        The runs drawn and, for the others, why they were skipped. No figure is written
        when no run can be drawn.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    drawn: list[str] = []
    skipped: dict[str, str] = {}
    fig, ax = plt.subplots(figsize=(5, 5))
    for row in rows:
        path = Path(row.get("predictions") or "")
        if not row.get("predictions") or not path.is_file():
            skipped[row["run_id"]] = NO_PREDICTIONS
            continue
        labels, margins = _read_predictions(path)
        if np.unique(labels).size < 2:
            skipped[row["run_id"]] = "a single class: ROC undefined"
            continue
        fpr, tpr, _ = roc_curve(labels, margins)
        ax.plot(fpr, tpr, label=f"{row['run_id']} (AUC {_num(row.get('auc'))})")
        drawn.append(row["run_id"])
    if drawn:
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
        ax.legend(loc="lower right")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return drawn, skipped


def run_comparison(
    registry: Path | str, runs: list[str], split: str, output_dir: Path | str
) -> dict:
    """Write ``comparison.md`` (and ``roc.png`` when possible) under ``output_dir``."""
    rows = latest_rows(read_registry(registry), runs, split)
    out = ensure_dir(Path(output_dir))
    (out / "comparison.md").write_text(markdown_table(rows))
    drawn, skipped = roc_figure(rows, out / "roc.png")
    return {"roc_runs": drawn, "roc_skipped": skipped}
