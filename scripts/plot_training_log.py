"""Tracer les courbes d'entraînement à partir d'un fichier de log.

Lit un log `logs/avt2-train_<jobid>.out` (lignes du type
``epoch N — train_loss X — val_acc Y — val_auc Z``), écrit un CSV et, si
matplotlib est installé, une figure PNG (train_loss + val_auc vs epoch).

Usage :
    python scripts/plot_training_log.py logs/avt2-train_854758.out [sortie_sans_extension]

Sorties (par défaut dans outputs/figures/) : <nom>.csv et <nom>.png
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

_LINE = re.compile(
    r"epoch\s+(\d+)\s+—\s+train_loss\s+([\d.]+)"
    r"(?:\s+—\s+val_acc\s+([\d.]+))?"
    r"(?:\s+—\s+val_auc\s+([\d.]+))?"
)


def parse_log(path: Path) -> list[dict]:
    """Extraire (epoch, train_loss, val_acc, val_auc) des lignes du log."""
    rows: list[dict] = []
    for line in path.read_text().splitlines():
        m = _LINE.search(line)
        if m:
            rows.append(
                {
                    "epoch": int(m.group(1)),
                    "train_loss": float(m.group(2)),
                    "val_acc": float(m.group(3)) if m.group(3) else None,
                    "val_auc": float(m.group(4)) if m.group(4) else None,
                }
            )
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "val_acc", "val_auc"])
        writer.writeheader()
        writer.writerows(rows)


def write_plot(rows: list[dict], path: Path) -> bool:
    """Tracer train_loss (axe gauche) + val_auc (axe droit). False si matplotlib absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    epochs = [r["epoch"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, [r["train_loss"] for r in rows], color="tab:blue", label="train_loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train_loss", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    auc = [r["val_auc"] for r in rows if r["val_auc"] is not None]
    auc_ep = [r["epoch"] for r in rows if r["val_auc"] is not None]
    ax2.plot(auc_ep, auc, color="tab:red", label="val_auc")
    ax2.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("val_auc", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.set_ylim(0.4, 1.0)

    fig.suptitle("AVT²-DWF — courbe d'entraînement (DF-TIMIT)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return True


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    log_path = Path(sys.argv[1])
    stem = sys.argv[2] if len(sys.argv) > 2 else "outputs/figures/training_curve"
    out = Path(stem)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = parse_log(log_path)
    if not rows:
        print(f"Aucune ligne 'epoch …' trouvée dans {log_path}")
        sys.exit(1)

    write_csv(rows, out.with_suffix(".csv"))
    print(f"✓ CSV : {out.with_suffix('.csv')} ({len(rows)} epochs)")
    if write_plot(rows, out.with_suffix(".png")):
        print(f"✓ Figure : {out.with_suffix('.png')}")
    else:
        print("matplotlib absent → figure non générée (CSV disponible). "
              "Installe-le si besoin : pip install matplotlib")


if __name__ == "__main__":
    main()
