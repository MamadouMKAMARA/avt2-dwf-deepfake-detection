"""Figure de synthèse des résultats AVT²-DWF.

Diagramme en barres de l'**AUC test** sur DF-TIMIT (split **groupé**) montrant la progression
from-scratch -> ImageNet gelé -> fine-tuning complet, l'effet du **format des fichiers** (clips ré-encodés, puis
réentraînement aligné, moyenne de 3 graines) et le résultat **cross-dataset** (DF-TIMIT -> DFDC).
Les chiffres sont ceux de `docs/experiments.md` (codés en dur ici, ce n'est pas un parsing de log).

Usage :
    python scripts/plot_results_summary.py [sortie.png]
Défaut : outputs/figures/results_summary.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# (label, AUC test, catégorie) — catégorie pilote la couleur.
BARS = [
    ("from-scratch\n(groupé)", 0.556, "dftimit"),
    ("ImageNet gelé\n(groupé)", 0.858, "dftimit"),
    ("ImageNet full-FT\n(groupé)", 0.998, "dftimit"),
    ("full-FT, clips\nré-encodés", 0.748, "format"),
    ("réentraîné aligné\n(3 graines)", 0.882, "format"),
    ("full-FT → DFDC\n(cross-dataset)", 0.587, "cross"),
]
COLORS = {"dftimit": "#1a3c6e", "format": "#2e7d6b", "cross": "#b00020"}


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/figures/results_summary.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = [b[0] for b in BARS]
    values = [b[1] for b in BARS]
    colors = [COLORS[b[2]] for b in BARS]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    bars = ax.bar(labels, values, color=colors, width=0.6)
    ax.axhline(0.5, ls="--", lw=1, color="grey")
    ax.text(len(BARS) - 0.5, 0.515, "hasard (0,5)", ha="right", va="bottom", fontsize=8, color="grey")

    for bar, v in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold")

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("AUC (set de test, 1:1)")
    ax.set_title("AVT²-DWF — AUC test : progression DF-TIMIT (split groupé) + cross-dataset")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"✓ Figure : {out}")


if __name__ == "__main__":
    main()
