"""Schémas : (1) architecture AVT²-DWF, (2) tokenisation n-frame-wise.

Génère des PNG dans outputs/figures/ (architecture.png, nframewise.png).
Usage : python scripts/plot_architecture.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIG = Path("outputs/figures")
BLUE, GREY, RED, GREEN = "#1a3c6e", "#e8edf4", "#b00020", "#1b7a3d"


def _box(ax, xy, w, h, text, fc=GREY, ec=BLUE, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=1.4, edgecolor=ec, facecolor=fc))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color=BLUE)


def _arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.4, color=BLUE))


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    _box(ax, (0.1, 2.6), 1.7, 0.9, "Vidéo\nT=30 frames\n(visage 224×224)")
    _box(ax, (0.1, 0.5), 1.7, 0.9, "Audio\nMFCC (40×T)")
    _box(ax, (2.2, 2.6), 2.0, 0.9, "Face Transformer\n(tokenisation\nn-frame-wise)", fc="#dbe6f5")
    _box(ax, (2.2, 0.5), 2.0, 0.9, "Audio Transformer", fc="#dbe6f5")
    _box(ax, (4.6, 2.7), 1.1, 0.7, "F_class\n(B, D)", fc="white")
    _box(ax, (4.6, 0.6), 1.1, 0.7, "A_class\n(B, D)", fc="white")
    _box(ax, (6.1, 1.55), 1.7, 1.1, "DWF\ncross-attention\n→ W_F , W_A", fc="#dbe6f5", bold=True)
    _box(ax, (8.1, 1.7), 1.7, 0.8, "Classifieur\n(MLP 2D→2)")
    _box(ax, (8.1, 0.45), 1.7, 0.7, "Réel / Faux", fc=GREY, ec=GREEN)

    _arrow(ax, (1.8, 3.05), (2.2, 3.05))
    _arrow(ax, (1.8, 0.95), (2.2, 0.95))
    _arrow(ax, (4.2, 3.05), (4.6, 3.05))
    _arrow(ax, (4.2, 0.95), (4.6, 0.95))
    _arrow(ax, (5.7, 3.05), (6.6, 2.65))
    _arrow(ax, (5.7, 0.95), (6.6, 1.55))
    _arrow(ax, (7.8, 2.1), (8.1, 2.1))
    _arrow(ax, (8.95, 1.7), (8.95, 1.15))
    ax.text(6.95, 1.25, "V = W_F·F_class ⊕ W_A·A_class".replace("⊕", "+"),
            ha="center", va="center", fontsize=8, style="italic", color=RED)
    ax.set_title("AVT²-DWF — architecture (deux encodeurs Transformer + fusion à poids dynamiques)",
                 fontsize=11, color=BLUE)
    fig.tight_layout()
    fig.savefig(FIG / "architecture.png", dpi=160)
    print("✓", FIG / "architecture.png")


def nframewise() -> None:
    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    # T petites frames
    for i in range(5):
        _box(ax, (0.2 + i * 0.34, 1.2), 0.30, 0.55, "", fc="#dbe6f5")
    ax.text(1.05, 0.85, "T = 30 frames", ha="center", fontsize=9, color=BLUE)
    _arrow(ax, (2.1, 1.5), (2.8, 1.5))

    # grande image empilée
    _box(ax, (2.9, 0.3), 1.0, 2.4, "image\nempilée\n(C, T·H, W)", fc="#dbe6f5")
    _arrow(ax, (3.95, 1.5), (4.7, 1.5))

    # grille de patchs
    for r in range(6):
        for c in range(2):
            _box(ax, (4.8 + c * 0.32, 0.3 + r * 0.40), 0.28, 0.34, "", fc="white")
    ax.text(5.1, 2.85, "patchs 16×16", ha="center", fontsize=8, color=BLUE)
    _arrow(ax, (5.55, 1.5), (6.3, 1.5))

    _box(ax, (6.4, 1.0), 2.0, 1.0, "tokens\n(B, 5880, D)\n+ F_class + pos.", fc="#dbe6f5", bold=True)
    ax.text(7.4, 0.55, "→ self-attention globale (spatial + temporel)", ha="center", fontsize=8, style="italic", color=RED)
    ax.set_title("Tokenisation n-frame-wise : 30 frames empilées en UNE image, puis patchifiées",
                 fontsize=11, color=BLUE)
    fig.tight_layout()
    fig.savefig(FIG / "nframewise.png", dpi=160)
    print("✓", FIG / "nframewise.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    nframewise()
