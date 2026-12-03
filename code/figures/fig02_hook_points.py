"""Draw one Transformer block with the four places where activations are usually recorded.

Output: slides/figures/fig02_hook_points.png
Run from the repository root:  python code/figures/fig02_hook_points.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[2] / "slides" / "figures" / "fig02_hook_points.png"
NAVY, BLUE, SOFT, ORANGE, INK = "#0f2e4c", "#1f5f99", "#e8f1fa", "#c2571a", "#1f2933"


def box(ax, x, y, w, h, text, dark=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=NAVY if dark else SOFT, ec=NAVY if dark else BLUE, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11,
            color="white" if dark else INK, fontweight="bold")


def arrow(ax, x0, y0, x1, y1, color=BLUE):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                 color=color, lw=2))


def marker(ax, x, y, n, label, side="right"):
    ax.add_patch(plt.Circle((x, y), 0.17, color=ORANGE, zorder=5))
    ax.text(x, y, str(n), ha="center", va="center", color="white", fontsize=11, fontweight="bold", zorder=6)
    dx = 0.3 if side == "right" else -0.3
    ax.text(x + dx, y, label, ha="left" if side == "right" else "right", va="center",
            fontsize=12, color=ORANGE, fontweight="bold")


def main():
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_aspect("equal")

    # residual stream: a vertical line on the left
    ax.plot([2.2, 2.2], [0.4, 5.8], color=NAVY, lw=6, solid_capstyle="round", zorder=1)
    ax.text(2.2, 6.0, "residual stream", ha="center", fontsize=12, color=NAVY, fontweight="bold")
    ax.text(2.2, 0.1, "from block ℓ − 1", ha="center", fontsize=11, color=INK)

    # attention branch
    box(ax, 4.0, 1.25, 1.6, 0.7, "LayerNorm")
    box(ax, 6.2, 1.1, 2.0, 1.0, "Attention\n12 heads", dark=True)
    arrow(ax, 2.25, 1.6, 4.0, 1.6)
    arrow(ax, 5.6, 1.6, 6.2, 1.6)
    arrow(ax, 8.2, 1.6, 8.7, 1.6)
    ax.plot([8.7, 8.7, 2.3], [1.6, 2.6, 2.6], color=BLUE, lw=2)
    arrow(ax, 2.6, 2.6, 2.3, 2.6)
    ax.text(2.45, 2.75, "+", fontsize=18, color=NAVY, fontweight="bold")

    # MLP branch
    box(ax, 4.0, 3.35, 1.6, 0.7, "LayerNorm")
    box(ax, 6.2, 3.2, 2.0, 1.0, "MLP\n768→3,072→768", dark=True)
    arrow(ax, 2.25, 3.7, 4.0, 3.7)
    arrow(ax, 5.6, 3.7, 6.2, 3.7)
    arrow(ax, 8.2, 3.7, 8.7, 3.7)
    ax.plot([8.7, 8.7, 2.3], [3.7, 4.7, 4.7], color=BLUE, lw=2)
    arrow(ax, 2.6, 4.7, 2.3, 4.7)
    ax.text(2.45, 4.85, "+", fontsize=18, color=NAVY, fontweight="bold")

    # recording points
    marker(ax, 2.2, 5.4, 1, "residual stream after block ℓ\n(hidden_states[ℓ + 1])", side="left")
    marker(ax, 7.2, 0.75, 2, "attention pattern  [heads × query × key]")
    marker(ax, 8.7, 2.1, 3, "attention output")
    marker(ax, 8.7, 4.2, 4, "MLP output")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
