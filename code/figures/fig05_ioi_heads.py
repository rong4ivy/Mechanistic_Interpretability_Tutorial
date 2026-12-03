"""Head-by-head denoising patch on indirect-object prompts in GPT-2 small (24 prompts, 4 templates).

Each cell: share of the clean–ABC difference in logit(IO) − logit(S) restored by copying one head's
output from the clean run into the ABC run.

Output: slides/figures/fig05_ioi_heads.png
Run from the repository root:  python code/figures/fig05_ioi_heads.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mi_tutorial.data import ioi_items
from mi_tutorial.interventions import head_patching
from mi_tutorial.models import load_model

OUT = Path(__file__).resolve().parents[2] / "slides" / "figures" / "fig05_ioi_heads.png"


def main():
    torch.set_grad_enabled(False)
    model, tok = load_model("gpt2")
    d = ioi_items(n=24, seed=0)
    io, s = (" " + d.io).tolist(), (" " + d.s).tolist()
    R = head_patching(model, tok, d.clean.tolist(), d.corrupt.tolist(), io, s)
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    im = ax.imshow(R, cmap="RdBu_r", vmin=-.7, vmax=.7)
    ax.set_xticks(range(12)); ax.set_yticks(range(12))
    ax.set_xlabel("head"); ax.set_ylabel("block")
    for l in range(12):
        for h in range(12):
            if abs(R[l, h]) >= .1:
                ax.text(h, l, f"{R[l, h]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(R[l, h]) > .4 else "black")
    fig.colorbar(im, ax=ax, shrink=.8, label="share restored")
    plt.tight_layout(); plt.savefig(OUT)
    top = sorted(((R[l, h], l, h) for l in range(12) for h in range(12)), reverse=True)[:6]
    print("wrote", OUT.name, [(l, h, round(v, 2)) for v, l, h in top])


if __name__ == "__main__":
    main()
