"""Direct logit attribution for 'The keys to the cabinet' → are vs is, GPT-2 small:
left, every component; right, every attention head.

Output: slides/figures/fig03_dla_agreement.png
Run from the repository root:  python code/figures/fig03_dla_agreement.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mi_tutorial.models import load_model
from mi_tutorial.lens import direct_logit_attribution, head_dla

OUT = Path(__file__).resolve().parents[2] / "slides" / "figures" / "fig03_dla_agreement.png"
TEXT = "The keys to the cabinet"


def main():
    torch.set_grad_enabled(False)
    model, tok = load_model("gpt2")
    df = direct_logit_attribution(model, tok, TEXT, " are", " is")
    H = head_dla(model, tok, TEXT, " are", " is")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.5, 1]})
    colours = ["#7a8794" if k == "embed" else "#1f5f99" if k.startswith("attn") else "#c2571a" for k in df.index]
    a.bar(range(len(df)), df.dla, color=colours)
    a.axhline(0, color="black", lw=.8)
    a.set_xticks(range(len(df)), df.index, rotation=90, fontsize=8.5)
    a.set_ylabel("direct contribution to logit(are) − logit(is)")
    a.set_title(f"Components (blue = attention, orange = MLP); sum = {df.attrs['total']:.2f}", fontsize=11)
    lim = abs(H.values).max()
    im = b.imshow(H.values, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
    b.set_xlabel("head"); b.set_ylabel("block")
    b.set_xticks(range(12)); b.set_yticks(range(12))
    b.set_title("Attention heads", fontsize=11)
    fig.colorbar(im, ax=b, fraction=.04, pad=.02)
    for ax in (a, b):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT)
    top = H.stack().sort_values().tail(3)
    print("wrote", OUT.name, "| top heads:", {f"{l}.{h}": round(v, 2) for (l, h), v in top.items()})


if __name__ == "__main__":
    main()
