"""Logit-lens map of GPT-2 small: the top guess for the next token at every position and layer.

Output: slides/figures/fig03_logit_lens_map.png
Run from the repository root:  python code/figures/fig03_logit_lens_map.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mi_tutorial.models import load_model
from mi_tutorial.lens import lens_logits

OUT = Path(__file__).resolve().parents[2] / "slides" / "figures" / "fig03_logit_lens_map.png"
TEXT = "The Eiffel Tower is located in the city of"


def main():
    torch.set_grad_enabled(False)
    model, tok = load_model("gpt2")
    toks = [tok.decode([i]).strip() for i in tok(TEXT).input_ids]
    T, n = len(toks), model.config.n_layer + 1
    P, W = np.zeros((n, T)), [[""] * T for _ in range(n)]
    for t in range(T):
        probs = lens_logits(model, tok, TEXT, position=t).softmax(-1)
        v, i = probs.max(-1)
        for layer in range(n):
            P[layer, t] = v[layer].item()
            W[layer][t] = tok.decode([i[layer].item()]).strip() or "↵"
    fig, ax = plt.subplots(figsize=(13, 7.2), dpi=200)
    im = ax.imshow(P, cmap="Blues", vmin=0, vmax=1, origin="lower", aspect="auto")
    for layer in range(n):
        for t in range(T):
            ax.text(t, layer, W[layer][t][:9], ha="center", va="center", fontsize=10,
                    color="white" if P[layer, t] > .55 else "#1f2a37")
    ax.add_patch(plt.Rectangle((T - 1.5, -.5), 1, n, fill=False, ec="#c0392b", lw=2.2))
    ax.set_xticks(range(T), toks, fontsize=12)
    ax.set_yticks(range(n), [f"layer {layer}" for layer in range(n)], fontsize=10.5)
    ax.set_xlabel("input token  (each cell = the decoded guess for the NEXT token)", fontsize=11, color="#4b5563")
    cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.015)
    cb.set_label("probability of the top guess", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    plt.tight_layout()
    plt.savefig(OUT)
    print("wrote", OUT.name, "| last column:", [W[layer][-1] for layer in range(n)])


if __name__ == "__main__":
    main()
