"""Layer-wise logistic probes on GPT-2 small, tested on new subject nouns:
subject number, nearby-noun number, and subject number in an untrained GPT-2 of the same shape.

Output: slides/figures/fig04_probe_layers.png
Run from the repository root:  python code/figures/fig04_probe_layers.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import GPT2LMHeadModel

from mi_tutorial.activations import last_token_vectors
from mi_tutorial.data import agreement_items
from mi_tutorial.models import load_model, set_seed
from mi_tutorial.probes import probe_accuracy

OUT = Path(__file__).resolve().parents[2] / "slides" / "figures" / "fig04_probe_layers.png"


def curve(V, y, tr, te):
    return [probe_accuracy(V[tr, l], y[tr], V[te, l], y[te]) for l in range(V.shape[1])]


def main():
    torch.set_grad_enabled(False)
    model, tok = load_model("gpt2")
    d = agreement_items()
    tr, te = (d.split == "train").values, (d.split == "test").values
    ys, yn = (d.subject == "pl").values.astype(int), (d.nearby == "pl").values.astype(int)
    V = last_token_vectors(model, tok, d.prefix.tolist(), batch_size=64).numpy()
    set_seed(0)
    untrained = GPT2LMHeadModel(model.config).eval()
    U = last_token_vectors(untrained, tok, d.prefix.tolist(), batch_size=64).numpy()
    lines = {"subject number": curve(V, ys, tr, te), "nearby-noun number": curve(V, yn, tr, te),
             "subject number, untrained GPT-2": curve(U, ys, tr, te)}
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    for (name, acc), style in zip(lines.items(), ["o-", "s--", "^:"]):
        ax.plot(range(13), acc, style, label=name, lw=2)
    ax.axhline(.5, color="gray", ls="--", lw=1)
    ax.set_ylim(.3, 1.05); ax.set_xticks(range(13))
    ax.set_xlabel("layer (0 = embedding)"); ax.set_ylabel("accuracy on new nouns")
    ax.legend(fontsize=9, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(OUT)
    print("wrote", OUT.name, {k: [round(x, 2) for x in v] for k, v in lines.items()})


if __name__ == "__main__":
    main()
