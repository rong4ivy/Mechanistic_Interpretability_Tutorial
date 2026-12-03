"""Steering GPT-2 small at layer 8 along three directions, on agreement prefixes with new subject nouns.

x: strength α (fraction of the average vector length at layer 8); y: share of prefixes where GPT-2
prefers " are" over " is". Directions: subject number (mass-mean, built on training nouns),
nearby-noun number, and a random direction of the same length.

Output: slides/figures/fig05_steering_agreement.png
Run from the repository root:  python code/figures/fig05_steering_agreement.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mi_tutorial.activations import last_token_vectors
from mi_tutorial.data import agreement_items
from mi_tutorial.interventions import _batch, add_direction, edit_layer
from mi_tutorial.models import load_model, single_token_id
from mi_tutorial.probes import mass_mean_direction

OUT = Path(__file__).resolve().parents[2] / "slides" / "figures" / "fig05_steering_agreement.png"
LAYER, ALPHAS = 8, np.round(np.arange(-0.2, 0.201, 0.05), 2)


@torch.no_grad()
def share_are(model, tok, texts, fn=None):
    enc, last = _batch(tok, texts, model.device)
    are, is_ = single_token_id(tok, " are"), single_token_id(tok, " is")
    def run():
        lg = model(**enc).logits[torch.arange(len(texts)), last]
        return (lg[:, are] > lg[:, is_]).float().mean().item()
    if fn is None:
        return run()
    with edit_layer(model, LAYER, fn):
        return run()


def steering_curves(model, tok):
    d = agreement_items()
    tr, te = (d.split == "train").values, (d.split == "test").values
    X = last_token_vectors(model, tok, d.prefix.tolist(), batch_size=64)[:, LAYER].numpy()
    ys, yn = (d.subject == "pl").values, (d.nearby == "pl").values
    dirs = {"subject number": mass_mean_direction(X[tr & ys], X[tr & ~ys]),
            "nearby-noun number": mass_mean_direction(X[tr & yn], X[tr & ~yn]),
            "random direction": np.random.default_rng(0).normal(size=X.shape[1])}
    scale = float(np.linalg.norm(X[tr], axis=1).mean())
    texts = d[te].prefix.tolist()
    return {k: [share_are(model, tok, texts, add_direction(torch.tensor(v, dtype=torch.float32), a, scale, positions=[-1]))
                for a in ALPHAS] for k, v in dirs.items()}, share_are(model, tok, texts)


def main():
    model, tok = load_model("gpt2")
    curves, base = steering_curves(model, tok)
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    for (name, ys), style in zip(curves.items(), ["o-", "s--", "^:"]):
        ax.plot(ALPHAS, ys, style, lw=2, label=name)
    ax.axhline(base, color="gray", ls="--", lw=1)
    ax.text(ALPHAS[0], base + .03, "no steering: half the prefixes are plural", fontsize=8, color="gray")
    ax.set_xlabel("strength α (fraction of the average vector length, layer 8)")
    ax.set_ylabel('share preferring " are"')
    ax.set_ylim(-.05, 1.05); ax.legend(fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(OUT)
    print("wrote", OUT.name, "base", round(base, 2), {k: [round(x, 2) for x in v] for k, v in curves.items()})


if __name__ == "__main__":
    main()
