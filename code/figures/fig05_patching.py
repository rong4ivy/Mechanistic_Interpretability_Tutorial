"""Activation patching on GPT-2 small, layer by layer.

Left: the valence pair "The news was wonderful/terrible, and I felt so" (score: logit " happy" − " sad"),
denoising at the emotion word and at the last token, with the attribution-patching estimate.
Right: the agreement pairs "The keys/key to the cabinet" over 16 subject nouns (score: " are" − " is"),
denoising at the subject and at the last token.

Output: slides/figures/fig05_patching.png
Run from the repository root:  python code/figures/fig05_patching.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mi_tutorial.data import AGREEMENT_SUBJECTS
from mi_tutorial.interventions import attribution_patching, patch_recovery
from mi_tutorial.models import load_model, logit_diff

OUT = Path(__file__).resolve().parents[2] / "slides" / "figures" / "fig05_patching.png"
CLEAN, CORRUPT = "The news was wonderful, and I felt so", "The news was terrible, and I felt so"
LAYERS = list(range(1, 13))


def valence(model, tok):
    real = {p: [patch_recovery(model, tok, CLEAN, CORRUPT, l, p, " happy", " sad") for l in LAYERS] for p in (3, -1)}
    with torch.enable_grad():
        est = attribution_patching(model, tok, CLEAN, CORRUPT, " happy", " sad")
    gap = logit_diff(model, tok, CLEAN, " happy", " sad") - logit_diff(model, tok, CORRUPT, " happy", " sad")
    return real, {3: est[:, 3] / gap, -1: est[:, -1] / gap}


def agreement(model, tok):
    out = {1: np.zeros(12), -1: np.zeros(12)}
    for sg, pl in AGREEMENT_SUBJECTS:
        for p in out:
            out[p] += [patch_recovery(model, tok, f"The {pl} to the cabinet", f"The {sg} to the cabinet",
                                      l, p, " are", " is") for l in LAYERS]
    return {p: v / len(AGREEMENT_SUBJECTS) for p, v in out.items()}


def main():
    torch.set_grad_enabled(False)
    model, tok = load_model("gpt2")
    real, est = valence(model, tok)
    agr = agreement(model, tok)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=200, sharey=True)
    ax = axes[0]
    ax.plot(LAYERS, real[3], "o-", lw=2, color="C0", label="patch at wonderful")
    ax.plot(LAYERS, real[-1], "s-", lw=2, color="C1", label="patch at so (last token)")
    ax.plot(LAYERS, est[3], "o:", color="C0", alpha=.7, label="attribution estimate, wonderful")
    ax.plot(LAYERS, est[-1], "s:", color="C1", alpha=.7, label="attribution estimate, so")
    ax.set_title("wonderful / terrible … I felt so", fontsize=10)
    ax = axes[1]
    ax.plot(LAYERS, agr[1], "o-", lw=2, color="C0", label="patch at the subject")
    ax.plot(LAYERS, agr[-1], "s-", lw=2, color="C1", label="patch at the last token")
    ax.set_title("The keys / key to the cabinet  (16 nouns)", fontsize=10)
    for ax in axes:
        ax.set_xticks(LAYERS); ax.set_xlabel("layer"); ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of the difference restored")
    plt.tight_layout(); plt.savefig(OUT)
    r = lambda v: [round(float(x), 2) for x in v]
    print("wrote", OUT.name, "valence", r(real[3]), r(real[-1]), "est", r(est[3]), r(est[-1]), "agr", r(agr[1]), r(agr[-1]))


if __name__ == "__main__":
    main()
