"""Attention pattern of head 7.4 of GPT-2 small (block 7, head 4: the head with the largest direct
effect on are vs is) on 'The keys to the cabinet'.

Output: slides/figures/fig03_attention_head.png
Run from the repository root:  python code/figures/fig03_attention_head.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mi_tutorial.models import load_model

OUT = Path(__file__).resolve().parents[2] / "slides" / "figures" / "fig03_attention_head.png"
TEXT, BLOCK, HEAD = "The keys to the cabinet", 7, 4


def main():
    torch.set_grad_enabled(False)
    model, tok = load_model("gpt2")
    model.set_attn_implementation("eager")
    att = model(**tok(TEXT, return_tensors="pt"), output_attentions=True).attentions[BLOCK][0, HEAD]
    toks = [tok.decode([i]).strip() for i in tok(TEXT).input_ids]
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    ax.imshow(att, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(toks)):
        for j in range(i + 1):
            ax.text(j, i, f"{att[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if att[i, j] > .55 else "#1f2a37")
    ax.set_xticks(range(len(toks)), toks); ax.set_yticks(range(len(toks)), toks)
    ax.set_xlabel("attended to"); ax.set_ylabel("position attending")
    ax.set_title(f"Head {BLOCK}.{HEAD}", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUT)
    print("wrote", OUT.name, "| last row:", [round(x, 2) for x in att[-1].tolist()])


if __name__ == "__main__":
    main()
