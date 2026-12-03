"""Load a model and read its next-token predictions."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device(prefer_gpu: bool = True) -> torch.device:
    """CUDA if available and wanted, otherwise CPU.

    Apple's MPS is not chosen automatically: some operations still give slightly
    different numbers there, which would make the notebooks' checks fail.
    """
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 0) -> None:
    """Make Python, NumPy and PyTorch random numbers repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(name: str = "gpt2", device: torch.device | None = None):
    """Return ``(model, tokenizer)`` in evaluation mode.

    The tokenizer pads on the right with the end-of-text token, so that the
    position of each text's last real token is ``attention_mask.sum() - 1``.
    """
    device = device or get_device()
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    return model, tok


def single_token_id(tok, word: str) -> int:
    """The id of ``word`` if it is exactly one token; otherwise a ValueError.

    Remember the leading space: GPT-2 treats " Paris" and "Paris" as different tokens.
    """
    ids = tok.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        pieces = tok.convert_ids_to_tokens(ids)
        raise ValueError(f"{word!r} is {len(ids)} tokens {pieces}, not one; choose a single-token word")
    return ids[0]


@torch.no_grad()
def _last_logits(model, tok, text: str) -> torch.Tensor:
    enc = tok(text, return_tensors="pt").to(model.device)
    return model(**enc).logits[0, -1]


def next_token_table(model, tok, text: str, k: int = 10) -> pd.DataFrame:
    """The k most likely next tokens with their logits and probabilities."""
    logits = _last_logits(model, tok, text)
    probs = logits.softmax(-1)
    top = probs.topk(k)
    return pd.DataFrame(
        {
            "token": [tok.decode([i]) for i in top.indices.tolist()],
            "logit": logits[top.indices].tolist(),
            "prob": top.values.tolist(),
        }
    )


def logit_diff(model, tok, text: str, a: str, b: str) -> float:
    """Logit of ``a`` minus logit of ``b`` as the next token after ``text``."""
    logits = _last_logits(model, tok, text)
    return (logits[single_token_id(tok, a)] - logits[single_token_id(tok, b)]).item()
