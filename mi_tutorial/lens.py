"""Looking at what each layer and component writes towards the output.

* ``lens_logits``: the logit lens, every layer decoded with the model's own final LayerNorm and
  unembedding.
* ``direct_logit_attribution``: the final logit difference split into the direct contributions of
  the embedding, every attention layer and every MLP.
* ``head_dla``: the attention part split further into the 12 heads of each layer.

Layer numbering: row ``l`` of ``lens_logits`` is ``hidden_states[l]`` (0 = embedding, ``l`` = output
of block ``h[l-1]``). Component names ``attn{i}``/``mlp{i}`` use the block index ``h[i]``.
"""

from __future__ import annotations

import pandas as pd
import torch

from .activations import capture, hidden_states
from .models import single_token_id


@torch.no_grad()
def lens_logits(model, tok, text: str, position: int = -1) -> torch.Tensor:
    """Logits for the next token decoded from every state: ``[n_layers + 1, vocab]``.

    States 0..n-1 go through the final LayerNorm first; the last state already has it
    (Hugging Face applies it before returning ``hidden_states[-1]``), so the last row
    equals the model's own logits.
    """
    H = hidden_states(model, tok, text)[:, position].to(model.device)
    n = H.shape[0] - 1
    normed = torch.cat([model.transformer.ln_f(H[:n]), H[n:]])
    return model.lm_head(normed).cpu()


def token_rank(logits_row: torch.Tensor, token_id: int) -> int:
    """Rank of ``token_id`` among all tokens (1 = highest logit)."""
    return int((logits_row > logits_row[token_id]).sum().item()) + 1


def lens_logit_diff(model, tok, text: str, a: str, b: str) -> list[float]:
    """Logit difference ``a`` − ``b`` read with the logit lens at every layer."""
    L = lens_logits(model, tok, text)
    ia, ib = single_token_id(tok, a), single_token_id(tok, b)
    return (L[:, ia] - L[:, ib]).tolist()


def _final_scale(model, final_resid: torch.Tensor) -> torch.Tensor:
    ln = model.transformer.ln_f
    var = final_resid.var(unbiased=False)
    return torch.sqrt(var + ln.eps)


def _project(model, vec: torch.Tensor, sigma: torch.Tensor, direction: torch.Tensor) -> float:
    """Direct effect of one additive piece of the final residual on the logit difference."""
    ln = model.transformer.ln_f
    centred = vec - vec.mean()
    return float(((centred / sigma) * ln.weight) @ direction)


@torch.no_grad()
def _components(model, tok, text: str):
    blocks = model.transformer.h
    modules = {}
    for i, blk in enumerate(blocks):
        modules[f"attn{i}"] = blk.attn
        modules[f"mlp{i}"] = blk.mlp
    with capture(model, modules) as out:
        model(**tok(text, return_tensors="pt").to(model.device))
    H = hidden_states(model, tok, text)
    comps = {"embed": H[0, -1]}
    for i in range(len(blocks)):
        comps[f"attn{i}"] = out[f"attn{i}"][0, -1]
        comps[f"mlp{i}"] = out[f"mlp{i}"][0, -1]
    return comps


def _direction(model, tok, a: str, b: str) -> torch.Tensor:
    W = model.lm_head.weight.detach().cpu()
    return W[single_token_id(tok, a)] - W[single_token_id(tok, b)]


@torch.no_grad()
def direct_logit_attribution(model, tok, text: str, a: str, b: str) -> pd.DataFrame:
    """Split the logit difference ``a`` − ``b`` at the last position into direct contributions.

    The final residual is a sum: embedding + every attention output + every MLP output. The final
    LayerNorm is linear once its scale (the standard deviation of the final residual) is held
    fixed, so each piece contributes ``LN_weight * (piece - mean(piece)) / scale`` projected on the
    unembedding difference. The LayerNorm bias is added to ``embed`` so that the rows sum exactly
    to the model's logit difference, stored in ``df.attrs["total"]``.

    This measures only **direct** effects: what a component writes straight to the output, not what
    it does through later layers.
    """
    comps = {k: v.float().cpu() for k, v in _components(model, tok, text).items()}
    final = sum(comps.values())
    sigma = _final_scale(model, final)
    d = _direction(model, tok, a, b)
    ln = model.transformer.ln_f
    rows = {k: _project(model, v, sigma, d) for k, v in comps.items()}
    rows["embed"] += float(ln.bias.detach().cpu() @ d)
    df = pd.DataFrame({"dla": rows})
    logits = model.lm_head(ln(final.to(model.device))).cpu()
    df.attrs["total"] = float(logits[single_token_id(tok, a)] - logits[single_token_id(tok, b)])
    return df


@torch.no_grad()
def head_dla(model, tok, text: str, a: str, b: str) -> pd.DataFrame:
    """Direct logit attribution of every attention head: ``[layers × heads]`` DataFrame.

    A head's output is its slice of the input to the attention output projection (``c_proj``)
    times the matching rows of that projection. The projection's bias belongs to no head; its
    contribution per layer is in ``df.attrs["bias"]``, so that heads + bias = the ``attn`` row of
    ``direct_logit_attribution``.
    """
    n_layer, n_head = model.config.n_layer, model.config.n_head
    d_head = model.config.n_embd // n_head
    z = {}
    handles = []
    for i, blk in enumerate(model.transformer.h):
        def pre(mod, args, i=i):
            z[i] = args[0][0, -1].detach().float().cpu()
        handles.append(blk.attn.c_proj.register_forward_pre_hook(pre))
    try:
        comps = {k: v.float().cpu() for k, v in _components(model, tok, text).items()}
    finally:
        for h in handles:
            h.remove()
    sigma = _final_scale(model, sum(comps.values()))
    d = _direction(model, tok, a, b)
    table, bias = [], []
    for i, blk in enumerate(model.transformer.h):
        W = blk.attn.c_proj.weight.detach().float().cpu()          # Conv1D: [in, out]
        row = []
        for h in range(n_head):
            sl = slice(h * d_head, (h + 1) * d_head)
            row.append(_project(model, z[i][sl] @ W[sl], sigma, d))
        table.append(row)
        bias.append(_project(model, blk.attn.c_proj.bias.detach().float().cpu(), sigma, d))
    df = pd.DataFrame(table, index=pd.Index(range(n_layer), name="layer"),
                      columns=pd.Index(range(n_head), name="head"))
    df.attrs["bias"] = bias
    return df
