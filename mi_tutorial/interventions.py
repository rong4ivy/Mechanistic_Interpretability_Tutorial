"""Changing activations while the model runs: steering, patching, ablation.

Layer numbering follows the rest of the tutorial: "layer ℓ" is ``hidden_states[ℓ]``, the output of
block ``model.transformer.h[ℓ - 1]``. Editing layer ℓ therefore hooks that block's output, for
ℓ = 1 … n_layer. The weights never change; every hook is removed when its ``with`` block ends,
also after an error.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from .activations import capture
from .models import logit_diff, single_token_id


def _check_layer(model, layer: int) -> None:
    n = model.config.n_layer
    if not 1 <= layer <= n:
        raise ValueError(f"layer must be 1..{n}: layer ℓ is the output of block "
                         f"model.transformer.h[layer - 1] (got layer={layer})")


@contextmanager
def edit_module(module, fn):
    """Replace ``module``'s output ``h`` by ``fn(h)`` while the block is active.

    Works for modules that return a tensor (an MLP) and for those that return a tuple whose
    first element is the hidden state (a GPT-2 block, an attention module).
    """
    def hook(mod, inputs, output):
        if isinstance(output, tuple):
            return (fn(output[0].clone()),) + tuple(output[1:])
        return fn(output.clone())

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def edit_layer(model, layer: int, fn):
    """Edit the residual stream at layer ℓ (the output of block ``h[ℓ - 1]``) with ``fn``."""
    _check_layer(model, layer)
    with edit_module(model.transformer.h[layer - 1], fn):
        yield


def _unit(v) -> torch.Tensor:
    v = torch.as_tensor(v, dtype=torch.float32)
    return v / v.norm()


def add_direction(direction, alpha: float, scale: float, positions=None):
    """Steering edit: add ``alpha * scale * v̂`` (``scale`` = typical vector length at that layer)."""
    push = alpha * scale * _unit(direction)

    def fn(h):
        p = push.to(h.device, h.dtype)
        if positions is None:
            return h + p
        h[:, positions] += p
        return h
    return fn


def project_out(direction):
    """Directional ablation: remove the component along ``v̂`` at every position."""
    v = _unit(direction)

    def fn(h):
        u = v.to(h.device, h.dtype)
        return h - (h @ u)[..., None] * u
    return fn


def paste(source: torch.Tensor, position):
    """Patching edit: overwrite the vectors at ``position`` with ``source[position]`` (``source``: [T, d])."""
    def fn(h):
        h[0, position] = source[position].to(h.device, h.dtype)
        return h
    return fn


def _block_output(model, tok, text: str, layer: int) -> torch.Tensor:
    with capture(model, {"x": model.transformer.h[layer - 1]}) as out:
        with torch.no_grad():
            model(**tok(text, return_tensors="pt").to(model.device))
    return out["x"][0]


def _check_aligned(tok, clean: str, corrupt: str) -> None:
    n_clean, n_corrupt = len(tok(clean).input_ids), len(tok(corrupt).input_ids)
    if n_clean != n_corrupt:
        raise ValueError(f"clean and corrupt texts must have the same number of tokens so that positions "
                         f"match: {clean!r} has {n_clean}, {corrupt!r} has {n_corrupt}")


def patch_recovery(model, tok, clean: str, corrupt: str, layer: int, position, a: str, b: str,
                   mode: str = "denoise") -> float:
    """Share of the clean–corrupt difference in ``logit(a) − logit(b)`` moved by one patch.

    ``mode="denoise"``: run the corrupt text with the clean vector pasted at (layer, position);
    returns the share of the effect **restored** (0 = nothing, 1 = everything).
    ``mode="noise"``: run the clean text with the corrupt vector pasted; returns the share of the
    effect **destroyed**. ``position`` may be an int, a list or ``slice(None)``.
    """
    _check_layer(model, layer)
    _check_aligned(tok, clean, corrupt)
    s_clean, s_corrupt = logit_diff(model, tok, clean, a, b), logit_diff(model, tok, corrupt, a, b)
    if abs(s_clean - s_corrupt) < 1e-8:
        raise ValueError(f"the score is the same for {clean!r} and {corrupt!r}; nothing to recover")
    if mode == "denoise":
        with edit_layer(model, layer, paste(_block_output(model, tok, clean, layer), position)):
            s = logit_diff(model, tok, corrupt, a, b)
        return (s - s_corrupt) / (s_clean - s_corrupt)
    if mode == "noise":
        with edit_layer(model, layer, paste(_block_output(model, tok, corrupt, layer), position)):
            s = logit_diff(model, tok, clean, a, b)
        return (s_clean - s) / (s_clean - s_corrupt)
    raise ValueError(f"mode must be 'denoise' or 'noise', not {mode!r}")


def attribution_patching(model, tok, clean: str, corrupt: str, a: str, b: str) -> np.ndarray:
    """First-order estimate of every (layer, position) denoising patch: ``[n_layer, T]``.

    One forward and one backward pass on the corrupt text give the gradient of the score with
    respect to each block output; the estimated effect of pasting the clean vector is
    ``(h_clean − h_corrupt) · gradient``, in logit-difference units (divide by
    ``score_clean − score_corrupt`` for a recovery share). Row ℓ−1 is layer ℓ.
    """
    _check_aligned(tok, clean, corrupt)
    n = model.config.n_layer
    blocks = {i: model.transformer.h[i] for i in range(n)}
    with capture(model, blocks) as clean_out:
        with torch.no_grad():
            model(**tok(clean, return_tensors="pt").to(model.device))
    acts, handles = {}, []
    for i, blk in blocks.items():
        def hook(mod, inp, out, i=i):
            h = out[0] if isinstance(out, tuple) else out
            h.retain_grad()
            acts[i] = h
        handles.append(blk.register_forward_hook(hook))
    try:
        with torch.enable_grad():
            logits = model(**tok(corrupt, return_tensors="pt").to(model.device)).logits[0, -1]
            score = logits[single_token_id(tok, a)] - logits[single_token_id(tok, b)]
            score.backward()
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
    est = [((clean_out[i][0].to(acts[i].device) - acts[i][0].detach()) * acts[i].grad[0]).sum(-1)
           for i in range(n)]
    return torch.stack(est).cpu().numpy()


def _head_slices(model):
    d_head = model.config.n_embd // model.config.n_head
    return d_head


@torch.no_grad()
def head_means(model, tok, texts: list[str]) -> dict[int, torch.Tensor]:
    """Mean input to each layer's attention output projection (all heads), over all positions of ``texts``."""
    sums, counts, handles = {}, {}, []
    for i, blk in enumerate(model.transformer.h):
        def pre(mod, args, i=i):
            z = args[0].detach().float().reshape(-1, args[0].shape[-1])
            sums[i] = sums.get(i, 0) + z.sum(0)
            counts[i] = counts.get(i, 0) + z.shape[0]
        handles.append(blk.attn.c_proj.register_forward_pre_hook(pre))
    try:
        for t in texts:
            model(**tok(t, return_tensors="pt").to(model.device))
    finally:
        for h in handles:
            h.remove()
    return {i: (sums[i] / counts[i]).cpu() for i in sums}


@contextmanager
def ablate_heads(model, heads: list[tuple[int, int]], how: str = "zero", means=None):
    """Replace the output of the given heads ``(block, head)`` with zero or with their mean.

    For ``how="mean"`` pass ``means`` from ``head_means`` (computed on a reference set of texts).
    """
    if how not in ("zero", "mean"):
        raise ValueError(f"how must be 'zero' or 'mean', not {how!r}")
    if how == "mean" and means is None:
        raise ValueError("how='mean' needs means=head_means(model, tok, reference_texts)")
    d_head = _head_slices(model)
    n_layer, n_head = model.config.n_layer, model.config.n_head
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        if not (0 <= layer < n_layer and 0 <= head < n_head):
            raise ValueError(f"head ({layer}, {head}) does not exist: blocks 0..{n_layer - 1}, heads 0..{n_head - 1}")
        by_layer.setdefault(layer, []).append(head)
    handles = []
    try:
        for layer, hs in by_layer.items():
            def pre(mod, args, hs=hs, layer=layer):
                z = args[0].clone()
                for h in hs:
                    sl = slice(h * d_head, (h + 1) * d_head)
                    z[..., sl] = 0 if how == "zero" else means[layer][sl].to(z.device, z.dtype)
                return (z,) + tuple(args[1:])
            handles.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(pre))
        yield
    finally:
        for h in handles:
            h.remove()


def _batch(tok, texts: list[str], device):
    """Right-padded batch and the index of each text's last real token."""
    side, pad = tok.padding_side, tok.pad_token
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        enc = tok(texts, return_tensors="pt", padding=True).to(device)
    finally:
        tok.padding_side = side
        if pad is None:
            tok.pad_token = None
    return enc, enc.attention_mask.sum(1) - 1


@torch.no_grad()
def mean_logit_diff(model, tok, texts: list[str], a: list[str], b: list[str]) -> float:
    """Average over texts of ``logit(a_i) − logit(b_i)`` at each text's last token, in one batch."""
    if not (len(texts) == len(a) == len(b)):
        raise ValueError(f"texts, a and b must have the same length, got {len(texts)}, {len(a)}, {len(b)}")
    enc, last = _batch(tok, texts, model.device)
    rows = torch.arange(len(texts), device=model.device)
    logits = model(**enc).logits[rows, last]
    ia = torch.tensor([single_token_id(tok, x) for x in a], device=model.device)
    ib = torch.tensor([single_token_id(tok, x) for x in b], device=model.device)
    return (logits[rows, ia] - logits[rows, ib]).float().mean().item()


@torch.no_grad()
def head_patching(model, tok, clean: list[str], corrupt: list[str], a: list[str], b: list[str]) -> np.ndarray:
    """Denoising patch of every attention head, one at a time: ``[n_layer, n_head]``.

    For head (l, h), the corrupt texts are run with that head's output (its slice of the input to
    ``c_proj``) taken from the clean run, at every position. The value is the share of the
    difference in mean ``logit(a) − logit(b)`` between clean and corrupt runs that comes back.
    Clean and corrupt text i must have the same number of tokens.
    """
    if not (len(clean) == len(corrupt) == len(a) == len(b)):
        raise ValueError(f"clean, corrupt, a and b must have the same length, "
                         f"got {len(clean)}, {len(corrupt)}, {len(a)}, {len(b)}")
    for c, k in zip(clean, corrupt):
        _check_aligned(tok, c, k)
    d_head = _head_slices(model)
    n_layer, n_head = model.config.n_layer, model.config.n_head
    enc_c, _ = _batch(tok, clean, model.device)
    enc_k, _ = _batch(tok, corrupt, model.device)
    stored, handles = {}, []
    for i, blk in enumerate(model.transformer.h):
        handles.append(blk.attn.c_proj.register_forward_pre_hook(
            lambda mod, args, i=i: stored.__setitem__(i, args[0].clone())))
    try:
        model(**enc_c)
    finally:
        for h in handles:
            h.remove()
    s_clean = mean_logit_diff(model, tok, clean, a, b)
    s_corrupt = mean_logit_diff(model, tok, corrupt, a, b)
    out = np.zeros((n_layer, n_head))
    for layer in range(n_layer):
        for head in range(n_head):
            sl = slice(head * d_head, (head + 1) * d_head)

            def pre(mod, args, layer=layer, sl=sl):
                z = args[0].clone()
                z[..., sl] = stored[layer][..., sl]
                return (z,) + tuple(args[1:])
            h = model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(pre)
            try:
                out[layer, head] = (mean_logit_diff(model, tok, corrupt, a, b) - s_corrupt) / (s_clean - s_corrupt)
            finally:
                h.remove()
    return out
