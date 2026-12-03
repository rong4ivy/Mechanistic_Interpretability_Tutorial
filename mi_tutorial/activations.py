"""Record a model's activations, turn words into vectors, centre and compare them."""

from __future__ import annotations

from contextlib import contextmanager

import torch


@torch.no_grad()
def hidden_states(model, tok, text: str) -> torch.Tensor:
    """All residual-stream vectors for one text: ``[n_layers + 1, seq_len, d_model]``.

    Index 0 is the embedding (token + position); index ``l`` (1–12 in GPT-2 small) is the
    output of block ``model.transformer.h[l - 1]`` (blocks are numbered from 0 in code).
    Careful: in Hugging Face GPT-2 the **last** entry already has the final LayerNorm
    (``ln_f``) applied, unlike all the others.
    """
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model(**enc, output_hidden_states=True)
    return torch.stack([h[0] for h in out.hidden_states]).cpu()


@contextmanager
def capture(model, modules: dict):
    """Record the outputs of chosen modules during forward passes inside the block.

    >>> with capture(model, {"block6": model.transformer.h[6]}) as out:
    ...     model(**inputs)
    >>> out["block6"].shape          # [batch, seq_len, d_model]

    If a module returns a tuple, its first element is stored. The hooks are removed
    when the block ends, also if an error happens inside it.
    """
    store: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            store[name] = value.detach().cpu()
        return hook

    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        yield store
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def last_token_vectors(model, tok, texts: list[str], layer: int | None = None,
                       batch_size: int = 16) -> torch.Tensor:
    """The vector of each text's last real token.

    Returns ``[n_texts, n_layers + 1, d_model]``, or ``[n_texts, d_model]`` for one ``layer``
    (``layer`` indexes ``hidden_states``: 0 = embeddings, ``l`` = output of block ``h[l-1]``;
    the last state already includes the final LayerNorm).
    Texts are run in batches padded on the right; the attention mask tells us where each
    text ends, so the result equals running every text on its own, up to float error
    (about 1e-4 for GPT-2 small). A tokenizer set to pad on the left is padded on the right
    for this call and restored afterwards.
    """
    side = tok.padding_side
    tok.padding_side = "right"
    try:
        rows = []
        for start in range(0, len(texts), batch_size):
            enc = tok(texts[start:start + batch_size], return_tensors="pt", padding=True).to(model.device)
            out = model(**enc, output_hidden_states=True)
            H = torch.stack(out.hidden_states, dim=1)            # [batch, layers+1, seq, d]
            last = enc["attention_mask"].sum(1) - 1               # right padding
            rows.append(H[torch.arange(H.shape[0]), :, last].cpu())
    finally:
        tok.padding_side = side
    V = torch.cat(rows)
    return V if layer is None else V[:, layer]


def _word_token_positions(tok, text: str, start: int, end: int) -> list[int]:
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    return [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start]


@torch.no_grad()
def word_vector(model, tok, word: str, frames: list[str], layer: int,
                pooling: str = "mean") -> torch.Tensor:
    """One vector for ``word``: put it into each carrier frame, pool its tokens, average frames.

    Each frame contains exactly one ``{}`` where the word goes, e.g. ``"I saw the {} yesterday."``.
    The word's tokens are those that overlap the slot, so other occurrences of the same
    letters elsewhere in the frame do not matter. ``layer`` indexes ``hidden_states``.
    ``pooling="mean"`` averages the word's tokens; ``"last"`` takes its last token.
    """
    if pooling not in ("mean", "last"):
        raise ValueError(f"pooling must be 'mean' or 'last', not {pooling!r}")
    vectors = []
    for frame in frames:
        if frame.count("{}") != 1:
            raise ValueError(f"no placeholder '{{}}' (or more than one) in frame {frame!r}")
        start = frame.index("{}")
        text = frame[:start] + word + frame[start + 2:]
        positions = _word_token_positions(tok, text, start, start + len(word))
        if not positions:
            raise ValueError(f"no tokens found for {word!r} in {text!r}")
        H = hidden_states(model, tok, text)[layer]            # [seq, d]
        span = H[positions]
        vectors.append(span.mean(0) if pooling == "mean" else span[-1])
    return torch.stack(vectors).mean(0)


def center(X: torch.Tensor, mean: torch.Tensor | None = None):
    """Subtract the mean vector (computed over rows unless given). Returns ``(X - mean, mean)``."""
    mean = X.mean(0) if mean is None else mean
    return X - mean, mean


def cosine_matrix(X: torch.Tensor) -> torch.Tensor:
    """Cosine similarity between every pair of rows: ``[n, n]``."""
    Xn = torch.nn.functional.normalize(X.float(), dim=-1)
    return Xn @ Xn.T


def activation_bytes(n_texts: int, n_layers: int, d_model: int, dtype=torch.float32) -> int:
    """Memory needed to store one vector per text and layer."""
    return n_texts * n_layers * d_model * torch.tensor([], dtype=dtype).element_size()


@torch.no_grad()
def logit_lens(model, tok, text: str, position: int = -1, k: int = 1) -> list[list[str]]:
    """Ask every layer for its best guesses of the next token (the logit lens).

    Each layer's vector at ``position`` goes through the final LayerNorm and the
    unembedding. The last layer already has the LayerNorm applied (see
    ``hidden_states``), so it is not applied a second time.
    Returns one list of ``k`` token strings per layer, embedding first.
    """
    H = hidden_states(model, tok, text)[:, position].to(model.device)   # [layers+1, d]
    n = H.shape[0] - 1
    normed = torch.cat([model.transformer.ln_f(H[:n]), H[n:]])
    logits = model.lm_head(normed)
    return [[tok.decode([i]) for i in row] for row in logits.topk(k).indices.tolist()]
