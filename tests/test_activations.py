import pytest
import torch

from mi_tutorial.models import load_model
from mi_tutorial.activations import (
    hidden_states, capture, last_token_vectors, word_vector,
    center, cosine_matrix, activation_bytes,
)

TINY = "sshleifer/tiny-gpt2"


@pytest.fixture(scope="module")
def mt():
    return load_model(TINY, device=torch.device("cpu"))


def test_hidden_states_shape(mt):
    m, tok = mt
    H = hidden_states(m, tok, "The cat sat")
    assert H.shape == (m.config.n_layer + 1, len(tok("The cat sat").input_ids), m.config.n_embd)


def test_hook_equals_hidden_states_and_last_has_ln_f(mt):
    m, tok = mt
    L = m.config.n_layer
    blocks = {f"block{i}": m.transformer.h[i] for i in range(L)}
    with capture(m, blocks) as out:
        m(**tok("The cat sat", return_tensors="pt"))
    H = hidden_states(m, tok, "The cat sat")
    for i in range(L - 1):
        assert torch.allclose(out[f"block{i}"][0], H[i + 1], atol=1e-5)
    last = out[f"block{L-1}"][0]
    assert not torch.allclose(last, H[L], atol=1e-5)
    assert torch.allclose(m.transformer.ln_f(last), H[L], atol=1e-5)


def test_capture_removes_hooks_on_exception(mt):
    m, _ = mt
    before = dict(m.transformer.h[0]._forward_hooks)   # transformers installs its own hooks
    with pytest.raises(RuntimeError):
        with capture(m, {"b0": m.transformer.h[0]}):
            assert len(m.transformer.h[0]._forward_hooks) == len(before) + 1
            raise RuntimeError("boom")
    assert dict(m.transformer.h[0]._forward_hooks) == before


def test_batched_last_token_equals_single(mt):
    m, tok = mt
    texts = ["Hi", "The cat sat on the mat today", "A dog"]
    batched = last_token_vectors(m, tok, texts, batch_size=3)
    for i, t in enumerate(texts):
        single = last_token_vectors(m, tok, [t], batch_size=1)[0]
        assert torch.allclose(batched[i], single, atol=1e-5)
    assert last_token_vectors(m, tok, texts, layer=1).shape == (3, m.config.n_embd)


def test_word_vector_pooling_and_errors(mt):
    m, tok = mt
    frames = ["I saw the {} yesterday.", "This is the {}."]
    mean_v = word_vector(m, tok, "Eiffel", frames, layer=1, pooling="mean")
    last_v = word_vector(m, tok, "Eiffel", frames, layer=1, pooling="last")
    assert mean_v.shape == last_v.shape == (m.config.n_embd,)
    assert not torch.allclose(mean_v, last_v)
    with pytest.raises(ValueError, match="no placeholder"):
        word_vector(m, tok, "cat", ["I saw a cat."], layer=1)
    with pytest.raises(ValueError, match="placeholder"):
        word_vector(m, tok, "cat", ["{} and {}"], layer=1)


def test_center_and_cosine():
    X = torch.randn(5, 8) + 10.0
    Xc, mu = center(X)
    assert torch.allclose(Xc.mean(0), torch.zeros(8), atol=1e-5)
    C = cosine_matrix(Xc)
    assert C.shape == (5, 5) and torch.allclose(torch.diag(C), torch.ones(5), atol=1e-5)


def test_activation_bytes():
    assert activation_bytes(1000, 13, 768) == 1000 * 13 * 768 * 4
    assert activation_bytes(1000, 13, 768, torch.float16) == 1000 * 13 * 768 * 2


def test_logit_lens_last_layer_matches_model_output(mt):
    from mi_tutorial.activations import logit_lens
    m, tok = mt
    text = "The cat sat on the"
    lens = logit_lens(m, tok, text, k=1)
    assert len(lens) == m.config.n_layer + 1
    top = m(**tok(text, return_tensors="pt")).logits[0, -1].argmax().item()
    assert lens[-1][0] == tok.decode(top)


@pytest.mark.slow
def test_logit_lens_gpt2_paris_at_end():
    from mi_tutorial.activations import logit_lens
    m, tok = load_model("gpt2")
    assert logit_lens(m, tok, "The Eiffel Tower is located in the city of")[-1][0] == " Paris"


def test_word_vector_whole_word_inside_other_words(mt):
    # "he" occurs inside "the", "art" inside "Start": the slot position defines the word, no error
    m, tok = mt
    assert word_vector(m, tok, "he", ["I saw the {} yesterday."], layer=1).shape == (m.config.n_embd,)
    assert word_vector(m, tok, "art", ["Start the {} now."], layer=1).shape == (m.config.n_embd,)


def test_word_vector_uses_the_slot_not_a_repeat_later(mt):
    # the slot is the first word; a causal model's vector there ignores what follows
    m, tok = mt
    a = word_vector(m, tok, "cat", ["{} and cat"], layer=1)
    b = word_vector(m, tok, "cat", ["{} and dog"], layer=1)
    assert torch.allclose(a, b, atol=1e-5)


def test_last_token_vectors_safe_with_left_padding_tokenizer(mt):
    m, tok = mt
    texts = ["Hi", "The cat sat on the mat today"]
    expected = [last_token_vectors(m, tok, [t])[0] for t in texts]
    tok.padding_side = "left"
    try:
        got = last_token_vectors(m, tok, texts, batch_size=2)
        assert tok.padding_side == "left"                      # caller's setting restored
    finally:
        tok.padding_side = "right"
    for g, e in zip(got, expected):
        assert torch.allclose(g, e, atol=1e-5)


@pytest.mark.slow
def test_batched_equals_single_gpt2_up_to_float_error():
    m, tok = load_model("gpt2")
    texts = ["Hi", "The cat sat on the mat today", "A dog"]
    batched = last_token_vectors(m, tok, texts, batch_size=3)
    for i, t in enumerate(texts):
        assert torch.allclose(batched[i], last_token_vectors(m, tok, [t])[0], atol=1e-3)
