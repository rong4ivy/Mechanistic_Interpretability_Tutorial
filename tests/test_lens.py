import pytest
import torch

from mi_tutorial.models import load_model, logit_diff
from mi_tutorial.activations import logit_lens
from mi_tutorial.lens import (lens_logits, token_rank, lens_logit_diff,
                              direct_logit_attribution, head_dla)

TINY = "sshleifer/tiny-gpt2"
AGREE = "The keys to the cabinet"


@pytest.fixture(scope="module")
def mt():
    return load_model(TINY, device=torch.device("cpu"))


@pytest.fixture(scope="module")
def gpt2():
    return load_model("gpt2")


def test_lens_last_row_equals_model_logits(mt):
    m, tok = mt
    L = lens_logits(m, tok, AGREE)
    assert L.shape == (m.config.n_layer + 1, m.config.vocab_size)
    with torch.no_grad():
        ref = m(**tok(AGREE, return_tensors="pt")).logits[0, -1]
    assert torch.allclose(L[-1], ref, atol=1e-4)


def test_logit_lens_strings_match_lens_logits(mt):
    m, tok = mt
    top = lens_logits(m, tok, AGREE).argmax(-1).tolist()
    assert [g[0] for g in logit_lens(m, tok, AGREE)] == [tok.decode([i]) for i in top]


def test_token_rank_top_is_one():
    row = torch.tensor([0.1, 3.0, -1.0, 2.0])
    assert token_rank(row, 1) == 1 and token_rank(row, 3) == 2 and token_rank(row, 2) == 4


def test_lens_logit_diff_last_equals_logit_diff(mt):
    m, tok = mt
    d = lens_logit_diff(m, tok, AGREE, " are", " is")
    assert len(d) == m.config.n_layer + 1
    assert abs(d[-1] - logit_diff(m, tok, AGREE, " are", " is")) < 1e-4


def _check_dla(m, tok):
    df = direct_logit_attribution(m, tok, AGREE, " are", " is")
    n = m.config.n_layer
    assert list(df.index) == ["embed"] + [f"{k}{l}" for l in range(n) for k in ("attn", "mlp")]
    assert abs(df.dla.sum() - df.attrs["total"]) < 1e-3
    assert abs(df.attrs["total"] - logit_diff(m, tok, AGREE, " are", " is")) < 1e-4
    return df


def test_dla_sums_to_logit_diff(mt):
    _check_dla(*mt)


def test_head_dla_sums_to_attention_layer(mt):
    m, tok = mt
    df = direct_logit_attribution(m, tok, AGREE, " are", " is")
    H = head_dla(m, tok, AGREE, " are", " is")
    assert H.shape == (m.config.n_layer, m.config.n_head)
    for l in range(m.config.n_layer):
        assert abs(H.loc[l].sum() + H.attrs["bias"][l] - df.loc[f"attn{l}", "dla"]) < 1e-3


@pytest.mark.slow
def test_dla_sums_to_logit_diff_gpt2(gpt2):
    _check_dla(*gpt2)


@pytest.mark.slow
def test_paris_rank_climbs(gpt2):
    m, tok = gpt2
    L = lens_logits(m, tok, "The Eiffel Tower is located in the city of")
    paris = tok.encode(" Paris")[0]
    assert token_rank(L[11], paris) == 1
    assert token_rank(L[0], paris) > 1000
