import pytest
import torch

from mi_tutorial.models import load_model, single_token_id, next_token_table, logit_diff

TINY = "sshleifer/tiny-gpt2"


def test_load_tiny_eval_and_pad():
    m, tok = load_model(TINY, device=torch.device("cpu"))
    assert not m.training and tok.pad_token is not None and tok.padding_side == "right"


def test_single_token_id_rejects_multi_token():
    _, tok = load_model(TINY)
    assert isinstance(single_token_id(tok, " Paris"), int)
    with pytest.raises(ValueError, match="Eiffel"):
        single_token_id(tok, " Eiffel")


def test_next_token_table_probs_sum_le_1_and_sorted():
    m, tok = load_model(TINY)
    df = next_token_table(m, tok, "The cat sat on the", k=5)
    assert list(df.columns) == ["token", "logit", "prob"] and len(df) == 5
    assert df["prob"].is_monotonic_decreasing and df["prob"].sum() <= 1.0


def test_logit_diff_antisymmetric():
    m, tok = load_model(TINY)
    t = "The Eiffel Tower is in the city of"
    assert logit_diff(m, tok, t, " Paris", " Rome") == pytest.approx(-logit_diff(m, tok, t, " Rome", " Paris"))


@pytest.mark.slow
def test_gpt2_prefers_paris():
    m, tok = load_model("gpt2")
    assert logit_diff(m, tok, "The Eiffel Tower is in the city of", " Paris", " Rome") > 0
