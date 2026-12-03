import numpy as np
import pytest
import torch

from mi_tutorial.models import load_model
from mi_tutorial.interventions import (ablate_heads, add_direction, attribution_patching, edit_layer, head_patching, mean_logit_diff,
                                       edit_module, head_means, patch_recovery, project_out)
from mi_tutorial.erasure import fit_leace

TINY = "sshleifer/tiny-gpt2"
CLEAN, CORRUPT = "The keys to the cabinet", "The key to the cabinet"


@pytest.fixture(scope="module")
def mt():
    return load_model(TINY, device=torch.device("cpu"))


def _logits(m, tok, text=CLEAN):
    with torch.no_grad():
        return m(**tok(text, return_tensors="pt")).logits[0, -1]


def test_edit_layer_identity_leaves_logits_unchanged(mt):
    m, tok = mt
    ref = _logits(m, tok)
    with edit_layer(m, 1, lambda h: h):
        assert torch.allclose(_logits(m, tok), ref, atol=1e-6)


def test_edit_layer_changes_output_and_restores(mt):
    m, tok = mt
    ref = _logits(m, tok)
    # not a constant: LayerNorm would remove a constant added to every number
    with edit_layer(m, 1, lambda h: h + torch.arange(h.shape[-1], dtype=h.dtype) * 10):
        assert not torch.allclose(_logits(m, tok), ref, atol=1e-3)
    assert torch.allclose(_logits(m, tok), ref, atol=1e-6)


def test_edit_layer_removes_hook_after_exception(mt):
    m, tok = mt
    block = m.transformer.h[0]
    before = len(block._forward_hooks)
    with pytest.raises(RuntimeError):
        with edit_layer(m, 1, lambda h: h):
            raise RuntimeError("boom")
    assert len(block._forward_hooks) == before


def test_edit_module_on_mlp_returns_tensor(mt):
    m, tok = mt
    ref = _logits(m, tok)
    with edit_module(m.transformer.h[0].mlp, lambda h: h * 0):
        out = _logits(m, tok)
    assert out.shape == ref.shape and not torch.allclose(out, ref, atol=1e-6)


def test_edit_layer_rejects_layer_zero_and_too_large(mt):
    m, _ = mt
    for bad in [0, m.config.n_layer + 1]:
        with pytest.raises(ValueError, match="h\\[layer - 1\\]"):
            with edit_layer(m, bad, lambda h: h):
                pass


def test_add_direction_and_project_out():
    h = torch.randn(1, 4, 6)
    v = torch.randn(6)
    vh = v / v.norm()
    assert (project_out(v)(h.clone()) @ vh).abs().max() < 1e-5
    pushed = add_direction(v, alpha=0.5, scale=2.0, positions=[-1])(h.clone())
    assert torch.allclose(pushed[0, -1] - h[0, -1], vh * 1.0, atol=1e-6)
    assert torch.allclose(pushed[0, :-1], h[0, :-1])


def test_patch_recovery_full_patch_is_one(mt):
    m, tok = mt
    n = m.config.n_layer
    r = patch_recovery(m, tok, CLEAN, CORRUPT, layer=n, position=slice(None), a=" are", b=" is")
    assert abs(r - 1) < 1e-3
    r0 = patch_recovery(m, tok, CLEAN, CORRUPT, layer=n, position=slice(None), a=" are", b=" is", mode="noise")
    assert abs(r0 - 1) < 1e-3


def test_patch_recovery_rejects_misaligned_texts(mt):
    m, tok = mt
    with pytest.raises(ValueError) as e:
        patch_recovery(m, tok, "The cat", "The elephantine cat", layer=1, position=-1, a=" are", b=" is")
    assert "The cat" in str(e.value) and "The elephantine cat" in str(e.value)


def test_ablate_heads_zero_changes_output_and_cleans_up(mt):
    m, tok = mt
    ref = _logits(m, tok)
    proj = m.transformer.h[0].attn.c_proj
    before = len(proj._forward_pre_hooks)
    with ablate_heads(m, [(0, 0), (0, 1)], how="zero"):
        assert not torch.allclose(_logits(m, tok), ref, atol=1e-7)
    assert len(proj._forward_pre_hooks) == before
    assert torch.allclose(_logits(m, tok), ref, atol=1e-6)
    means = head_means(m, tok, [CLEAN, CORRUPT])
    with ablate_heads(m, [(1, 0)], how="mean", means=means):
        _logits(m, tok)
    with pytest.raises(ValueError):
        with ablate_heads(m, [(1, 0)], how="mean"):
            pass


def test_attribution_patching_zero_for_identical_texts(mt):
    m, tok = mt
    est = attribution_patching(m, tok, CLEAN, CLEAN, " are", " is")
    assert est.shape == (m.config.n_layer, len(tok(CLEAN).input_ids))
    assert np.abs(est).max() < 1e-6


def test_leace_equalises_class_means():
    rng = np.random.default_rng(0)
    z = np.array([0] * 100 + [1] * 100)
    X = rng.normal(size=(200, 8)) + np.outer(z, rng.normal(size=8) * 3)
    erase = fit_leace(X, z)
    Xe = erase(X)
    assert np.abs(Xe[z == 1].mean(0) - Xe[z == 0].mean(0)).max() < 1e-4
    assert np.linalg.matrix_rank(X - Xe, tol=1e-6) <= 1
    from sklearn.linear_model import LogisticRegression
    # LEACE's guarantee is about the data it was fitted on: no linear classifier beats chance there
    # (cross-validated scores fall *below* chance, a known artefact of erasing on all data)
    before = LogisticRegression(max_iter=2000).fit(X, z).score(X, z)
    after = LogisticRegression(max_iter=2000).fit(Xe, z).score(Xe, z)
    assert before > 0.9 and after < 0.65
    assert torch.is_tensor(erase(torch.tensor(X, dtype=torch.float32)))


def test_mean_logit_diff_matches_single_texts(mt):
    from mi_tutorial.models import logit_diff
    m, tok = mt
    texts = ["The keys to the cabinet", "The key near the old table"]          # different lengths
    a, b = [" are", " is"], [" is", " are"]
    want = np.mean([logit_diff(m, tok, t, x, y) for t, x, y in zip(texts, a, b)])
    assert abs(mean_logit_diff(m, tok, texts, a, b) - want) < 1e-4


def test_head_patching_shape_and_alignment(mt):
    m, tok = mt
    cfg = m.config
    R = head_patching(m, tok, [CLEAN], [CORRUPT], [" are"], [" is"])
    assert R.shape == (cfg.n_layer, cfg.n_head) and np.isfinite(R).all()
    with pytest.raises(ValueError):
        head_patching(m, tok, [CLEAN], ["The key to the old cabinet"], [" are"], [" is"])


def test_ablate_heads_rejects_invalid_head_and_leaves_no_hook(mt):
    m, tok = mt
    before = _logits(m, tok)
    for bad in [[(0, 0), (m.config.n_layer, 0)], [(0, m.config.n_head)], [(-1, 0)]]:
        with pytest.raises(ValueError):
            with ablate_heads(m, bad, "zero"):
                pass
    assert torch.allclose(_logits(m, tok), before)
    assert all(not b.attn.c_proj._forward_pre_hooks for b in m.transformer.h)


def test_batched_helpers_check_list_lengths(mt):
    m, tok = mt
    with pytest.raises(ValueError):
        mean_logit_diff(m, tok, [CLEAN, CORRUPT], [" are"], [" is"])
    with pytest.raises(ValueError):
        head_patching(m, tok, [CLEAN, CLEAN], [CORRUPT], [" are", " are"], [" is", " is"])
