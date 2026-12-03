import numpy as np

from mi_tutorial.rsa import _permute, mantel_test, rdm, rsa_score

rng = np.random.default_rng(0)
X = rng.normal(size=(11, 20))


def test_rdm_symmetric_zero_diagonal():
    for metric in ["cosine", "euclidean"]:
        D = rdm(X, metric)
        assert D.shape == (11, 11) and np.allclose(D, D.T) and np.allclose(np.diag(D), 0)


def test_rsa_identical_is_one():
    assert abs(rsa_score(rdm(X), rdm(X)) - 1) < 1e-9


def test_mantel_identical_small_p():
    r, p = mantel_test(rdm(X), rdm(X), n_perm=2000)
    assert abs(r - 1) < 1e-9 and p <= 2 / 2001


def test_mantel_unrelated_not_significant():
    r, p = mantel_test(rdm(X), rdm(rng.normal(size=(11, 20))), n_perm=2000, seed=0)
    assert p > 0.05


def test_mantel_permutes_rows_and_columns_together():
    D = rdm(X)
    P = _permute(D, rng.permutation(11))
    assert np.allclose(P, P.T) and np.allclose(np.diag(P), 0)
    assert np.allclose(np.sort(P[np.triu_indices(11, 1)]), np.sort(D[np.triu_indices(11, 1)]))


def test_mantel_test_nan_score_gives_nan_p():
    import numpy as np
    from mi_tutorial.rsa import mantel_test
    const = np.ones((5, 5)) - np.eye(5)
    r, p = mantel_test(const, np.random.default_rng(0).random((5, 5)), n_perm=99)
    assert np.isnan(r) and np.isnan(p)
