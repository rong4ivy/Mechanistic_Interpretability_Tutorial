"""Representational similarity analysis (RSA) with a Mantel permutation test."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr


def rdm(X, metric: str = "cosine") -> np.ndarray:
    """Representational dissimilarity matrix: distance between every pair of rows of ``X``."""
    if metric not in ("cosine", "euclidean"):
        raise ValueError(f"metric must be 'cosine' or 'euclidean', not {metric!r}")
    return squareform(pdist(np.asarray(X, dtype=float), metric=metric))


def _upper(D: np.ndarray) -> np.ndarray:
    return D[np.triu_indices(D.shape[0], k=1)]


def rsa_score(rdm_a, rdm_b) -> float:
    """Spearman correlation between the upper triangles of two distance matrices."""
    return float(spearmanr(_upper(np.asarray(rdm_a)), _upper(np.asarray(rdm_b)))[0])


def _permute(D: np.ndarray, idx) -> np.ndarray:
    """Relabel the items: rows and columns are permuted together."""
    return D[np.ix_(idx, idx)]


def mantel_test(rdm_a, rdm_b, n_perm: int = 5000, seed: int = 0) -> tuple[float, float]:
    """RSA score and its one-sided permutation p-value (Mantel test).

    The item labels of ``rdm_b`` are shuffled ``n_perm`` times. The pairs of a distance matrix
    are not independent, so an ordinary correlation p-value would be too small.
    p = (number of shuffles with a score ≥ the observed one + 1) / (n_perm + 1).
    If the score is undefined (NaN, e.g. a constant matrix), p is NaN too.
    """
    A, B = np.asarray(rdm_a, dtype=float), np.asarray(rdm_b, dtype=float)
    r = rsa_score(A, B)
    if np.isnan(r):
        return r, float("nan")            # e.g. a constant distance matrix: no test possible
    rng = np.random.default_rng(seed)
    a = _upper(A)
    count = 0
    for _ in range(n_perm):
        rp = spearmanr(a, _upper(_permute(B, rng.permutation(B.shape[0]))))[0]
        count += rp >= r - 1e-12
    return r, (count + 1) / (n_perm + 1)
