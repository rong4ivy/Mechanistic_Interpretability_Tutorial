"""Linear concept erasure (LEACE; Belrose et al., 2023) for a binary concept."""

from __future__ import annotations

import numpy as np
import torch


def fit_leace(X, z, tol: float = 1e-6):
    """Fit the least-squares concept eraser for binary labels ``z`` on vectors ``X`` ``[n, d]``.

    Returns ``erase(x)``, which maps vectors (numpy or torch, ``[..., d]``) so that no linear
    classifier can separate the two classes better than a constant (their means become equal),
    while moving the vectors as little as possible in the whitened sense:

        x' = x − W⁺ P W (x − μ),  W = Σ^{-1/2},  P = projection onto W·Cov(x, z).

    For two classes the change is rank one.
    """
    X = np.asarray(X, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    mu = X.mean(0)
    Xc = X - mu
    cov = Xc.T @ Xc / len(X)
    cross = Xc.T @ (z - z.mean()) / len(X)                 # Cov(x, z): [d]
    lam, V = np.linalg.eigh(cov)
    keep = lam > tol * lam.max()
    W = (V[:, keep] / np.sqrt(lam[keep])) @ V[:, keep].T          # Σ^{-1/2} on the data's span
    W_pinv = (V[:, keep] * np.sqrt(lam[keep])) @ V[:, keep].T     # Σ^{1/2}
    u = W @ cross
    u = u / np.linalg.norm(u)
    M = W_pinv @ np.outer(u, u) @ W                                # rank one

    def erase(x):
        if torch.is_tensor(x):
            Mt = torch.as_tensor(M, dtype=x.dtype, device=x.device)
            mt = torch.as_tensor(mu, dtype=x.dtype, device=x.device)
            return x - (x - mt) @ Mt.T
        x = np.asarray(x, dtype=np.float64)
        return x - (x - mu) @ M.T

    erase.matrix, erase.mean = M, mu
    return erase
