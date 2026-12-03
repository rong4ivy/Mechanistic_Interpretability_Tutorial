"""Reading information from activations with probes.

Arrays are numpy ``[n_items, d]``. Everything that is fitted (means, probe weights) is fitted on
the training items only.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def mass_mean_direction(X_pos, X_neg, unit: bool = True) -> np.ndarray:
    """Difference of the two group means (the mass-mean probe direction)."""
    v = np.asarray(X_pos, dtype=float).mean(0) - np.asarray(X_neg, dtype=float).mean(0)
    return v / np.linalg.norm(v) if unit else v


def pair_order_accuracy(direction, X_pos, X_neg) -> float:
    """Share of matched pairs (row i of each) where the positive item lies further along ``direction``."""
    d = np.asarray(direction, dtype=float)
    return float(np.mean(np.asarray(X_pos) @ d > np.asarray(X_neg) @ d))


def _make_probe(kind: str, seed: int):
    if kind == "logistic":
        return LogisticRegression(max_iter=3000)
    if kind == "mlp":
        return MLPClassifier(hidden_layer_sizes=(256,), max_iter=3000, random_state=seed)
    raise ValueError(f"kind must be 'logistic' or 'mlp', not {kind!r}")


def probe_accuracy(X_train, y_train, X_test, y_test, kind: str = "logistic", seed: int = 0,
                   center: bool = True, probe=None) -> float:
    """Fit a probe on the training items and return its accuracy on the test items.

    With ``center=True`` both sets are centred with the **training** mean. Pass ``probe`` to use
    any scikit-learn classifier instead of the two built-in kinds.
    """
    X_train, X_test = np.asarray(X_train, dtype=float), np.asarray(X_test, dtype=float)
    if center:
        mu = X_train.mean(0)
        X_train, X_test = X_train - mu, X_test - mu
    clf = probe if probe is not None else _make_probe(kind, seed)
    clf.fit(X_train, y_train)
    return float(clf.score(X_test, y_test))


def control_labels(words: list[str], n_classes: int = 2, seed: int = 0) -> np.ndarray:
    """A control task: one random but fixed label per word **type**.

    The same word always gets the same label, so only memorising words can solve the task
    (Hewitt & Liang, 2019).
    """
    rng = np.random.default_rng(seed)
    types = sorted(set(words))
    lab = dict(zip(types, rng.permutation(np.arange(len(types)) % n_classes)))
    return np.array([lab[w] for w in words])


def selectivity(real_acc: float, control_acc: float) -> float:
    """Accuracy on the real task minus accuracy on the control task."""
    return real_acc - control_acc
