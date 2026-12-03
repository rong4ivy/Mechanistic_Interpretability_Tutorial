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


def control_labels(words: list[str], n_classes: int = 2, seed: int = 0, within=None) -> np.ndarray:
    """A control task: one random but fixed label per word **type**.

    The same word always gets the same label, so only memorising words can solve the task
    (Hewitt & Liang, 2019).

    ``within``: the real label of each item. If given, the control labels are balanced inside each
    real class (half the singular words get each control label, and half the plural words), so
    that the control labels carry no information about the real label. Without it, a random draw
    can correlate with the real label, and a probe that reads only the real property would score
    above chance on the control task.
    """
    rng = np.random.default_rng(seed)
    types = sorted(set(words))
    if within is None:
        lab = dict(zip(types, rng.permutation(np.arange(len(types)) % n_classes)))
        return np.array([lab[w] for w in words])
    real = {}
    for w, y in zip(words, within):
        if real.setdefault(w, y) != y:
            raise ValueError(f"word {w!r} has more than one real label")
    lab = {}
    for cls in sorted(set(real.values())):
        group = [w for w in types if real[w] == cls]
        lab.update(zip(group, rng.permutation(np.arange(len(group)) % n_classes)))
    return np.array([lab[w] for w in words])


def selectivity(real_acc: float, control_acc: float) -> float:
    """Accuracy on the real task minus accuracy on the control task."""
    return real_acc - control_acc
