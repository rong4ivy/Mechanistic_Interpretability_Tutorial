import numpy as np

from mi_tutorial.probes import (control_labels, mass_mean_direction, pair_order_accuracy,
                                probe_accuracy, selectivity)
from mi_tutorial.stats import bootstrap_ci

rng = np.random.default_rng(0)


def test_mass_mean_direction_separates_shifted_clusters():
    X_neg = rng.normal(size=(50, 10))
    X_pos = rng.normal(size=(50, 10)) + 5 * np.eye(10)[0]
    v = mass_mean_direction(X_pos, X_neg)
    assert abs(np.linalg.norm(v) - 1) < 1e-6 and v[0] > 0.9


def test_pair_order_accuracy_perfect_and_chance():
    v = np.eye(3)[0]
    pos, neg = np.array([[1, 0, 0], [2, 5, 0]]), np.array([[0, 9, 9], [1, 0, 0]])
    assert pair_order_accuracy(v, pos, neg) == 1.0
    assert pair_order_accuracy(-v, pos, neg) == 0.0


def test_probe_accuracy_centering_uses_train_only():
    # train classes at x0 = -1 and +1; the test set holds only positives at x0 = +1.
    # Centring with the TEST mean would move them to 0 and break the predictions.
    X_train = np.array([[-1.0, 0.0]] * 20 + [[1.0, 0.0]] * 20) + rng.normal(scale=0.05, size=(40, 2))
    y_train = np.array([0] * 20 + [1] * 20)
    X_test = np.array([[1.0, 0.0]] * 10) + rng.normal(scale=0.05, size=(10, 2))
    assert probe_accuracy(X_train, y_train, X_test, np.ones(10, int)) == 1.0


def test_control_labels_fixed_per_word_type():
    words = ["a", "b", "a", "c", "b"]
    y = control_labels(words, seed=3)
    assert y[0] == y[2] and y[1] == y[4]
    assert (control_labels(words, seed=3) == y).all()
    assert set(np.unique(control_labels([str(i) for i in range(50)], seed=0))) == {0, 1}


def test_mlp_memorises_random_labels_more_than_logistic():
    X = rng.normal(size=(40, 768))
    y = rng.permutation([0] * 20 + [1] * 20)
    mlp = probe_accuracy(X, y, X, y, kind="mlp")
    log = probe_accuracy(X, y, X, y, kind="logistic")
    assert mlp >= log and mlp == 1.0


def test_selectivity():
    assert selectivity(0.9, 0.6) == 0.9 - 0.6


def test_bootstrap_ci_contains_mean_and_is_ordered():
    x = rng.normal(loc=2, size=200)
    lo, hi = bootstrap_ci(x)
    assert lo < x.mean() < hi and hi - lo < 1


def test_control_labels_balanced_within_real_class_are_uncorrelated():
    words = [f"w{i}" for i in range(32)]
    real = {w: i % 2 for i, w in enumerate(words)}
    items = words * 3
    y_ctrl = control_labels(items, seed=0, within=[real[w] for w in items])
    y_real = np.array([real[w] for w in items])
    assert np.mean(y_ctrl == y_real) == 0.5                      # a number-only probe gets chance
    assert len({(w, c) for w, c in zip(items, y_ctrl)}) == 32    # still fixed per word type
