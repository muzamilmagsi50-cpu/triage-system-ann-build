"""Tests for the hand-written neural network in src/nn.py.

The gradient check is the important one: it compares every gradient that
backpropagation computes against a numerical finite-difference estimate.
"""
import pickle

import numpy as np
import pytest

from src.nn import ANNClassifier, LRSchedule, build_network, cross_entropy, softmax


def _toy_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    score = X[:, 0] + 0.8 * X[:, 1] ** 2 - X[:, 2]
    y = np.digitize(score, np.quantile(score, [1 / 3, 2 / 3]))
    return X, y


def test_softmax_rows_sum_to_one_and_is_stable():
    p = softmax(np.array([[1000.0, 1000.0, 1000.0], [1.0, 2.0, 3.0]]))
    assert np.allclose(p.sum(axis=1), 1)
    assert np.allclose(p[0], 1 / 3)


@pytest.mark.parametrize("activation", ["relu", "leaky_relu", "elu", "tanh"])
def test_backprop_matches_numerical_gradient(activation):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(8, 5))
    y = rng.integers(0, 3, size=8)
    w = rng.uniform(0.5, 2.0, size=8)
    net = build_network(5, 3, (6, 4), activation, batch_norm=True, dropout=0.0, rng=rng)

    def loss_fn():
        return cross_entropy(net.forward(X, training=True), y, w, label_smoothing=0.1)[0]

    _, grad = cross_entropy(net.forward(X, training=True), y, w, label_smoothing=0.1)
    net.backward(grad)
    eps = 1e-6
    for param, analytic, _ in net.params():
        numeric = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            plus = loss_fn()
            param[idx] = old - eps
            minus = loss_fn()
            param[idx] = old
            numeric[idx] = (plus - minus) / (2 * eps)
        assert np.allclose(analytic, numeric, rtol=1e-4, atol=1e-7), type(param)


@pytest.mark.parametrize("optimizer", ["sgd", "rmsprop", "adam", "adamw"])
def test_every_optimiser_learns(optimizer):
    X, y = _toy_data()
    clf = ANNClassifier(hidden_layers=(16,), optimizer=optimizer, momentum=0.9, nesterov=True,
                        learning_rate=0.05 if optimizer == "sgd" else 0.01,
                        max_epochs=150, patience=30, random_state=0)
    clf.fit(X, y)
    assert clf.history_["train_loss"][-1] < clf.history_["train_loss"][0]
    assert (clf.predict(X) == y).mean() > 0.75


def test_early_stopping_restores_best_epoch():
    X, y = _toy_data()
    clf = ANNClassifier(hidden_layers=(64, 64), optimizer="adam", learning_rate=0.01,
                        max_epochs=300, patience=5, random_state=0).fit(X, y)
    assert clf.n_epochs_ < 300
    assert clf.best_epoch_ == int(np.argmin(clf.history_["val_loss"])) + 1


@pytest.mark.parametrize("kind", ["constant", "step", "cosine", "plateau"])
def test_lr_schedules_never_increase(kind):
    s = LRSchedule(kind, 0.1, max_epochs=50, step_size=10, patience=2)
    rates = [s.update(e, val_loss=1.0) for e in range(1, 51)]
    assert all(b <= a + 1e-12 for a, b in zip(rates, rates[1:]))
    assert rates[-1] <= 0.1


def test_dropout_is_off_at_inference_and_predictions_are_deterministic():
    X, y = _toy_data()
    clf = ANNClassifier(hidden_layers=(16,), dropout=0.5, max_epochs=20, random_state=0).fit(X, y)
    assert np.array_equal(clf.predict_proba(X), clf.predict_proba(X))


def test_batchnorm_uses_running_stats_for_single_rows():
    X, y = _toy_data()
    clf = ANNClassifier(hidden_layers=(8,), batch_norm=True, max_epochs=20, random_state=0).fit(X, y)
    one = clf.predict_proba(X[:1])
    assert np.allclose(one, clf.predict_proba(X)[:1])


def test_model_pickles_and_keeps_its_predictions():
    X, y = _toy_data()
    clf = ANNClassifier(hidden_layers=(8,), max_epochs=20, random_state=0).fit(X, y)
    copy = pickle.loads(pickle.dumps(clf))
    assert np.allclose(copy.predict_proba(X), clf.predict_proba(X))


def test_architecture_report():
    X, y = _toy_data()
    arch = ANNClassifier(hidden_layers=(8, 4), batch_norm=True, dropout=0.1,
                         max_epochs=5, random_state=0).fit(X, y).architecture()
    assert arch["layers"][0] == "Input(4)" and arch["layers"][-1] == "Softmax(3)"
    # 4*8+8 + 8+8 (BN) + 8*4+4 + 4+4 (BN) + 4*3+3
    assert arch["parameters"] == 40 + 16 + 36 + 8 + 15
