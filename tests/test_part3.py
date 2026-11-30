import numpy as np

from assignment.models import forward, init_params
from assignment.run_part3 import best_threshold, weighted_cross_entropy
from experiments.mnist.loss import cross_entropy

rng = np.random.default_rng(0)
x = rng.random((12, 784))
y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])


def loss_and_grads(loss_fn):
    params = init_params((8,), seed=0)
    loss = loss_fn(params)
    loss.backward()
    return loss.data, [p.grad for p in params]


def assert_same(a, b):
    assert np.allclose(a[0], b[0])
    for ga, gb in zip(a[1], b[1]):
        assert np.allclose(ga, gb)


def test_unit_weights_match_plain_cross_entropy():
    assert_same(loss_and_grads(lambda p: weighted_cross_entropy(forward(p, x), y, np.ones(len(y)))),
                loss_and_grads(lambda p: cross_entropy(forward(p, x), y)))


def test_class_weight_equals_repeating_the_8s():
    k = 5
    repeated = np.concatenate([np.arange(len(y)), np.repeat(np.flatnonzero(y), k - 1)])
    assert_same(loss_and_grads(lambda p: weighted_cross_entropy(forward(p, x), y, np.where(y == 1, k, 1.0))),
                loss_and_grads(lambda p: cross_entropy(forward(p, x[repeated]), y[repeated])))


def test_best_threshold_maximizes_f1():
    for seed in range(20):
        r = np.random.default_rng(seed)
        yy = (r.random(300) < 0.1).astype(int)
        s = np.round(np.clip(r.normal(0.3 + 0.4 * yy, 0.2), 0, 1), 2)  # rounding creates ties

        def f1(t):
            pred = s > t
            return 2 * np.sum(pred & (yy == 1)) / (pred.sum() + yy.sum())

        best = max(f1(t) for t in np.append(np.unique(s), -1.0))
        assert np.isclose(f1(best_threshold(yy, s)), best)
