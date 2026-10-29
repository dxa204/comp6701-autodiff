"""diffautodiff on softmax regression: 3-class cross-entropy on 2D points.

The gradients of the loss are checked three ways (hand-derived formula,
finite differences, JAX), then training is checked to classify the points.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffautodiff import Tensor

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(0)
CENTERS = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])
X = np.concatenate([c + rng.normal(0, 1.0, (50, 2)) for c in CENTERS])
LABELS = np.repeat(np.arange(3), 50)
Y = np.eye(3)[LABELS]  # one-hot

W0 = rng.normal(0, 0.5, (2, 3))
B0 = rng.normal(0, 0.5, 3)


def loss_value(W, b):
    logits = X @ W + b
    logits = logits - logits.max(axis=1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return -np.mean(np.sum(log_probs * Y, axis=1))


def diffautodiff_grads(W, b):
    W, b = Tensor(W), Tensor(b)
    logits = X @ W + b
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
    (-(log_probs * Y).sum(axis=1).mean()).backward()
    return W.grad, b.grad


def test_gradients_match_hand_derived_formula():
    logits = X @ W0 + B0
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    dlogits = (probs - Y) / len(X)
    dW, db = diffautodiff_grads(W0, B0)
    np.testing.assert_allclose(dW, X.T @ dlogits, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(db, dlogits.sum(axis=0), rtol=1e-12, atol=1e-14)


def test_gradients_match_finite_differences():
    h = 1e-6
    dW, db = diffautodiff_grads(W0, B0)
    for index in np.ndindex(W0.shape):
        step = np.zeros_like(W0)
        step[index] = h
        expected = (loss_value(W0 + step, B0) - loss_value(W0 - step, B0)) / (2 * h)
        assert dW[index] == pytest.approx(expected, rel=1e-6, abs=1e-9)
    for i in range(len(B0)):
        step = np.zeros_like(B0)
        step[i] = h
        expected = (loss_value(W0, B0 + step) - loss_value(W0, B0 - step)) / (2 * h)
        assert db[i] == pytest.approx(expected, rel=1e-6, abs=1e-9)


def test_gradients_match_jax():
    loss_fn = lambda W, b: -jnp.mean(jnp.sum(jax.nn.log_softmax(X @ W + b, axis=1) * Y, axis=1))
    expected_dW, expected_db = jax.grad(loss_fn, argnums=(0, 1))(W0, B0)
    dW, db = diffautodiff_grads(W0, B0)
    np.testing.assert_allclose(dW, expected_dW, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(db, expected_db, rtol=1e-12, atol=1e-14)


def test_gradient_descent_learns_to_classify():
    W, b = np.zeros((2, 3)), np.zeros(3)
    for _ in range(100):
        dW, db = diffautodiff_grads(W, b)
        W, b = W - 0.5 * dW, b - 0.5 * db
    accuracy = np.mean(np.argmax(X @ W + b, axis=1) == LABELS)
    assert accuracy > 0.85  # clusters overlap, so 100% is not reachable
