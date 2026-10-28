"""diffautodiff on the toy problem: fit y = w*x + b by gradient descent.

The gradients of the loss are checked three ways (hand-derived formula,
finite differences, JAX), then training is checked to recover the true line.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffautodiff import Tensor

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, 50)
Y = 3.0 * X + 2.0 + rng.normal(0, 0.3, 50)


def loss_value(w, b):
    return np.mean((w * X + b - Y) ** 2)


def diffautodiff_grads(w, b):
    w, b = Tensor(w), Tensor(b)
    ((w * X + b - Y) ** 2 * (1 / len(X))).backward()
    return w.grad.item(), b.grad.item()


@pytest.mark.parametrize("w, b", [(0.0, 0.0), (1.5, -0.5), (3.0, 2.0)])
def test_gradients_match_hand_derived_formula(w, b):
    residual = w * X + b - Y
    expected = (np.mean(2 * residual * X), np.mean(2 * residual))
    np.testing.assert_allclose(diffautodiff_grads(w, b), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("w, b", [(0.0, 0.0), (1.5, -0.5)])
def test_gradients_match_finite_differences(w, b):
    h = 1e-6
    expected = (
        (loss_value(w + h, b) - loss_value(w - h, b)) / (2 * h),
        (loss_value(w, b + h) - loss_value(w, b - h)) / (2 * h),
    )
    np.testing.assert_allclose(diffautodiff_grads(w, b), expected, rtol=1e-6)


@pytest.mark.parametrize("w, b", [(0.0, 0.0), (1.5, -0.5)])
def test_gradients_match_jax(w, b):
    loss_fn = lambda w, b: jnp.mean((w * X + b - Y) ** 2)
    expected = [float(g) for g in jax.grad(loss_fn, argnums=(0, 1))(w, b)]
    np.testing.assert_allclose(diffautodiff_grads(w, b), expected, rtol=1e-12, atol=1e-12)


def test_gradient_descent_recovers_the_line():
    w, b = 0.0, 0.0
    for _ in range(200):
        dw, db = diffautodiff_grads(w, b)
        w, b = w - 0.1 * dw, b - 0.1 * db
    # Least squares is the best any method can do on noisy data.
    best_w, best_b = np.polyfit(X, Y, 1)
    assert w == pytest.approx(best_w, abs=1e-3)
    assert b == pytest.approx(best_b, abs=1e-3)
