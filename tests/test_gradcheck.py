"""The checkers themselves: they must pass correct gradients and catch wrong ones.

The broken ops below are built by hand from Tensor internals (the parents
argument and _backward), the same way diffautodiff's own ops are built.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from diffautodiff import Tensor
from tests.gradcheck import gradcheck, jax_check

X = np.random.default_rng(1).uniform(0.5, 2.0, (3, 4))


def square_wrong_formula(x):
    """x**2, but backward uses x instead of 2x."""
    out = Tensor(x.data**2, (x,))

    def _backward():
        x.grad += out.grad * x.data

    out._backward = _backward
    return out


def square_ignores_upstream(x):
    """x**2, but backward forgets to multiply by the incoming gradient."""
    out = Tensor(x.data**2, (x,))

    def _backward():
        x.grad += 2 * x.data

    out._backward = _backward
    return out


def square(x):
    return x**2


def test_correct_gradient_passes():
    gradcheck(square, [X])
    jax_check(square, square, [X])


@pytest.mark.parametrize("broken", [square_wrong_formula, square_ignores_upstream])
def test_finite_differences_catch_wrong_gradient(broken):
    with pytest.raises(AssertionError, match="finite differences"):
        gradcheck(broken, [X])


@pytest.mark.parametrize("broken", [square_wrong_formula, square_ignores_upstream])
def test_jax_check_catches_wrong_gradient(broken):
    with pytest.raises(AssertionError, match="gradient of input 0 disagrees with JAX"):
        jax_check(broken, lambda x: x**2, [X])


def test_jax_check_catches_wrong_output():
    with pytest.raises(AssertionError, match="outputs disagree"):
        jax_check(square, lambda x: x**3, [X])


def test_ignored_upstream_gradient_would_pass_with_all_ones_seed():
    # Why the checkers use random weights: seeding backward() with ones,
    # this bug produces exactly the right gradient.
    x = Tensor(X)
    square_ignores_upstream(x).backward()
    np.testing.assert_allclose(x.grad, 2 * X)


def test_scalar_inputs_work():
    gradcheck(lambda a, b: a * b + a**2, [2.0, 3.0])
    jax_check(lambda a, b: a * b + a**2, lambda a, b: a * b + a**2, [2.0, 3.0])


def test_exp_and_log_against_jax():
    jax_check(lambda x: x.exp() + x.log(), lambda x: jnp.exp(x) + jnp.log(x), [X])
