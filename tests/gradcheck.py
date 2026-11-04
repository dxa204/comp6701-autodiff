"""Check diffautodiff's gradients against finite differences and against JAX.

Both checkers take a function `f` that maps Tensors to a Tensor of any shape,
and a list of NumPy inputs. They raise AssertionError if diffautodiff's
gradients disagree with the reference.

Usage:
    gradcheck(lambda x, y: x * y + x, [x, y])
    jax_check(lambda x: x.exp(), lambda x: jnp.exp(x), [x])

Instead of differentiating sum(f(...)), both checkers differentiate
sum(f(...) * weights) for random `weights`. Seeding backward() with all ones
would hide an op whose backward forgets to multiply by the incoming gradient.

our_grads, finite_difference_grads and jax_grads return the raw gradients, for
experiments that measure how far apart they are.
"""

import jax
import jax.numpy as jnp
import numpy as np

from diffautodiff import Tensor

jax.config.update("jax_enable_x64", True)  # match diffautodiff's float64


def gradcheck(f, inputs, eps=1e-6, rtol=1e-5, atol=1e-7, seed=0):
    """Compare diffautodiff's gradients with central finite differences."""
    inputs = as_float64(inputs)
    grads, weights = our_grads(f, inputs, seed)
    expected = finite_difference_grads(f, inputs, weights, eps)
    for i, (grad, exp) in enumerate(zip(grads, expected)):
        np.testing.assert_allclose(
            grad, exp, rtol=rtol, atol=atol,
            err_msg=f"gradient of input {i} disagrees with finite differences",
        )


def jax_check(f, f_jax, inputs, rtol=1e-9, atol=1e-12, seed=0):
    """Compare diffautodiff's outputs and gradients with JAX's.

    `f_jax` is the same function written for jax.numpy arrays. Functions that
    only use + - * / ** work for both, so the same function can be passed twice.
    """
    inputs = as_float64(inputs)
    grads, weights = our_grads(f, inputs, seed)

    ours = f(*[Tensor(x) for x in inputs]).data
    theirs = np.asarray(f_jax(*inputs))
    np.testing.assert_allclose(ours, theirs, rtol=rtol, atol=atol, err_msg="outputs disagree with JAX")

    for i, (grad, exp) in enumerate(zip(grads, jax_grads(f_jax, inputs, weights))):
        np.testing.assert_allclose(
            grad, exp, rtol=rtol, atol=atol,
            err_msg=f"gradient of input {i} disagrees with JAX",
        )


def as_float64(inputs):
    return [np.array(x, dtype=np.float64) for x in inputs]


def our_grads(f, inputs, seed=0):
    """Run f once, backpropagate sum(f(...) * weights), return grads and weights."""
    tensors = [Tensor(x) for x in inputs]
    out = f(*tensors)
    weights = np.random.default_rng(seed).standard_normal(out.shape)
    (out * weights).backward()
    return [t.grad.copy() for t in tensors], weights


def finite_difference_grads(f, inputs, weights, eps):
    """Central differences of sum(f(...) * weights), one input element at a time."""

    def value(xs):
        return np.sum(f(*[Tensor(x) for x in xs]).data * weights)

    grads = []
    for i, x in enumerate(inputs):
        grad = np.zeros_like(x)
        for idx in np.ndindex(x.shape):
            plus = [a.copy() for a in inputs]
            minus = [a.copy() for a in inputs]
            plus[i][idx] += eps
            minus[i][idx] -= eps
            grad[idx] = (value(plus) - value(minus)) / (2 * eps)
        grads.append(grad)
    return grads


def jax_grads(f_jax, inputs, weights):
    """JAX's gradients of sum(f_jax(...) * weights)."""

    def scalar(*xs):
        return jnp.sum(f_jax(*xs) * weights)

    grads = jax.grad(scalar, argnums=tuple(range(len(inputs))))(*inputs)
    return [np.asarray(g) for g in grads]
