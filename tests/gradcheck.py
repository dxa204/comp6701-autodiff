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
"""

import jax
import jax.numpy as jnp
import numpy as np

from diffautodiff import Tensor

jax.config.update("jax_enable_x64", True)  # match diffautodiff's float64


def gradcheck(f, inputs, eps=1e-6, rtol=1e-5, atol=1e-7, seed=0):
    """Compare diffautodiff's gradients with central finite differences."""
    inputs = _as_float64(inputs)
    grads, weights = _our_grads(f, inputs, seed)

    def value(xs):
        return np.sum(f(*[Tensor(x) for x in xs]).data * weights)

    for i, (x, grad) in enumerate(zip(inputs, grads)):
        expected = np.zeros_like(x)
        for idx in np.ndindex(x.shape):
            plus = [a.copy() for a in inputs]
            minus = [a.copy() for a in inputs]
            plus[i][idx] += eps
            minus[i][idx] -= eps
            expected[idx] = (value(plus) - value(minus)) / (2 * eps)
        np.testing.assert_allclose(
            grad, expected, rtol=rtol, atol=atol,
            err_msg=f"gradient of input {i} disagrees with finite differences",
        )


def jax_check(f, f_jax, inputs, rtol=1e-9, atol=1e-12, seed=0):
    """Compare diffautodiff's outputs and gradients with JAX's.

    `f_jax` is the same function written for jax.numpy arrays. Functions that
    only use + - * / ** work for both, so the same function can be passed twice.
    """
    inputs = _as_float64(inputs)
    grads, weights = _our_grads(f, inputs, seed)

    ours = f(*[Tensor(x) for x in inputs]).data
    theirs = np.asarray(f_jax(*inputs))
    np.testing.assert_allclose(ours, theirs, rtol=rtol, atol=atol, err_msg="outputs disagree with JAX")

    def scalar(*xs):
        return jnp.sum(f_jax(*xs) * weights)

    expected = jax.grad(scalar, argnums=tuple(range(len(inputs))))(*inputs)
    for i, (grad, exp) in enumerate(zip(grads, expected)):
        np.testing.assert_allclose(
            grad, np.asarray(exp), rtol=rtol, atol=atol,
            err_msg=f"gradient of input {i} disagrees with JAX",
        )


def _as_float64(inputs):
    return [np.array(x, dtype=np.float64) for x in inputs]


def _our_grads(f, inputs, seed):
    """Run f once, backpropagate sum(f(...) * weights), return grads and weights."""
    tensors = [Tensor(x) for x in inputs]
    out = f(*tensors)
    weights = np.random.default_rng(seed).standard_normal(out.shape)
    (out * weights).backward()
    return [t.grad.copy() for t in tensors], weights
