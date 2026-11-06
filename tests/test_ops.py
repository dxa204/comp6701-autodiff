"""Every op checked on its own, against finite differences and against JAX.

When an op is added to the library, add its cases here. Cases where the same
code works on Tensors and jax.numpy arrays pass one function to both engines.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.gradcheck import gradcheck, jax_check

rng = np.random.default_rng(0)


def randn(*shape):
    return rng.standard_normal(shape)


def case(name, f, inputs, f_jax=None):
    return pytest.param(f, f_jax or f, inputs, id=name)


MATMUL = [
    case("(3,4)@(4,2)", lambda a, b: a @ b, [randn(3, 4), randn(4, 2)]),
    case("batched (5,3,4)@(4,2)", lambda a, b: a @ b, [randn(5, 3, 4), randn(4, 2)]),
    case("batched both (2,1,3,4)@(5,4,2)", lambda a, b: a @ b, [randn(2, 1, 3, 4), randn(5, 4, 2)]),
    case("array on the left", lambda b: np.ones((2, 3)) @ b, [randn(3, 4)]),
    case("linear layer x@W+b", lambda x, W, b: x @ W + b, [randn(5, 3), randn(3, 2), randn(2)]),
]

REDUCTIONS = [
    case("sum", lambda x: x.sum(), [randn(3, 4)]),
    case("sum axis=-1", lambda x: x.sum(axis=-1), [randn(2, 3, 4)]),
    case("sum axis=(0,2) keepdims", lambda x: x.sum(axis=(0, 2), keepdims=True), [randn(2, 3, 4)]),
    case("mean", lambda x: x.mean(), [randn(3, 4)]),
    case("mean axis=1", lambda x: x.mean(axis=1), [randn(3, 4)]),
    case("mean axis=(0,1) keepdims", lambda x: x.mean(axis=(0, 1), keepdims=True), [randn(2, 3, 4)]),
    case("max", lambda x: x.max(), [randn(3, 4)]),
    case("max axis=0", lambda x: x.max(axis=0), [randn(3, 4)]),
    case("max axis=-1 keepdims", lambda x: x.max(axis=-1, keepdims=True), [randn(2, 3, 4)]),
]

SHAPE_OPS = [
    case("reshape", lambda x: x.reshape(4, 6), [randn(2, 3, 4)]),
    case("reshape -1", lambda x: x.reshape(-1), [randn(2, 3)]),
    case(".T", lambda x: x.T, [randn(3, 4)]),
    case("transpose(0,2,1)", lambda x: x.transpose(0, 2, 1), [randn(2, 3, 4)]),
    case(
        "transpose with negative axis",
        lambda x: x.transpose(-1, 0, 1),
        [randn(2, 3, 4)],
        lambda x: x.transpose(2, 0, 1),
    ),
]

NONLINEARITIES = [
    case("relu", lambda x: x.relu(), [randn(3, 4)], lambda x: jax.nn.relu(x)),
]


COMBINED = [
    case(
        "log-softmax from max, exp, sum, log",
        lambda z: (lambda s: s - s.exp().sum(axis=1, keepdims=True).log())(z - z.max(axis=1, keepdims=True)),
        [randn(4, 3)],
        lambda z: jax.nn.log_softmax(z, axis=1),
    ),
    case(
        "two-layer network with squared loss",
        lambda x, W1, W2: ((x @ W1).exp() @ W2).mean(axis=0) ** 2,
        [randn(6, 3), randn(3, 4) * 0.3, randn(4, 2)],
        lambda x, W1, W2: jnp.mean(jnp.exp(x @ W1) @ W2, axis=0) ** 2,
    ),
]

ALL = NONLINEARITIES + MATMUL + REDUCTIONS + SHAPE_OPS + COMBINED


@pytest.mark.parametrize("f, f_jax, inputs", ALL)
def test_against_finite_differences(f, f_jax, inputs):
    gradcheck(f, inputs)


@pytest.mark.parametrize("f, f_jax, inputs", ALL)
def test_against_jax(f, f_jax, inputs):
    jax_check(f, f_jax, inputs)


def test_max_ties_split_the_gradient_like_jax():
    x = np.array([[3.0, 1.0, 3.0], [2.0, 2.0, 0.0]])
    jax_check(lambda t: t.max(axis=1), lambda t: t.max(axis=1), [x])
