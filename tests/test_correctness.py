"""The correctness experiments project 6 asks for: repeated use of the same
tensor, shared parameters, and broadcasting.

Every case is checked twice, against finite differences and against JAX.
Cases that only use + - * / ** pass the same function to both engines.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tests.gradcheck import gradcheck, jax_check

rng = np.random.default_rng(0)


def positive(*shape):
    """Values kept away from zero, so division and log are well behaved."""
    return rng.uniform(0.5, 2.0, shape)


def case(name, f, inputs, f_jax=None):
    return pytest.param(f, f_jax or f, inputs, id=name)


REPEATED_USE = [
    case("x*x", lambda x: x * x, [positive(3, 4)]),
    case("x+x", lambda x: x + x, [positive(3, 4)]),
    case("x*x*x", lambda x: x * x * x, [positive(3, 4)]),
    case("x/x", lambda x: x / x, [positive(3, 4)]),
    case(
        # y feeds two branches that join again
        "diamond",
        lambda x: (lambda y: y * y + y)(x.exp()),
        [positive(3, 4)],
        lambda x: (lambda y: y * y + y)(jnp.exp(x)),
    ),
    case(
        "same input on both sides of every op",
        lambda x: (x - x * 2) * (x + 1) / x,
        [positive(3, 4)],
    ),
]

SHARED_PARAMETERS = [
    case("w used in two terms", lambda w, a, b: w * a + w * b, [positive(4), positive(4), positive(4)]),
    case(
        # w used at two depths of the same chain, like a tied weight
        "w at two depths",
        lambda w, x: w * (w * x).exp(),
        [positive(4), positive(4)],
        lambda w, x: w * jnp.exp(w * x),
    ),
    case(
        "shared bias broadcast into two layers",
        lambda b, x, y: (x + b) * (y + b),
        [positive(3), positive(4, 3), positive(4, 3)],
    ),
    case(
        "shared scale through log",
        lambda s, x: (s * x).log() + (s / x).log(),
        [positive(5), positive(5)],
        lambda s, x: jnp.log(s * x) + jnp.log(s / x),
    ),
]

BROADCASTING = [
    case("bias (4,3)+(3,)", lambda x, b: x + b, [positive(4, 3), positive(3)]),
    case("outer (3,1)*(1,4)", lambda c, r: c * r, [positive(3, 1), positive(1, 4)]),
    case("scalar ()*(2,3)", lambda s, x: s * x, [positive(), positive(2, 3)]),
    case("new leading axis (2,1,3)/(4,1)", lambda a, b: a / b, [positive(2, 1, 3), positive(4, 1)]),
    case("(5,1)-(5,)", lambda a, b: a - b, [positive(5, 1), positive(5)]),
    case(
        "broadcast then nonlinearity",
        lambda x, b: (x * b).exp() + (x + b).log(),
        [positive(4, 3), positive(1, 3)],
        lambda x, b: jnp.exp(x * b) + jnp.log(x + b),
    ),
    case("broadcast power", lambda x, b: (x + b) ** 3, [positive(2, 3), positive(3)]),
]


@pytest.mark.parametrize("f, f_jax, inputs", REPEATED_USE + SHARED_PARAMETERS + BROADCASTING)
def test_against_finite_differences(f, f_jax, inputs):
    gradcheck(f, inputs)


@pytest.mark.parametrize("f, f_jax, inputs", REPEATED_USE + SHARED_PARAMETERS + BROADCASTING)
def test_against_jax(f, f_jax, inputs):
    jax_check(f, f_jax, inputs)
