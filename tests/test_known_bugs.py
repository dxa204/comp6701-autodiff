"""Bugs found in the engine that are not fixed yet.

Each test is marked xfail(strict=True): it is expected to fail for now, so the
test suite stays green. Once the bug is fixed the test passes, strict mode
turns that into a failure, and the marker should be removed.
"""

import numpy as np
import pytest

from diffautodiff import Tensor


@pytest.mark.xfail(strict=True, reason="backward() doesn't reset intermediate gradients")
def test_backward_twice_on_same_graph_accumulates_correctly():
    # dz/dx = 10, so two backward passes should leave x.grad at 20.
    # Intermediate y keeps its gradient from the first pass and passes it on
    # again, giving 30.
    x = Tensor(1.0)
    z = (x * 5) * 2
    z.backward()
    z.backward()
    assert x.grad == 20.0


@pytest.mark.xfail(strict=True, reason="backward() walks the graph recursively", raises=RecursionError)
def test_backward_through_a_long_chain():
    # Python's default recursion limit is 1000 frames.
    x = Tensor(1.0)
    y = x
    for _ in range(1500):
        y = y * 1.0
    y.backward()
    assert x.grad == 1.0


@pytest.mark.xfail(strict=True, reason="__truediv__ computes other**-1 on integers", raises=ValueError)
def test_divide_by_integer_array():
    x = Tensor([4.0, 6.0])
    (x / np.array([2, 3])).backward()
    np.testing.assert_allclose(x.grad, [1 / 2, 1 / 3])
