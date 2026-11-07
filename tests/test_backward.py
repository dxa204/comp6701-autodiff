"""Regression tests for bugs found in the engine, now fixed.

1. Calling backward() twice on the same graph double-counted, because
   intermediate tensors kept their gradient from the first pass.
2. backward() sorted the graph recursively, so a chain longer than Python's
   recursion limit (1000 frames) raised RecursionError.
3. Dividing by an integer NumPy array raised ValueError, because
   __truediv__ computed other**-1 on integers.
"""

import numpy as np

from diffautodiff import Tensor


def test_backward_twice_on_same_graph_accumulates_correctly():
    # dz/dx = 10, so two backward passes should leave x.grad at 20, not 30.
    x = Tensor(1.0)
    z = (x * 5) * 2
    z.backward()
    z.backward()
    assert x.grad == 20.0


def test_second_loss_through_shared_intermediate():
    # Two losses share h. The second backward() must not reuse h's gradient
    # from the first: x.grad = d(loss1)/dx + d(loss2)/dx = 6 + 2.
    x = Tensor(1.0)
    h = x * 2
    (h * 3).backward()
    (h * 1).backward()
    assert x.grad == 8.0


def test_zero_grad_between_passes_gives_a_fresh_gradient():
    x = Tensor(1.0)
    z = (x * 5) * 2
    z.backward()
    x.zero_grad()
    z.backward()
    assert x.grad == 10.0


def test_backward_through_a_long_chain():
    x = Tensor(1.0)
    y = x
    for _ in range(10_000):
        y = y * 1.0
    y.backward()
    assert x.grad == 1.0


def test_backward_through_a_wide_and_deep_graph():
    # Each step uses the previous tensor twice, so the order must still put
    # every tensor after both of its parents: y = 2^n * x.
    x = Tensor(1.0)
    y = x
    for _ in range(2000):
        y = (y + y) * 0.5
    y.backward()
    assert x.grad == 1.0


def test_divide_by_integer_array():
    x = Tensor([4.0, 6.0])
    (x / np.array([2, 3])).sum().backward()
    np.testing.assert_allclose(x.grad, [1 / 2, 1 / 3])


def test_divide_by_integer_scalar():
    x = Tensor([4.0, 6.0])
    (x / 2).sum().backward()
    np.testing.assert_allclose(x.grad, [1 / 2, 1 / 2])


def test_integer_array_divided_by_tensor():
    x = Tensor([2.0, 4.0])
    (np.array([1, 2]) / x).sum().backward()
    np.testing.assert_allclose(x.grad, [-1 / 4, -2 / 16])
