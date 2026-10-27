"""Smoke tests for the engine and elementwise ops, using hand-derived gradients."""

import numpy as np

from diffautodiff import Tensor


def test_add_and_mul():
    a, b = Tensor(2.0), Tensor(3.0)
    (a * b + a).backward()  # d/da = b + 1, d/db = a
    assert a.grad == 4.0
    assert b.grad == 2.0


def test_sub_and_div():
    a, b = Tensor(6.0), Tensor(2.0)
    (a / b - b).backward()  # d/da = 1/b, d/db = -a/b^2 - 1
    assert a.grad == 0.5
    assert b.grad == -2.5


def test_pow_exp_log():
    x = Tensor(2.0)
    (x**3).backward()
    assert x.grad == 12.0  # 3x^2

    x = Tensor(2.0)
    x.exp().backward()
    assert np.isclose(x.grad, np.exp(2.0))

    x = Tensor(2.0)
    x.log().backward()
    assert x.grad == 0.5  # 1/x


def test_scalar_on_the_left():
    x = Tensor(2.0)
    (1 - 8 / x).backward()  # d/dx = 8/x^2
    assert x.grad == 2.0


def test_tensor_used_twice_gets_both_gradients():
    x = Tensor(3.0)
    (x * x).backward()
    assert x.grad == 6.0


def test_gradients_accumulate_until_zero_grad():
    x = Tensor(1.0)
    (x * 5).backward()
    (x * 5).backward()
    assert x.grad == 10.0
    x.zero_grad()
    assert x.grad == 0.0


def test_broadcast_bias_gets_gradient_summed_over_batch():
    x = Tensor(np.zeros((4, 3)))
    b = Tensor([1.0, 2.0, 3.0])
    (x + b).backward()
    assert np.array_equal(b.grad, [4.0, 4.0, 4.0])


def test_broadcast_on_both_sides():
    col = Tensor([[1.0], [2.0], [3.0]])  # (3, 1)
    row = Tensor([[1.0, 10.0, 100.0]])  # (1, 3)
    (col * row).backward()
    assert np.array_equal(col.grad, [[111.0], [111.0], [111.0]])
    assert np.array_equal(row.grad, [[6.0, 6.0, 6.0]])
