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


# ---- step 2: matmul, reductions, shape ops ----


def test_numpy_array_on_the_left():
    x = Tensor([1.0, 2.0])
    out = np.array([10.0, 20.0]) - x * 3
    assert isinstance(out, Tensor)
    out.sum().backward()
    assert np.array_equal(x.grad, [-3.0, -3.0])


def test_matmul():
    a = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  # (3, 2)
    b = Tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])  # (2, 3)
    (a @ b).sum().backward()
    # With G all ones: dA = G @ B^T, dB = A^T @ G
    assert np.array_equal(a.grad, np.ones((3, 3)) @ b.data.T)
    assert np.array_equal(b.grad, a.data.T @ np.ones((3, 3)))


def test_batched_matmul_with_shared_weight():
    x = Tensor(np.ones((4, 2, 3)))  # batch of 4 matrices
    w = Tensor(np.ones((3, 5)))  # one weight shared by the whole batch
    (x @ w).sum().backward()
    assert w.grad.shape == (3, 5)
    assert np.array_equal(w.grad, np.full((3, 5), 8.0))  # 4 batches x 2 rows


def test_linear_layer():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])  # 2 samples, 2 features
    w = Tensor([[1.0, -1.0, 0.5], [2.0, 0.0, 1.0]])
    b = Tensor([0.0, 0.0, 0.0])
    (x @ w + b).sum().backward()
    assert np.array_equal(w.grad, [[4.0, 4.0, 4.0], [6.0, 6.0, 6.0]])  # column sums of x
    assert np.array_equal(b.grad, [2.0, 2.0, 2.0])  # one per sample


def test_sum():
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    s = x.sum()
    assert s.data == 21.0
    s.backward()
    assert np.array_equal(x.grad, np.ones((2, 3)))


def test_sum_over_an_axis():
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    weights = np.array([1.0, 10.0])
    (x.sum(axis=1) * weights).sum().backward()  # row i gets weight i
    assert np.array_equal(x.grad, [[1.0, 1.0, 1.0], [10.0, 10.0, 10.0]])

    x.zero_grad()
    (x.sum(axis=0, keepdims=True) * np.array([[1.0, 2.0, 3.0]])).sum().backward()
    assert np.array_equal(x.grad, [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])


def test_mean():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    m = x.mean()
    assert m.data == 2.5
    m.backward()
    assert np.array_equal(x.grad, np.full((2, 2), 0.25))

    x.zero_grad()
    x.mean(axis=0).sum().backward()  # each column has 2 elements
    assert np.array_equal(x.grad, np.full((2, 2), 0.5))


def test_max():
    x = Tensor([[1.0, 5.0, 2.0], [7.0, 3.0, 4.0]])
    x.max().backward()
    assert np.array_equal(x.grad, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    x.zero_grad()
    x.max(axis=1).sum().backward()  # the max of each row
    assert np.array_equal(x.grad, [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])


def test_max_ties_share_the_gradient():
    x = Tensor([3.0, 1.0, 3.0])
    x.max().backward()
    assert np.array_equal(x.grad, [0.5, 0.0, 0.5])


def test_reshape():
    x = Tensor(np.arange(6.0))
    (x.reshape(2, 3) * np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])).sum().backward()
    assert x.grad.shape == (6,)
    assert np.array_equal(x.grad, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def test_transpose():
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert x.T.shape == (3, 2)
    (x.T * np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])).sum().backward()
    assert np.array_equal(x.grad, [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])


def test_transpose_with_axes():
    x = Tensor(np.zeros((2, 3, 4)))
    y = x.transpose(0, 2, 1)
    assert y.shape == (2, 4, 3)
    (y * np.arange(24.0).reshape(2, 4, 3)).sum().backward()
    assert np.array_equal(x.grad, np.arange(24.0).reshape(2, 4, 3).transpose(0, 2, 1))
    assert x.transpose((2, 0, 1)).shape == (4, 2, 3)  # tuple form, like NumPy
