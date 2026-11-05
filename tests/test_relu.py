import numpy as np

from diffautodiff import Tensor


def test_relu_forward():
    """ReLU should replace negative values with zero."""
    x = Tensor([-2.0, 0.0, 3.0])

    result = x.relu()

    np.testing.assert_array_equal(result.data, [0.0, 0.0, 3.0])


def test_relu_backward():
    """Only positive inputs should receive gradients."""
    x = Tensor([-2.0, 0.0, 3.0])

    loss = x.relu().sum()
    loss.backward()

    np.testing.assert_array_equal(x.grad, [0.0, 0.0, 1.0])
