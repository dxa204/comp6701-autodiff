"""A NumPy array that remembers how it was computed, so it can backpropagate."""

import numpy as np


def unbroadcast(grad, shape):
    """Sum a gradient back down to `shape`, undoing NumPy broadcasting."""
    # Broadcasting added leading axes: sum them away.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # Broadcasting stretched size-1 axes: sum them back to size 1.
    for axis, size in enumerate(shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, parents=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._parents = parents
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor({self.data})"

    def backward(self):
        # Order the graph so every tensor comes after the tensors it was built from.
        order, visited = [], set()

        def visit(tensor):
            if tensor not in visited:
                visited.add(tensor)
                for parent in tensor._parents:
                    visit(parent)
                order.append(tensor)

        visit(self)

        # Walk it backwards; each step adds its share of the gradient to its parents.
        self.grad = np.ones_like(self.data)
        for tensor in reversed(order):
            tensor._backward()

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    # ---- elementwise ops ----

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def _backward():
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def _backward():
            self.grad += unbroadcast(out.grad * other.data, self.shape)
            other.grad += unbroadcast(out.grad * self.data, other.shape)

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        # `exponent` is a plain number, not a Tensor.
        out = Tensor(self.data**exponent, (self,))

        def _backward():
            self.grad += out.grad * exponent * self.data ** (exponent - 1)

        out._backward = _backward
        return out

    def exp(self):
        out = Tensor(np.exp(self.data), (self,))

        def _backward():
            self.grad += out.grad * out.data

        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), (self,))

        def _backward():
            self.grad += out.grad / self.data

        out._backward = _backward
        return out

    # ---- built from the ops above ----

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other**-1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return -self + other

    def __rtruediv__(self, other):
        return self**-1 * other
