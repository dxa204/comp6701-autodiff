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


def restore_reduced_axes(grad, axis, ndim):
    """Put back the axes a reduction removed, so `grad` broadcasts against its input."""
    if axis is None:
        axis = tuple(range(ndim))
    return np.expand_dims(grad, axis)


class Tensor:
    # Make NumPy hand `array + tensor` (and -, *, /, @) over to Tensor's reflected ops,
    # instead of looping over the array and producing an array of Tensors.
    __array_ufunc__ = None

    def __init__(self, data, parents=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._parents = parents
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    def __repr__(self):
        return f"Tensor({self.data})"

    def backward(self):
        # Order the graph so every tensor comes after the tensors it was built from.
        # Uses an explicit stack rather than recursion, so deep graphs don't hit
        # Python's recursion limit. A tensor is appended once all its parents are.
        order, visited = [], set()
        stack = [(self, False)]
        while stack:
            tensor, parents_done = stack.pop()
            if parents_done:
                order.append(tensor)
            elif tensor not in visited:
                visited.add(tensor)
                stack.append((tensor, True))
                stack.extend((parent, False) for parent in tensor._parents)

        # Intermediate gradients belong to this pass only: clear what an earlier
        # backward() left behind. Leaves (tensors with no parents) keep accumulating.
        for tensor in order:
            if tensor._parents:
                tensor.grad = np.zeros_like(tensor.data)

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

    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,))

        def _backward():
            # Only positive inputs pass gradients backward.
            self.grad += out.grad * (self.data > 0)

        out._backward = _backward
        return out

    # ---- matrix multiplication ----

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError("@ needs inputs with at least 2 dims; reshape vectors to (1, n) or (n, 1)")
        out = Tensor(self.data @ other.data, (self, other))

        def _backward():
            # For C = A @ B: dA = G @ B^T, dB = A^T @ G (transposing the last two axes).
            # unbroadcast handles batched inputs, e.g. (batch, n, k) @ (k, m).
            self.grad += unbroadcast(out.grad @ np.swapaxes(other.data, -1, -2), self.shape)
            other.grad += unbroadcast(np.swapaxes(self.data, -1, -2) @ out.grad, other.shape)

        out._backward = _backward
        return out

    # ---- reductions ----

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,))

        def _backward():
            # Every element was added in once, so each gets the full upstream gradient.
            grad = out.grad if keepdims else restore_reduced_axes(out.grad, axis, self.ndim)
            self.grad += np.broadcast_to(grad, self.shape)

        out._backward = _backward
        return out

    def max(self, axis=None, keepdims=False):
        out = Tensor(self.data.max(axis=axis, keepdims=keepdims), (self,))

        def _backward():
            # Only the max element affected the output, so only it gets the gradient.
            # Ties share it equally, as JAX does.
            peak, grad = out.data, out.grad
            if not keepdims:
                peak = restore_reduced_axes(peak, axis, self.ndim)
                grad = restore_reduced_axes(grad, axis, self.ndim)
            is_max = self.data == peak
            self.grad += is_max * grad / is_max.sum(axis=axis, keepdims=True)

        out._backward = _backward
        return out

    # ---- shape ops ----

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,))

        def _backward():
            # Reshaping only moves values around; move the gradient back the same way.
            self.grad += out.grad.reshape(self.shape)

        out._backward = _backward
        return out

    def transpose(self, *axes):
        # transpose() reverses all axes; transpose(0, 2, 1) or transpose((0, 2, 1))
        # permutes them like NumPy.
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = axes[0]
        axes = tuple(axis % self.ndim for axis in axes) or tuple(reversed(range(self.ndim)))
        out = Tensor(self.data.transpose(axes), (self,))

        def _backward():
            # Undo the permutation: argsort of a permutation is its inverse.
            self.grad += out.grad.transpose(np.argsort(axes))

        out._backward = _backward
        return out

    # ---- built from the ops above ----

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis=axis, keepdims=keepdims)
        return total * (total.data.size / self.data.size)

    @property
    def T(self):
        return self.transpose()

    def __rmatmul__(self, other):
        return Tensor(other) @ self

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        # Convert first: other**-1 on an integer array would raise in NumPy.
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * other**-1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return -self + other

    def __rtruediv__(self, other):
        return self**-1 * other
