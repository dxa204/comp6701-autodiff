"""Define the MNIST MLP for custom autodiff and JAX."""

import jax
import numpy as np

from diffautodiff import Tensor


class MLP:
    """Two layer neural network for MNIST digit classification."""

    _LAYER_WIDTH = 64

    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)

        # init for the hidden ReLU layer
        self.W1 = Tensor(
            rng.standard_normal((784, self._LAYER_WIDTH)) * np.sqrt(2.0 / 784)
        )
        self.b1 = Tensor(np.zeros(self._LAYER_WIDTH))

        # Output layer with one logit per digit.
        self.W2 = Tensor(
            rng.standard_normal((self._LAYER_WIDTH, 10))
            * np.sqrt(2.0 / self._LAYER_WIDTH)
        )
        self.b2 = Tensor(np.zeros(10))

    def forward(self, x):
        """Return the logits for a batch of images."""
        hidden = (x @ self.W1 + self.b1).relu()
        return hidden @ self.W2 + self.b2

    def parameters(self):
        """Return the weights and biases."""
        return (self.W1, self.b1, self.W2, self.b2)


def jax_forward(params, x):
    """Return logits using the same architecture with JAX."""
    W1, b1, W2, b2 = params

    hidden = jax.nn.relu(x @ W1 + b1)
    return hidden @ W2 + b2
