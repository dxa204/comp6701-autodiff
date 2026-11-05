"""Cross-entropy loss for custom autodiff and JAX."""

import jax
import jax.numpy as jnp
import numpy as np

from diffautodiff import Tensor
from experiments.mnist.model import jax_forward
from experiments.utils import one_hot


def cross_entropy(logits: Tensor, labels: np.ndarray) -> Tensor:
    """Compute average cross entropy loss using custom autodiff."""
    targets = Tensor(one_hot(labels, logits.shape[1]))

    # Shift logits to avoid numerical overflow.
    shifted = logits - logits.max(axis=1, keepdims=True)

    # Compute log softmax.
    log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()

    return -(targets * log_probs).sum(axis=1).mean()


def jax_loss(params, x, labels):
    """Compute average cross-entropy loss using JAX."""
    logits = jax_forward(params, x)
    log_probs = jax.nn.log_softmax(logits, axis=1)

    return -jnp.mean(log_probs[jnp.arange(len(labels)), labels])
