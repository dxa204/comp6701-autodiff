import numpy as np

from diffautodiff import Tensor
from experiments.utils import one_hot


def cross_entropy(logits: Tensor, labels: np.ndarray) -> Tensor:
    """
    Compute the average cross-entropy loss for a batch.

    Args:
        logits (Tensor): Raw class scores of shape (N, C).
        labels (np.ndarray): Correct class labels of shape (N,).

    Returns:
        Tensor: Average loss across the batch.
    """
    # Convert labels to one hot vectors.
    targets = Tensor(one_hot(labels, logits.shape[1]))

    # Shift logits to avoid numerical overflow.
    shifted = logits - logits.max(axis=1, keepdims=True)

    # Compute log softmax without calculating probabilities first.
    log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()

    # Select the correct class's log probability and average the loss.
    return -(targets * log_probs).sum(axis=1).mean()
