"""Utility functions for the MNIST experiments."""
import numpy as np


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer labels into one-hot vectors."""
    return np.eye(num_classes)[labels]
