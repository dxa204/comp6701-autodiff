"""Data loading utils for the MNIST dataset. """
import gzip
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DATA_DIR = Path(__file__).resolve().parent / "dataset"


def _download(filename):
    """
    Download an MNIST file if it isn't already stored locally.

    Args:
        filename (str): Name of the file to download.

    Returns:
        Path: Local path to the file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename

    if not path.exists():
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(BASE_URL + filename, path)

    return path


def _load_images(filename):
    """
    Load and preprocess MNIST images from a gzip file.

    Each image is flattened into a vector of 784
    pixel values.

    Args:
        filename (str): Name of the compressed MNIST image file.

    Returns:
        np.ndarray: Image matrix of shape (N, 784)
    """
    path = _download(filename)

    with gzip.open(path, "rb") as f:
        # Skip the header and read the image pixels
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    # Keep one flattened image per row and normalize
    return data.reshape(-1, 784).astype(np.float32) / 255.0


def _load_labels(filename):
    """
    Load MNIST labels from a gzip file.

    Args:
        filename (str): Name of the compressed label file.

    Returns:
        np.ndarray: Array of digit labels (0-9).
    """
    path = _download(filename)

    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=8)

    return data.astype(np.int64)


def load_mnist():
    """
    Load the MNIST training and test datasets.

    Returns:
        tuple: Training images, training labels,
               test images, and test labels.
    """
    X_train = _load_images("train-images-idx3-ubyte.gz")
    y_train = _load_labels("train-labels-idx1-ubyte.gz")

    X_test = _load_images("t10k-images-idx3-ubyte.gz")
    y_test = _load_labels("t10k-labels-idx1-ubyte.gz")

    return X_train, y_train, X_test, y_test
