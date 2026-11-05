"""Plot MNIST training and validation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent


def plot_history():
    """Plot loss and validation accuracy across epochs."""
    history = np.load(OUT_DIR / "history.npz")

    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Compare training and validation loss.
    axes[0].plot(epochs, history["train_loss"], label="Training")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set(
        title="MNIST Loss",
        xlabel="Epoch",
        ylabel="Cross-entropy",
    )
    axes[0].legend()

    # Show validation accuracy over time.
    axes[1].plot(epochs, history["val_accuracy"] * 100)
    axes[1].set(
        title="MNIST Validation Accuracy",
        xlabel="Epoch",
        ylabel="Accuracy (%)",
    )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    print(f"Saved plot to {OUT_DIR / 'training_curves.png'}")
    print(f"Saved history to {OUT_DIR / 'history.npz'}")


if __name__ == "__main__":
    plot_history()
