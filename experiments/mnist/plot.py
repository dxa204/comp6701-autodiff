
"""Compare MNIST training results for diffautodiff and JAX."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent


def plot_history():
    """Plot training loss, validation loss, and accuracy."""
    custom = np.load(OUT_DIR / "history.npz")
    jax = np.load(OUT_DIR / "history_jax.npz")

    epochs = np.arange(1, len(custom["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    metrics = [
        ("train_loss", "Training Loss", "Cross-entropy"),
        ("val_loss", "Validation Loss", "Cross-entropy"),
        ("val_accuracy", "Validation Accuracy", "Accuracy (%)"),
    ]

    for ax, (key, title, ylabel) in zip(axes, metrics):
        scale = 100 if key == "val_accuracy" else 1

        ax.plot(
            epochs,
            custom[key] * scale,
            label="diffautodiff",
        )
        ax.plot(
            epochs,
            jax[key] * scale,
            "--",
            label="JAX",
        )

        ax.set(
            title=title,
            xlabel="Epoch",
            ylabel=ylabel,
        )
        ax.legend()

    fig.tight_layout()

    output = OUT_DIR / "results.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(f"Saved results plot to {output}")


def plot_training_curves():
    """Plot diffautodiff's training and validation loss together, with accuracy."""
    history = np.load(OUT_DIR / "history.npz")
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(11, 4))

    loss_ax.plot(epochs, history["train_loss"], label="Training")
    loss_ax.plot(epochs, history["val_loss"], label="Validation")
    loss_ax.set(title="MNIST Loss (diffautodiff)", xlabel="Epoch", ylabel="Cross-entropy")
    loss_ax.legend()

    acc_ax.plot(epochs, history["val_accuracy"] * 100)
    acc_ax.set(
        title="MNIST Validation Accuracy (diffautodiff)",
        xlabel="Epoch",
        ylabel="Accuracy (%)",
    )

    fig.tight_layout()

    output = OUT_DIR / "training_curves.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(f"Saved training curves to {output}")


if __name__ == "__main__":
    plot_history()
    plot_training_curves()
