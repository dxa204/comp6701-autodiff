
"""Compare MNIST training results for custom autodiff and JAX."""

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
            label="Custom autodiff",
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

    output = OUT_DIR / "comparison.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(f"Saved comparison plot to {output}")


if __name__ == "__main__":
    plot_history()
