"""Fit y = w*x + b to noisy points from y = 3x + 2 with plain gradient descent.

The same model is trained four times, with gradients from diffautodiff, JAX,
PyTorch, and a hand-derived formula. If diffautodiff is right, all four runs
take identical steps.

Run from the repo root:
    python -m experiments.toy_regression.train
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import torch

from diffautodiff import Tensor

jax.config.update("jax_enable_x64", True)  # match diffautodiff's float64

TRUE_W, TRUE_B = 3.0, 2.0
STEPS, LR = 60, 0.1
OUT = Path(__file__).parent / "results.png"


def make_data(n=50, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    y = TRUE_W * x + TRUE_B + rng.normal(0, 0.3, n)
    return x, y


# Each gradient function takes (w, b, x, y) and returns (loss, dloss/dw, dloss/db),
# where loss = mean((w*x + b - y)^2).


def diffautodiff_grads(w, b, x, y):
    w, b = Tensor(w), Tensor(b)
    # No mean() yet: scale each point's loss by 1/n; backward() then sums them.
    losses = (w * x + b - y) ** 2 * (1 / len(x))
    losses.backward()
    return losses.data.sum(), w.grad.item(), b.grad.item()


def jax_grads(w, b, x, y):
    loss_fn = lambda w, b: jnp.mean((w * x + b - y) ** 2)
    loss, (dw, db) = jax.value_and_grad(loss_fn, argnums=(0, 1))(w, b)
    return float(loss), float(dw), float(db)


def torch_grads(w, b, x, y):
    w = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    loss = torch.mean((w * torch.from_numpy(x) + b - torch.from_numpy(y)) ** 2)
    loss.backward()
    return loss.item(), w.grad.item(), b.grad.item()


def hand_grads(w, b, x, y):
    residual = w * x + b - y
    # d/dw mean(r^2) = mean(2 r x),  d/db mean(r^2) = mean(2 r)
    return np.mean(residual**2), np.mean(2 * residual * x), np.mean(2 * residual)


METHODS = {"diffautodiff": diffautodiff_grads, "JAX": jax_grads, "PyTorch": torch_grads, "by hand": hand_grads}


def train(grad_fn, x, y):
    """Gradient descent from w = b = 0. Returns per-step loss, params and grads."""
    w, b = 0.0, 0.0
    history = {"loss": [], "w": [], "b": [], "dw": [], "db": []}
    for _ in range(STEPS):
        loss, dw, db = grad_fn(w, b, x, y)
        for key, value in zip(history, (loss, w, b, dw, db)):
            history[key].append(value)
        w, b = w - LR * dw, b - LR * db
    return {key: np.array(values) for key, values in history.items()} | {"final": (w, b)}


def plot(x, y, runs):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    styles = {"diffautodiff": "-", "JAX": "--", "PyTorch": ":", "by hand": "-."}
    steps = np.arange(STEPS)

    ax = axes[0, 0]
    ax.scatter(x, y, s=12, color="grey", alpha=0.6, label="data")
    grid = np.linspace(-1, 1, 2)
    ax.plot(grid, TRUE_W * grid + TRUE_B, color="black", lw=1, label="true line")
    for name, run in runs.items():
        w, b = run["final"]
        ax.plot(grid, w * grid + b, styles[name], lw=2, label=f"{name}: w={w:.2f}, b={b:.2f}")
    ax.set(title="Fitted line after training", xlabel="x", ylabel="y")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for name, run in runs.items():
        ax.plot(steps, run["loss"], styles[name], lw=2, label=name)
    ax.set(title="Training loss (curves overlap)", xlabel="step", ylabel="MSE", yscale="log")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for name, run in runs.items():
        ax.plot(steps, run["w"], styles[name], lw=2, color="tab:blue")
        ax.plot(steps, run["b"], styles[name], lw=2, color="tab:orange")
    ax.axhline(TRUE_W, color="tab:blue", lw=0.8, alpha=0.5)
    ax.axhline(TRUE_B, color="tab:orange", lw=0.8, alpha=0.5)
    ax.set(title="Parameters per step (blue: w, orange: b)", xlabel="step", ylabel="value")

    ax = axes[1, 1]
    ref = runs["by hand"]
    floor = 1e-18  # exact agreement (error 0) is drawn at this floor on the log scale
    for name in ("diffautodiff", "JAX", "PyTorch"):
        error = np.abs(runs[name]["dw"] - ref["dw"]) + np.abs(runs[name]["db"] - ref["db"])
        ax.plot(steps, np.maximum(error, floor), styles[name], lw=2, label=name)
    ax.axhline(np.finfo(np.float64).eps, color="black", lw=0.8, label="float64 epsilon")
    ax.set(title="Gradient error vs hand-derived", xlabel="step",
           ylabel="|dw error| + |db error|", yscale="log", ylim=(floor / 10, 1e-6))
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT, dpi=120)


def main():
    x, y = make_data()
    runs = {name: train(fn, x, y) for name, fn in METHODS.items()}

    print(f"{'method':<12} {'w':>8} {'b':>8} {'final loss':>12} {'max grad error':>15}")
    for name, run in runs.items():
        w, b = run["final"]
        error = max(np.abs(run["dw"] - runs["by hand"]["dw"]).max(),
                    np.abs(run["db"] - runs["by hand"]["db"]).max())
        print(f"{name:<12} {w:8.4f} {b:8.4f} {run['loss'][-1]:12.6f} {error:15.2e}")

    plot(x, y, runs)
    print(f"\nSaved plot to {OUT}")


if __name__ == "__main__":
    main()
