"""Classify 2D points into 3 classes with softmax regression and gradient descent.

Model: logits = X @ W + b, loss = cross-entropy. The loss is built from
diffautodiff ops only (@, broadcasting, max, exp, sum, log, mean), so the
backward pass runs through a real multi-step graph.

The same model is trained three times, with gradients from diffautodiff, JAX,
and the hand-derived formula dL/dlogits = (softmax - one_hot) / N. If
diffautodiff is right, all three runs take identical steps.

Run from the repo root:
    python -m experiments.softmax_classification.train
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from diffautodiff import Tensor
from experiments.utils import one_hot

jax.config.update("jax_enable_x64", True)  # match diffautodiff's float64

CENTERS = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])  # one cluster per class
NUM_CLASSES = len(CENTERS)
STEPS, LR = 100, 0.5
OUT = Path(__file__).parent / "results.png"


def make_data(points_per_class=100, seed=0):
    rng = np.random.default_rng(seed)
    x = np.concatenate([c + rng.normal(0, 1.0, (points_per_class, 2)) for c in CENTERS])
    labels = np.repeat(np.arange(NUM_CLASSES), points_per_class)
    return x, labels


# Each gradient function takes (W, b, x, y) with y one-hot, and returns
# (loss, dloss/dW, dloss/db), where loss = mean cross-entropy of softmax(x @ W + b).


def diffautodiff_grads(W, b, x, y):
    W, b = Tensor(W), Tensor(b)
    logits = x @ W + b
    shifted = logits - logits.max(axis=1, keepdims=True)  # avoids overflow in exp
    log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
    loss = -(log_probs * y).sum(axis=1).mean()  # * y picks the true class's log-prob
    loss.backward()
    return loss.data.item(), W.grad, b.grad


def jax_grads(W, b, x, y):
    def loss_fn(W, b):
        log_probs = jax.nn.log_softmax(x @ W + b, axis=1)
        return -jnp.mean(jnp.sum(log_probs * y, axis=1))

    loss, (dW, db) = jax.value_and_grad(loss_fn, argnums=(0, 1))(W, b)
    return float(loss), np.asarray(dW), np.asarray(db)


def hand_grads(W, b, x, y):
    logits = x @ W + b
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    loss = -np.mean(np.sum(np.log(probs) * y, axis=1))
    # dL/dlogits = (softmax - one_hot) / N, then back through logits = x @ W + b
    dlogits = (probs - y) / len(x)
    return loss, x.T @ dlogits, dlogits.sum(axis=0)


METHODS = {"diffautodiff": diffautodiff_grads, "JAX": jax_grads, "by hand": hand_grads}


def accuracy(W, b, x, labels):
    return np.mean(np.argmax(x @ W + b, axis=1) == labels)


def train(grad_fn, x, labels):
    """Gradient descent from W = b = 0. Returns per-step loss, accuracy and grads."""
    y = one_hot(labels, NUM_CLASSES)
    W, b = np.zeros((2, NUM_CLASSES)), np.zeros(NUM_CLASSES)
    history = {"loss": [], "accuracy": [], "dW": [], "db": []}
    for _ in range(STEPS):
        loss, dW, db = grad_fn(W, b, x, y)
        for key, value in zip(history, (loss, accuracy(W, b, x, labels), dW, db)):
            history[key].append(value)
        W, b = W - LR * dW, b - LR * db
    return {key: np.array(values) for key, values in history.items()} | {
        "final": (W, b)
    }


def grad_error(run, ref):
    """Largest absolute difference in dW or db, per step."""
    dW_error = np.abs(run["dW"] - ref["dW"]).max(axis=(1, 2))
    db_error = np.abs(run["db"] - ref["db"]).max(axis=1)
    return np.maximum(dW_error, db_error)


def plot(x, labels, runs, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    styles = {"diffautodiff": "-", "JAX": "--", "by hand": ":"}
    colors = np.array(["tab:blue", "tab:orange", "tab:green"])
    steps = np.arange(STEPS)

    ax = axes[0, 0]
    W, b = runs["diffautodiff"]["final"]
    (x1_min, x2_min), (x1_max, x2_max) = x.min(axis=0) - 1, x.max(axis=0) + 1
    gx, gy = np.meshgrid(
        np.linspace(x1_min, x1_max, 300), np.linspace(x2_min, x2_max, 300)
    )
    regions = np.argmax(np.c_[gx.ravel(), gy.ravel()] @ W + b, axis=1).reshape(gx.shape)
    ax.contourf(
        gx, gy, regions, levels=[-0.5, 0.5, 1.5, 2.5], colors=colors, alpha=0.15
    )
    ax.scatter(x[:, 0], x[:, 1], c=colors[labels], s=10)
    ax.set(title="Learned decision regions (diffautodiff)", xlabel="x1", ylabel="x2")

    ax = axes[0, 1]
    for name, run in runs.items():
        ax.plot(steps, run["loss"], styles[name], lw=2, label=name)
    ax.set(
        title="Training loss (curves overlap)",
        xlabel="step",
        ylabel="cross-entropy",
        yscale="log",
    )
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for name, run in runs.items():
        ax.plot(steps, run["accuracy"], styles[name], lw=2, label=name)
    ax.set(title="Training accuracy", xlabel="step", ylabel="accuracy", ylim=(0, 1.02))
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    floor = 1e-18  # exact agreement (error 0) is drawn at this floor on the log scale
    for name in ("diffautodiff", "JAX"):
        error = grad_error(runs[name], runs["by hand"])
        ax.plot(steps, np.maximum(error, floor), styles[name], lw=2, label=name)
    ax.axhline(np.finfo(np.float64).eps, color="black", lw=0.8, label="float64 epsilon")
    ax.set(
        title="Gradient error vs hand-derived",
        xlabel="step",
        ylabel="max |dW error|, |db error|",
        yscale="log",
        ylim=(floor / 10, 1e-6),
    )
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(out=OUT):
    x, labels = make_data()
    runs = {name: train(fn, x, labels) for name, fn in METHODS.items()}

    print(f"{'method':<12} {'final loss':>12} {'accuracy':>10} {'max grad error':>15}")
    for name, run in runs.items():
        error = grad_error(run, runs["by hand"]).max()
        print(
            f"{name:<12} {run['loss'][-1]:12.6f} {run['accuracy'][-1]:10.3f} {error:15.2e}"
        )

    plot(x, labels, runs, out)
    print(f"\nSaved plot to {out}")
    return runs


if __name__ == "__main__":
    main()
