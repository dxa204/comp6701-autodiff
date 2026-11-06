"""Compare MNIST training using diffautodiff and JAX."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diffautodiff import Tensor
from experiments.mnist.data import load_mnist
from experiments.mnist.loss import cross_entropy, jax_loss
from experiments.mnist.model import MLP, jax_forward

jax.config.update("jax_enable_x64", True)

OUT_DIR = Path(__file__).resolve().parent
SEED = 42
VAL_SIZE = 5000
EPOCHS, BATCH_SIZE, LEARNING_RATE = 9, 32, 0.05


def prepare_data(seed=SEED):
    """Load MNIST and create a training/validation split."""
    X_train, y_train, _, _ = load_mnist()

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X_train))

    val_indices = indices[:VAL_SIZE]
    train_indices = indices[VAL_SIZE:]

    return (
        X_train[train_indices],
        y_train[train_indices],
        X_train[val_indices],
        y_train[val_indices],
    )


def evaluate(model, images, labels, batch_size=256):
    """Calculate classification accuracy using diffautodiff."""
    correct = 0

    for start in range(0, len(images), batch_size):
        x = Tensor(images[start : start + batch_size])

        logits = model.forward(x)
        predictions = np.argmax(logits.data, axis=1)

        correct += np.sum(predictions == labels[start : start + batch_size])

    return correct / len(labels)


def evaluate_loss(model, images, labels, batch_size=256):
    """Calculate average cross-entropy loss using diffautodiff."""
    total_loss = 0.0

    for start in range(0, len(images), batch_size):
        x = Tensor(images[start : start + batch_size])
        y = labels[start : start + batch_size]

        loss = cross_entropy(model.forward(x), y)
        total_loss += float(loss.data) * len(y)

    return total_loss / len(labels)


def evaluate_jax(params, images, labels, batch_size=256):
    """Calculate classification accuracy using JAX."""
    correct = 0

    for start in range(0, len(images), batch_size):
        x = jnp.asarray(images[start : start + batch_size])

        logits = jax_forward(params, x)
        predictions = np.asarray(jnp.argmax(logits, axis=1))

        correct += np.sum(predictions == labels[start : start + batch_size])

    return correct / len(labels)


def evaluate_loss_jax(params, images, labels, batch_size=256):
    """Calculate average cross-entropy loss using JAX."""
    total_loss = 0.0

    for start in range(0, len(images), batch_size):
        x = jnp.asarray(images[start : start + batch_size])
        y = jnp.asarray(labels[start : start + batch_size])

        loss = jax_loss(params, x, y)
        total_loss += float(loss) * len(y)

    return total_loss / len(labels)


def train_custom(data, initial_params, batch_orders, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE):
    """Train the MLP using the diffautodiff engine."""
    X_train, y_train, X_val, y_val = data

    model = MLP(seed=SEED)

    # Copy the shared initial weights into the custom model.
    for param, initial in zip(model.parameters(), initial_params):
        param.data[...] = initial

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    for epoch, indices in enumerate(batch_orders):
        for start in range(0, len(X_train), batch_size):
            batch_indices = indices[start : start + batch_size]

            x = Tensor(X_train[batch_indices])
            y = y_train[batch_indices]

            # Clear gradients from the previous batch.
            for param in model.parameters():
                param.zero_grad()

            logits = model.forward(x)
            loss = cross_entropy(logits, y)

            loss.backward()

            # Update the weights without tracking the update.
            for param in model.parameters():
                param.data -= learning_rate * param.grad

        train_loss = evaluate_loss(model, X_train, y_train)
        val_loss = evaluate_loss(model, X_val, y_val)
        val_accuracy = evaluate(model, X_val, y_val)

        print(
            f"diffautodiff Epoch {epoch + 1}/{len(batch_orders)} - "
            f"Train loss: {train_loss:.4f} - "
            f"Val loss: {val_loss:.4f} - "
            f"Val accuracy: {val_accuracy:.2%}"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

    np.savez(OUT_DIR / "history.npz", **history)

    return model, history


def train_jax(data, initial_params, batch_orders, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE):
    """Train the same MLP using JAX gradients."""
    X_train, y_train, X_val, y_val = data

    params = tuple(jnp.asarray(p) for p in initial_params)

    @jax.jit
    def update(params, x, y):
        """Compute gradients and apply one SGD update."""
        grads = jax.grad(jax_loss)(params, x, y)

        return jax.tree.map(
            lambda p, g: p - learning_rate * g,
            params,
            grads,
        )

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    for epoch, indices in enumerate(batch_orders):
        for start in range(0, len(X_train), batch_size):
            batch_indices = indices[start : start + batch_size]

            x = jnp.asarray(X_train[batch_indices])
            y = jnp.asarray(y_train[batch_indices])

            params = update(params, x, y)

        train_loss = evaluate_loss_jax(params, X_train, y_train)
        val_loss = evaluate_loss_jax(params, X_val, y_val)
        val_accuracy = evaluate_jax(params, X_val, y_val)

        print(
            f"JAX Epoch {epoch + 1}/{len(batch_orders)} - "
            f"Train loss: {train_loss:.4f} - "
            f"Val loss: {val_loss:.4f} - "
            f"Val accuracy: {val_accuracy:.2%}"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

    np.savez(OUT_DIR / "history_jax.npz", **history)

    return params, history


def main(epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE):
    """Compare both implementations with matching experiment settings."""
    data = prepare_data()
    X_train = data[0]

    # Use the same initial weights for both implementations.
    model = MLP(seed=SEED)
    initial_params = tuple(param.data.copy() for param in model.parameters())

    # Generate the batch ordering once and reuse it.
    rng = np.random.default_rng(SEED)
    batch_orders = [rng.permutation(len(X_train)) for _ in range(epochs)]

    print("Training diffautodiff model...")
    custom_model, custom_history = train_custom(
        data,
        initial_params,
        batch_orders,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    print("\nTraining JAX model...")
    jax_params, jax_history = train_jax(
        data,
        initial_params,
        batch_orders,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    print("\nFinal validation results:")
    print(
        f"diffautodiff: {custom_history['val_accuracy'][-1]:.2%} accuracy, "
        f"{custom_history['val_loss'][-1]:.4f} loss"
    )
    print(
        f"JAX:          {jax_history['val_accuracy'][-1]:.2%} accuracy, "
        f"{jax_history['val_loss'][-1]:.4f} loss"
    )

    # The test set is used once, after training, for the final number.
    _, _, X_test, y_test = load_mnist()
    print("\nTest results (evaluated once, after training):")
    print(f"diffautodiff: {evaluate(custom_model, X_test, y_test):.2%} accuracy")
    print(f"JAX:          {evaluate_jax(jax_params, X_test, y_test):.2%} accuracy")

    # How far apart the two models' weights ended up.
    weight_gap = max(
        np.abs(ours.data - np.asarray(theirs)).max()
        for ours, theirs in zip(custom_model.parameters(), jax_params)
    )
    print(f"\nMax |W_diffautodiff - W_JAX| after training: {weight_gap:.2e}")

    return custom_model, jax_params


if __name__ == "__main__":
    main(epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE)
