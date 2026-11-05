"""Train an MNIST classifier using the custom autodiff engine."""

import numpy as np

from diffautodiff import Tensor
from experiments.mnist.data import load_mnist
from experiments.mnist.loss import cross_entropy
from experiments.mnist.model import MLP


def evaluate(model, X_test, y_test, batch_size=256):
    """Calculate classification accuracy on the test set."""
    correct = 0

    for start in range(0, len(X_test), batch_size):
        X = Tensor(X_test[start : start + batch_size])

        # The predicted digit is the class with the highest logit.
        logits = model.forward(X)
        predictions = np.argmax(logits.data, axis=1)

        correct += np.sum(predictions == y_test[start : start + batch_size])

    return correct / len(y_test)


def train(batch_size=32, epochs=10, learning_rate=0.01):
    """Train the MLP using mini-batch gradient descent."""
    X_train, y_train, X_test, y_test = load_mnist()

    model = MLP()

    rng = np.random.default_rng(42)

    for epoch in range(epochs):
        # Shuffle the training examples at the start of each epoch.
        indices = rng.permutation(len(X_train))

        total_loss = 0.0

        for start in range(0, len(X_train), batch_size):
            batch_indices = indices[start : start + batch_size]
            X = Tensor(X_train[batch_indices])
            y = y_train[batch_indices]

            # Clear gradients from the previous batch.
            for param in model.parameters():
                param.zero_grad()

            # Forward pass and loss.
            logits = model.forward(X)
            loss = cross_entropy(logits, y)

            # Compute gradients.
            loss.backward()

            # Update the model parameters.
            for param in model.parameters():
                param.data -= learning_rate * param.grad

            total_loss += float(loss.data) * len(batch_indices)

        avg_loss = total_loss / len(X_train)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")

    test_accuracy = evaluate(model, X_test, y_test)
    print(f"Test accuracy: {test_accuracy:.2%}")

    return model


if __name__ == "__main__":
    train(learning_rate=0.05, epochs=25)
