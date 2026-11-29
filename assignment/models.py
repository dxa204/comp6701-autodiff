"""8-vs-rest classifiers trained with diffautodiff, with adjustable size.

hidden=() is logistic regression (no hidden layer); hidden=(64,) is the
project's MLP shape with 2 outputs. Weights use He initialization, as in the
project. Training is minibatch SGD on softmax cross-entropy, with optional L2
weight decay on the weight matrices (not the biases).
"""

import numpy as np
from scipy.special import expit

from diffautodiff import Tensor
from experiments.mnist.loss import cross_entropy

N_INPUTS, N_OUTPUTS = 784, 2


def init_params(hidden=(64,), seed=0):
    rng = np.random.default_rng(seed)
    sizes = [N_INPUTS, *hidden, N_OUTPUTS]
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        params.append(Tensor(rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)))
        params.append(Tensor(np.zeros(fan_out)))
    return params


def forward(params, x):
    """Logits for a batch; relu between layers, none after the last."""
    h = x if isinstance(x, Tensor) else Tensor(x)
    for i in range(0, len(params), 2):
        h = h @ params[i] + params[i + 1]
        if i + 2 < len(params):
            h = h.relu()
    return h


def train(X, y, hidden=(64,), epochs=9, lr=0.05, batch_size=32, l2=0.0, seed=0, on_epoch=None):
    """Train from scratch and return the parameters.

    on_epoch(epoch, params) is called after every epoch, e.g. to record curves.
    """
    params = init_params(hidden, seed)
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            idx = order[start : start + batch_size]
            for p in params:
                p.zero_grad()
            cross_entropy(forward(params, X[idx]), y[idx]).backward()
            for p in params:
                decay = l2 * p.data if p.ndim == 2 else 0.0
                p.data -= lr * (p.grad + decay)
        if on_epoch is not None:
            on_epoch(epoch, params)
    return params


def predict_scores(params, X, batch_size=4096):
    """Probability that each image is an 8."""
    logits = np.concatenate([forward(params, X[i : i + batch_size]).data
                             for i in range(0, len(X), batch_size)])
    return expit(logits[:, 1] - logits[:, 0])


def log_loss(y, score, eps=1e-12):
    """Mean cross-entropy of the predicted probabilities."""
    score = np.clip(score, eps, 1 - eps)
    return float(-np.mean(y * np.log(score) + (1 - y) * np.log(1 - score)))
