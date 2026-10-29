# Softmax classification: diffautodiff vs JAX

Classifies 300 2D points from three overlapping clusters with softmax
regression: `logits = X @ W + b`, trained with cross-entropy and plain gradient
descent (100 steps, learning rate 0.5, starting at `W = b = 0`).

The loss is written with diffautodiff ops only:

```python
logits = x @ W + b
shifted = logits - logits.max(axis=1, keepdims=True)   # avoids overflow in exp
log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
loss = -(log_probs * y).sum(axis=1).mean()             # y is one-hot
```

so the backward pass runs through matmul, broadcasting, `max`, `exp`, `sum`,
`log` and `mean`. The run is repeated three times with gradients from:

| Method | Gradient from |
|---|---|
| diffautodiff | our `backward()` |
| JAX | `jax.value_and_grad` with `jax.nn.log_softmax` |
| by hand | `dL/dlogits = (softmax - one_hot) / N`, then `dW = X^T dlogits`, `db = sum(dlogits)` |

## Run

```bash
python -m experiments.softmax_classification.train
```

## Result

![results](results.png)

```
method         final loss   accuracy  max grad error
diffautodiff     0.232077      0.907        1.21e-15
JAX              0.232077      0.907        5.73e-16
by hand          0.232077      0.907        0.00e+00
```

- All three runs reach the same loss and 90.7% accuracy. The clusters overlap,
  so a linear classifier cannot reach 100%.
- The loss and accuracy curves overlap exactly.
- diffautodiff's gradients match the hand-derived ones to within about 1e-15 at
  every step, the same floating-point rounding level as JAX.
