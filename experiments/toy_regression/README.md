# Toy regression: diffautodiff vs JAX vs PyTorch

Fits `y = w*x + b` to 50 noisy points from `y = 3x + 2` with plain gradient
descent (60 steps, learning rate 0.1, starting at `w = b = 0`). The run is
repeated four times with gradients from:

| Method | Gradient from |
|---|---|
| diffautodiff | our `backward()` |
| JAX | `jax.value_and_grad` |
| PyTorch | `loss.backward()` |
| by hand | `dL/dw = mean(2 r x)`, `dL/db = mean(2 r)` with `r = w*x + b - y` |

If diffautodiff is correct, all four runs take identical steps.

## Run

PyTorch is only needed for this experiment, so it is not in `requirements.txt`.

```bash
pip install torch
python -m experiments.toy_regression.train
```

## Result

![results](results.png)

```
method              w        b   final loss  max grad error
diffautodiff   3.0352   2.0093     0.090138        6.66e-16
JAX            3.0352   2.0093     0.090138        1.33e-15
PyTorch        3.0352   2.0093     0.090138        8.88e-16
by hand        3.0352   2.0093     0.090138        0.00e+00
```

- All four methods land on the same line, `w = 3.04, b = 2.01`, which is the
  least-squares fit to this noisy sample.
- The loss curves and parameter paths overlap exactly.
- diffautodiff's gradients match the hand-derived ones to within about 1e-15 at
  every step, the same floating-point rounding level as JAX and PyTorch.
