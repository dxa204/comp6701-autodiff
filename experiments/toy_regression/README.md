# Toy regression: diffautodiff vs JAX

Fits `y = w*x + b` to 50 noisy points from `y = 3x + 2` with plain gradient
descent (60 steps, learning rate 0.1, starting at `w = b = 0`). The run is
repeated three times with gradients from:

| Method | Gradient from |
|---|---|
| diffautodiff | our `backward()` |
| JAX | `jax.value_and_grad` |
| by hand | `dL/dw = mean(2 r x)`, `dL/db = mean(2 r)` with `r = w*x + b - y` |

If diffautodiff is correct, all three runs take identical steps.

## Run

```bash
python -m experiments.toy_regression.train
```

## Result

![results](results.png)

```
method              w        b   final loss  max grad error
diffautodiff   3.0352   2.0093     0.090138        6.66e-16
JAX            3.0352   2.0093     0.090138        1.33e-15
by hand        3.0352   2.0093     0.090138        0.00e+00
```

- All three methods land on the same line, `w = 3.04, b = 2.01`, which is the
  least-squares fit to this noisy sample.
- The loss curves and parameter paths overlap exactly.
- diffautodiff's gradients match the hand-derived ones to within about 1e-15 at
  every step, the same floating-point rounding level as JAX.
