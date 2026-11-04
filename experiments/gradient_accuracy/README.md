# Gradient accuracy: diffautodiff vs JAX and finite differences

Two questions:

1. **How close are diffautodiff's gradients to the right answer?** Every case
   from the correctness tests (`tests/test_correctness.py`: repeated use,
   shared parameters, broadcasting) and the op tests (`tests/test_ops.py`:
   matmul, reductions, shape ops, combinations) is run once. diffautodiff's
   gradient is compared with JAX's, which is exact up to rounding, and with
   central finite differences at the step the checkers use, `eps = 1e-6`.
2. **Why `eps = 1e-6`?** For four nonlinear cases, the finite-difference step
   is swept from `1e-13` to `1e-1` and compared against JAX.

As in the checkers, each case differentiates `sum(f(x) * w)` with random
weights `w`, so every op sees a non-trivial incoming gradient. Error is
`max |ours - reference| / max(max |reference|, 1)`: relative for large
gradients, absolute near zero (`x / x` has a gradient of exactly 0).

## Run

```bash
python -m experiments.gradient_accuracy.run
```

## Result

![results](results.png)

```
group              cases  max error vs JAX  max error vs FD
repeated use           6          6.81e-16         5.72e-10
shared parameters      4          2.89e-16         5.53e-10
broadcasting           7          1.99e-16         4.67e-10
matmul                 5          1.32e-16         3.69e-10
reductions             9          0.00e+00         8.11e-11
shape ops              5          0.00e+00         2.68e-10
combined               2          2.22e-16         4.98e-10
all                   38          6.81e-16         5.72e-10
```

- **diffautodiff matches JAX to float64 rounding in all 38 cases.** The largest
  error is 6.8e-16, about three times float64 epsilon. Reductions and shape ops
  agree exactly, because their backward passes only copy, sum or move values.
- **Finite differences agree to about 1e-10.** That gap comes from the finite
  differences, not from diffautodiff: the same finite differences are equally
  far from JAX (right panel).
- **The step size is a trade-off.** A large step makes the difference quotient
  a poor approximation (error grows like `eps²`); a small one divides rounding
  noise by `eps` (error grows like `1e-16 / eps`). The best step for these
  cases is between `3e-6` and `3e-5`, with errors of `2e-11` to `1.4e-10`.
  `1e-6` sits just left of the minimum, which is why the checkers use
  `rtol = 1e-5` for finite differences but `1e-9` for JAX.
