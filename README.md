# COMP 6701: Automatic differentiation from scratch

A NumPy-backed reverse-mode automatic-differentiation library (`diffautodiff`),
checked against finite differences and JAX, and used to train a two-layer MLP
on MNIST.

## Quick start

Needs Python 3.11 or newer. Run everything from the repo root.

```bash
# 1. Create and activate a virtual environment (once)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies (once)
pip install -r requirements.txt

# 3. Run the tests (this also runs every experiment except MNIST once, end to end)
pytest

# 4. Run an experiment (see the list below)
python -m experiments.toy_regression.train
```

In a new terminal, only `source .venv/bin/activate` is needed before steps 3 and 4.

## Experiments

Each one compares diffautodiff with JAX and saves `results.png` next to its
script. See [Reproducing the results](#reproducing-the-results) for the
numbers each one should print.

| Experiment | What it shows | Run |
|---|---|---|
| [Toy regression](experiments/toy_regression/) | Fitting `y = 3x + 2`: elementwise ops and broadcasting | `python -m experiments.toy_regression.train` |
| [Softmax classification](experiments/softmax_classification/) | 3-class cross-entropy: matmul, `max`, `sum`, `mean`, `exp`, `log` | `python -m experiments.softmax_classification.train` |
| [Gradient accuracy](experiments/gradient_accuracy/) | Every test case vs JAX and finite differences, and how to pick the finite-difference step | `python -m experiments.gradient_accuracy.run` |
| [MNIST classification](experiments/mnist/) | Two-layer MLP trained with diffautodiff and JAX from identical weights and batches | `python -m experiments.mnist.train`, then `python -m experiments.mnist.plot` |

## Checking gradients

`tests/gradcheck.py` compares diffautodiff's gradients with finite differences
and with JAX. Every new op gets cases in `tests/test_ops.py`:

```python
from tests.gradcheck import gradcheck, jax_check

gradcheck(lambda x, b: x * b, [x, b])                      # finite differences
jax_check(lambda x: x.exp(), lambda x: jnp.exp(x), [x])    # JAX
```

Bugs found in the engine get a regression test in `tests/test_backward.py`. A
bug that can't be fixed straight away is marked `pytest.mark.xfail(strict=True)`
so the suite stays green; once it is fixed, the test passes, strict mode turns
that into a failure, and the marker should be removed.

## Layout

| Path | Contents |
|---|---|
| `diffautodiff/` | The library. NumPy only, no JAX. |
| `tests/` | Unit tests and gradient checks. JAX is allowed here as a reference. |
| `experiments/` | MNIST training scripts and comparison experiments. |
| `report/` | LaTeX report (waiting on the course template). |

## Reproducing the results

Everything runs on a CPU; no GPU is needed. All randomness is seeded, so a rerun
gives the same numbers. Results were produced on macOS with Python 3.11.9,
NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, JAX 0.10.2 and pytest 9.2.0. CI
runs the tests on Linux with Python 3.12.

After steps 1 and 2 of the quick start, run these from the repo root. Times are
from a laptop.

| Command | Time | Expected output |
|---|---|---|
| `pytest` | ~10 s | All tests pass |
| `python -m experiments.toy_regression.train` | ~2 s | `w = 3.0352`, `b = 2.0093`, final loss `0.090138` for all three methods |
| `python -m experiments.softmax_classification.train` | ~2 s | Final loss `0.232077`, accuracy `0.907` for all three methods |
| `python -m experiments.gradient_accuracy.run` | ~5 s | Over 38 cases, max error `1.0e-15` vs JAX and `5.7e-10` vs finite differences; best step `3e-6` to `1e-5` |
| `python -m experiments.mnist.train` | ~15 s, plus the first download | Validation accuracy `97.06%` and test accuracy `97.10%` for both; final weights `3.6e-15` apart |
| `python -m experiments.mnist.plot` | ~1 s | Redraws the MNIST plots from the run above |

Each command overwrites the plots next to its script, so `git status` shows
whether a rerun changed any of them. `mnist.plot` reads the training history
that `mnist.train` saves, so run it second. On its first run, `mnist.train`
downloads MNIST (about 11 MB) into `experiments/mnist/dataset/`, which is
ignored by git.

Errors near float64 rounding (around `1e-15`) can differ in the last digit on
another machine, because NumPy's linear-algebra library may add numbers in a
different order. Losses and accuracies to the digits shown should match.
