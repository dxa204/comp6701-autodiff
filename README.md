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

# 3. Run the tests (this also runs every experiment once, end to end)
pytest

# 4. Run an experiment (see the list below)
python -m experiments.toy_regression.train
```

In a new terminal, only `source .venv/bin/activate` is needed before steps 3 and 4.

## Experiments

Each one trains a model with diffautodiff and with JAX, compares them against
hand-derived gradients, and saves `results.png` next to its script.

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

To be written once the experiments are in place.
