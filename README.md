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
pip install torch   # only for the toy regression experiment

# 3. Run the tests
pytest

# 4. Run the toy experiment (saves experiments/toy_regression/results.png)
python -m experiments.toy_regression.train
```

In a new terminal, only `source .venv/bin/activate` is needed before steps 3 and 4.

## Layout

| Path | Contents |
|---|---|
| `diffautodiff/` | The library. NumPy only, no JAX. |
| `tests/` | Unit tests and gradient checks. JAX is allowed here as a reference. |
| `experiments/` | MNIST training scripts and comparison experiments. |
| `report/` | LaTeX report (waiting on the course template). |

## Reproducing the results

To be written once the experiments are in place.
