# COMP 6701: Automatic differentiation from scratch

A NumPy-backed reverse-mode automatic-differentiation library (`minigrad`),
checked against finite differences and JAX, and used to train a two-layer MLP
on MNIST.

## Setup

Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the tests

```bash
pytest
```

## Layout

| Path | Contents |
|---|---|
| `minigrad/` | The library. NumPy only, no JAX. |
| `tests/` | Unit tests and gradient checks. JAX is allowed here as a reference. |
| `experiments/` | MNIST training scripts and comparison experiments. |
| `report/` | LaTeX report (waiting on the course template). |

## Reproducing the results

To be written once the experiments are in place.
