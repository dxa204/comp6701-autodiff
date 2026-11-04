"""Every experiment must keep running end to end as the library changes.

Each one is run in full, with its plot written to a temporary folder so the
committed results.png is left untouched.
"""

import matplotlib

matplotlib.use("Agg")  # draw plots without a display, e.g. in CI

from experiments.gradient_accuracy import run as gradient_accuracy  # noqa: E402
from experiments.softmax_classification import train as softmax_classification  # noqa: E402
from experiments.toy_regression import train as toy_regression  # noqa: E402


def test_toy_regression_runs(tmp_path):
    out = tmp_path / "results.png"
    runs = toy_regression.main(out)
    assert out.exists()
    w, b = runs["diffautodiff"]["final"]
    assert abs(w - 3.0) < 0.2 and abs(b - 2.0) < 0.2
    assert abs(runs["diffautodiff"]["dw"] - runs["JAX"]["dw"]).max() < 1e-12


def test_softmax_classification_runs(tmp_path):
    out = tmp_path / "results.png"
    runs = softmax_classification.main(out)
    assert out.exists()
    assert runs["diffautodiff"]["accuracy"][-1] > 0.85
    error = softmax_classification.grad_error(runs["diffautodiff"], runs["JAX"])
    assert error.max() < 1e-12


def test_gradient_accuracy_runs(tmp_path):
    out = tmp_path / "results.png"
    rows, sweeps = gradient_accuracy.main(out)
    assert out.exists()
    assert max(row["vs_jax"] for row in rows) < 1e-12
    assert max(row["vs_fd"] for row in rows) < 1e-7
    for errors in sweeps.values():
        best_eps = gradient_accuracy.SWEEP_EPS[errors.argmin()]
        assert 1e-7 < best_eps < 1e-3  # the U-shape bottoms out near the checkers' step
