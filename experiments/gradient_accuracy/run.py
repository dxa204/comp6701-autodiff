"""How accurate are diffautodiff's gradients?

1. For every case in the correctness and op tests, measure the relative error
   of diffautodiff's gradient against JAX's and against finite differences.
2. For a few cases, sweep the finite-difference step size and show why the
   checkers use eps = 1e-6: too large and the approximation is wrong, too small
   and floating-point rounding takes over.

Error is max |ours - reference| / max(max |reference|, 1), over all inputs:
relative when the gradient is large, absolute when it is near zero (x/x has
a gradient of exactly 0, where a purely relative error is meaningless).

Run from the repo root:
    python -m experiments.gradient_accuracy.run
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tests.gradcheck import as_float64, finite_difference_grads, jax_grads, our_grads
from tests.test_correctness import BROADCASTING, REPEATED_USE, SHARED_PARAMETERS
from tests.test_ops import COMBINED, MATMUL, REDUCTIONS, SHAPE_OPS

GROUPS = {
    "repeated use": REPEATED_USE,
    "shared parameters": SHARED_PARAMETERS,
    "broadcasting": BROADCASTING,
    "matmul": MATMUL,
    "reductions": REDUCTIONS,
    "shape ops": SHAPE_OPS,
    "combined": COMBINED,
}
CHECKER_EPS = 1e-6  # the step gradcheck uses
# Not the linear layer: it is linear in each input, so finite differences are
# exact at any step and only rounding error shows.
SWEEP_CASES = ["diamond", "broadcast then nonlinearity", "log-softmax from max, exp, sum, log",
               "two-layer network with squared loss"]
SWEEP_EPS = np.logspace(-13, -1, 25)
FLOAT64_EPS = np.finfo(np.float64).eps
OUT = Path(__file__).parent / "results.png"


def relative_error(grads, reference):
    diff = max(np.abs(g - r).max() for g, r in zip(grads, reference))
    scale = max(1.0, *(np.abs(r).max() for r in reference))
    return diff / scale


def measure(param):
    """Relative error of our gradient vs JAX and vs finite differences."""
    f, f_jax, inputs = param.values
    inputs = as_float64(inputs)
    ours, weights = our_grads(f, inputs)
    exact = jax_grads(f_jax, inputs, weights)
    numeric = finite_difference_grads(f, inputs, weights, CHECKER_EPS)
    return relative_error(ours, exact), relative_error(ours, numeric)


def sweep(param):
    """Finite-difference error against JAX for each step size."""
    f, f_jax, inputs = param.values
    inputs = as_float64(inputs)
    _, weights = our_grads(f, inputs)
    exact = jax_grads(f_jax, inputs, weights)
    return np.array([relative_error(finite_difference_grads(f, inputs, weights, eps), exact)
                     for eps in SWEEP_EPS])


def plot(rows, sweeps, out):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1.1, 1]})
    floor = 1e-18  # exact agreement (error 0) is drawn at this floor on the log scale

    y = np.arange(len(rows))[::-1]
    vs_jax = np.maximum([r["vs_jax"] for r in rows], floor)
    vs_fd = np.maximum([r["vs_fd"] for r in rows], floor)
    left.scatter(vs_jax, y, s=22, label="vs JAX", zorder=3)
    left.scatter(vs_fd, y, s=22, marker="s", label=f"vs finite differences (eps={CHECKER_EPS:g})", zorder=3)
    left.axvline(FLOAT64_EPS, color="black", lw=0.8, label="float64 epsilon")
    left.set_yticks(y, [f"{r['group']}: {r['case']}" for r in rows], fontsize=7)
    group_starts = [i for i, r in enumerate(rows) if i == 0 or r["group"] != rows[i - 1]["group"]]
    for i in group_starts[1:]:
        left.axhline(y[i] + 0.5, color="grey", lw=0.5, alpha=0.5)
    left.set(xscale="log", xlim=(floor / 10, 1e-4), xlabel="gradient error",
             title="diffautodiff vs references, every test case")
    ticks = [floor, 1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4]
    left.set_xticks(ticks, ["0 (exact)"] + [f"$10^{{{int(np.log10(t))}}}$" for t in ticks[1:]])
    left.set_ylim(-1, len(rows) + 2.5)  # room for the legend above the first case
    left.legend(fontsize=8, loc="upper right")

    for name, errors in sweeps.items():
        right.plot(SWEEP_EPS, errors, "o-", ms=3, lw=1.5, label=name)
    right.plot(SWEEP_EPS, SWEEP_EPS**2, "k--", lw=0.8, label="eps² (approximation error)")
    right.plot(SWEEP_EPS, FLOAT64_EPS / SWEEP_EPS, "k:", lw=0.8, label="float64 epsilon / eps (rounding error)")
    right.axvline(CHECKER_EPS, color="grey", lw=0.8)
    right.annotate(f"gradcheck uses eps={CHECKER_EPS:g}", (CHECKER_EPS, 1e-1), (4e-6, 1e-1), fontsize=8)
    right.set(xscale="log", yscale="log", ylim=(1e-12, 1), xlabel="finite-difference step eps",
              ylabel="error vs JAX", title="Finite differences: choosing the step size")
    right.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(out=OUT):
    rows = []
    for group, params in GROUPS.items():
        for param in params:
            vs_jax, vs_fd = measure(param)
            rows.append({"group": group, "case": param.id, "vs_jax": vs_jax, "vs_fd": vs_fd})

    print(f"{'group':<18} {'cases':>5} {'max error vs JAX':>17} {'max error vs FD':>16}")
    for group in GROUPS:
        in_group = [r for r in rows if r["group"] == group]
        print(f"{group:<18} {len(in_group):5d} {max(r['vs_jax'] for r in in_group):17.2e} "
              f"{max(r['vs_fd'] for r in in_group):16.2e}")
    print(f"{'all':<18} {len(rows):5d} {max(r['vs_jax'] for r in rows):17.2e} "
          f"{max(r['vs_fd'] for r in rows):16.2e}")

    all_cases = {p.id: p for params in GROUPS.values() for p in params}
    sweeps = {name: sweep(all_cases[name]) for name in SWEEP_CASES}
    print("\nbest finite-difference step per case:")
    for name, errors in sweeps.items():
        best = errors.argmin()
        print(f"  {name:<40} eps={SWEEP_EPS[best]:.0e}  error={errors[best]:.1e}")

    plot(rows, sweeps, out)
    print(f"\nSaved plot to {out}")
    return rows, sweeps


if __name__ == "__main__":
    main()
