"""Figures sized for the report, built from the experiments' own functions.

Run from the repo root:
    python -m report.make_figures
"""

from pathlib import Path

import matplotlib.pyplot as plt

from experiments.gradient_accuracy import run as gradient_accuracy

OUT = Path(__file__).parent / "figures"
SHORT_NAMES = {
    "diamond": "diamond",
    "broadcast then nonlinearity": "broadcast + exp",
    "log-softmax from max, exp, sum, log": "log-softmax",
    "two-layer network with squared loss": "two-layer network",
}


def fd_step_sweep(out):
    """Finite-difference error against JAX as the step size changes."""
    cases = {p.id: p for params in gradient_accuracy.GROUPS.values() for p in params}
    eps = gradient_accuracy.SWEEP_EPS
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for name in gradient_accuracy.SWEEP_CASES:
        ax.plot(eps, gradient_accuracy.sweep(cases[name]), "o-", ms=2.5, lw=1.2, label=SHORT_NAMES[name])
    ax.plot(eps, eps**2, "k--", lw=0.8, label=r"$h^2$ (approximation)")
    ax.plot(eps, gradient_accuracy.FLOAT64_EPS / eps, "k:", lw=0.8, label=r"$\epsilon_{\mathrm{mach}}/h$ (rounding)")
    ax.axvline(gradient_accuracy.CHECKER_EPS, color="grey", lw=0.8)
    ax.text(gradient_accuracy.CHECKER_EPS * 0.8, 3e-12, "our checker", fontsize=7, color="grey", ha="right")
    ax.set(xscale="log", yscale="log", ylim=(1e-12, 1), xlabel="finite-difference step $h$",
           ylabel="error vs JAX")
    ax.legend(fontsize=6.5, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    fd_step_sweep(OUT / "fd_step_sweep.png")
    print(f"Saved figures to {OUT}")


if __name__ == "__main__":
    main()
