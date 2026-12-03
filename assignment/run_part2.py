"""Part 2: under-fitting and over-fitting on imbalanced 8-vs-rest MNIST.

Four experiments, each repeated on the first 3 of Part 1's stratified folds
(validation = that fold, training data drawn from the other folds):

1. Learning curves: training-set size vs train and validation PR-AUC, at 5% and
   1% positives. Every run gets at least ~4000 SGD steps, so small sets aren't
   just under-trained.
2. Training length: train and validation loss per epoch on 2000 images.
3. Capacity: hidden-layer width, from logistic regression (no hidden layer) up.
4. L2 weight decay: from none to strong.

2-4 use 2000 training images at 5% positives (100 eights), where over-fitting
shows. The MNIST test set is not touched; it is kept for the final model.

Run from the repo root:
    python -m assignment.run_part2
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from assignment.data import make_eight_vs_rest, make_folds
from assignment.metrics import pr_auc, scores
from assignment.models import log_loss, predict_scores, train
from experiments.mnist.data import load_mnist

OUT = Path(__file__).parent / "part2_results.png"

# The report prints this figure about 4 inches wide. Drawing it near that size,
# with small fonts, keeps the text readable in print.
PRINT_STYLE = {"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "legend.title_fontsize": 7}

FOLDS_USED = 3
RATIOS = [0.05, 0.01]
SIZES = [250, 500, 1000, 2000, 4000, 8000, 16000, 32000]
MIN_STEPS = 4000
SMALL_N = 2000
EPOCHS = 60  # for capacity and L2: past the point where training PR-AUC hits 1
LONG_EPOCHS = 150
WIDTHS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]  # 0 = logistic regression
L2S = [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def stratified_subset(pool, y, n, seed):
    """n indices from pool with the same share of 8s as pool."""
    rng = np.random.default_rng(seed)
    pos, neg = pool[y[pool] == 1], pool[y[pool] == 0]
    n_pos = max(1, round(n * len(pos) / len(pool)))
    return np.concatenate([rng.choice(pos, n_pos, replace=False),
                           rng.choice(neg, n - n_pos, replace=False)])


def splits(y, n, seed=0):
    """(fold number, training indices, validation indices) for each fold used."""
    folds = make_folds(y, seed=seed)
    for i in range(FOLDS_USED):
        pool = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
        yield i, stratified_subset(pool, y, n, seed=i), folds[i]


def evaluate(params, x, y):
    s = predict_scores(params, x)
    out = scores(y, (s > 0.5).astype(int))
    out["pr_auc"] = pr_auc(y, s)
    out["loss"] = log_loss(y, s)
    return out


def fit_and_score(x, y, tr, va, seed, **kwargs):
    params = train(x[tr], y[tr], seed=seed, **kwargs)
    return evaluate(params, x[tr], y[tr]), evaluate(params, x[va], y[va])


def summarize(runs):
    """Mean and std over folds for every metric, for train and validation."""
    return {part: {k: (np.mean([r[p][k] for r in runs]), np.std([r[p][k] for r in runs]))
                   for k in runs[0][p]}
            for p, part in enumerate(["train", "val"])}


def learning_curves(data):
    results = {}
    for ratio, (x, y) in data.items():
        results[ratio] = []
        for n in SIZES:
            epochs = max(9, int(np.ceil(MIN_STEPS * 32 / n)))
            runs = [fit_and_score(x, y, tr, va, seed=i, epochs=epochs) for i, tr, va in splits(y, n)]
            results[ratio].append(summarize(runs))
            print(f"  learning curve {ratio:.0%} n={n}: val PR-AUC {results[ratio][-1]['val']['pr_auc'][0]:.3f}")
    return results


def training_length(x, y):
    curves = []
    for i, tr, va in splits(y, SMALL_N):
        history = {"train": [], "val": []}

        def record(epoch, params):
            history["train"].append(evaluate(params, x[tr], y[tr]))
            history["val"].append(evaluate(params, x[va], y[va]))

        train(x[tr], y[tr], epochs=LONG_EPOCHS, seed=i, on_epoch=record)
        curves.append(history)
    return {part: {k: np.mean([[e[k] for e in c[part]] for c in curves], axis=0)
                   for k in curves[0][part][0]}
            for part in ["train", "val"]}


def sweep(x, y, name, values, make_kwargs):
    results = []
    for v in values:
        runs = [fit_and_score(x, y, tr, va, seed=i, epochs=EPOCHS, **make_kwargs(v))
                for i, tr, va in splits(y, SMALL_N)]
        results.append(summarize(runs))
        print(f"  {name}={v}: val PR-AUC {results[-1]['val']['pr_auc'][0]:.3f}, "
              f"val recall {results[-1]['val']['recall'][0]:.3f}")
    return results


def band(ax, xs, stats, key, part, **style):
    mean = np.array([s[part][key][0] for s in stats])
    std = np.array([s[part][key][1] for s in stats])
    line, = ax.plot(xs, mean, **style)
    ax.fill_between(xs, mean - std, mean + std, color=line.get_color(), alpha=0.15, lw=0)


@plt.rc_context(PRINT_STYLE)
def plot(curves, length, widths, l2s, out):
    fig, axes = plt.subplots(2, 2, figsize=(6, 4.6))

    ax = axes[0, 0]
    for ratio, style in zip(RATIOS, ["-", "--"]):
        band(ax, SIZES, curves[ratio], "pr_auc", "train", color="C0", ls=style, marker="o", ms=3,
             label=f"train, {ratio:.0%} 8s")
        band(ax, SIZES, curves[ratio], "pr_auc", "val", color="C1", ls=style, marker="o", ms=3,
             label=f"validation, {ratio:.0%} 8s")
    ax.set(xscale="log", xlabel="training images", ylabel="PR-AUC", ylim=(0, 1.02),
           title="1. Learning curves")
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[0, 1]
    epochs = np.arange(1, LONG_EPOCHS + 1)
    best = int(np.argmin(length["val"]["loss"]))
    ax.plot(epochs, length["train"]["loss"], color="C0", label="train loss")
    ax.plot(epochs, length["val"]["loss"], color="C1", label="validation loss")
    ax.axvline(best + 1, color="grey", lw=0.8, ls=":", label=f"lowest validation loss (epoch {best + 1})")
    # Both y ranges leave room below the lines for the legend.
    ax.set(yscale="log", ylim=(3e-6, 1), xlabel="epoch", ylabel="cross-entropy",
           title=f"2. Training length ({SMALL_N} images)")
    twin = ax.twinx()
    twin.plot(epochs, length["val"]["pr_auc"], color="C2", ls="--", label="validation PR-AUC")
    twin.set(ylabel="validation PR-AUC", ylim=(0.3, 1))
    lines = ax.get_lines()[:3] + twin.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7, loc="lower right")

    ax = axes[1, 0]
    xs = np.arange(len(WIDTHS))
    band(ax, xs, widths, "pr_auc", "train", color="C0", marker="o", ms=3, label="train PR-AUC")
    band(ax, xs, widths, "pr_auc", "val", color="C1", marker="o", ms=3, label="validation PR-AUC")
    band(ax, xs, widths, "recall", "val", color="C3", ls=":", marker="o", ms=3,
         label="validation recall (t = 0.5)")
    ax.set_xticks(xs, ["logistic\nregression"] + [str(w) for w in WIDTHS[1:]], fontsize=7)
    ax.set(xlabel="hidden units", ylim=(0, 1.02), title=f"3. Capacity ({SMALL_N} images, {EPOCHS} epochs)")
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[1, 1]
    xs = np.arange(len(L2S))
    band(ax, xs, l2s, "pr_auc", "train", color="C0", marker="o", ms=3, label="train PR-AUC")
    band(ax, xs, l2s, "pr_auc", "val", color="C1", marker="o", ms=3, label="validation PR-AUC")
    band(ax, xs, l2s, "recall", "val", color="C3", ls=":", marker="o", ms=3,
         label="validation recall (t = 0.5)")
    ax.set_xticks(xs, ["0"] + [f"{v:g}" if v >= 0.01 else f"{v:.0e}".replace("e-0", "e-") for v in L2S[1:]], fontsize=7)
    ax.set(xlabel="L2 weight decay", ylim=(0, 1.02),
           title=f"4. Regularization ({SMALL_N} images, {EPOCHS} epochs)")
    twin = ax.twinx()
    twin.plot(xs, [s["val"]["loss"][0] for s in l2s], color="C2", ls="--", marker="o", ms=3,
              label="validation loss")
    twin.set(ylabel="validation cross-entropy", ylim=(0, 0.16))
    lines = ax.get_lines() + twin.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7, loc="lower left")

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def table(title, labels, stats):
    print(f"\n{title}")
    print(f"{'':>12} {'train PR-AUC':>13} {'val PR-AUC':>11} {'val recall':>11} {'val acc':>8} {'val loss':>9}")
    for label, s in zip(labels, stats):
        print(f"{label:>12} {s['train']['pr_auc'][0]:13.3f} {s['val']['pr_auc'][0]:11.3f} "
              f"{s['val']['recall'][0]:11.3f} {s['val']['accuracy'][0]:8.4f} {s['val']['loss'][0]:9.4f}")


def main(out=OUT):
    X_train, y_train, _, _ = load_mnist()
    data = {ratio: make_eight_vs_rest(X_train, y_train, ratio) for ratio in RATIOS}
    x, y = data[0.05]

    print("1. learning curves")
    curves = learning_curves(data)
    print("2. training length")
    length = training_length(x, y)
    print("3. capacity")
    widths = sweep(x, y, "hidden", WIDTHS, lambda w: {"hidden": (w,) if w else ()})
    print("4. L2")
    l2s = sweep(x, y, "l2", L2S, lambda v: {"l2": v})

    for ratio in RATIOS:
        table(f"Learning curve, {ratio:.0%} 8s", [f"n={n}" for n in SIZES], curves[ratio])
    best = int(np.argmin(length["val"]["loss"]))
    print(f"\nTraining length: validation loss lowest at epoch {best + 1} "
          f"({length['val']['loss'][best]:.4f}), {length['val']['loss'][-1]:.4f} at epoch {LONG_EPOCHS}; "
          f"validation PR-AUC {length['val']['pr_auc'][best]:.3f} -> {length['val']['pr_auc'][-1]:.3f}")
    table("Capacity", ["LR"] + [f"width {w}" for w in WIDTHS[1:]], widths)
    table("L2 weight decay", [f"l2={v:g}" for v in L2S], l2s)

    plot(curves, length, widths, l2s, out)
    print(f"\nSaved plot to {out}")
    return curves, length, widths, l2s


if __name__ == "__main__":
    main()
