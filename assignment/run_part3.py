"""Part 3: hyperparameter tuning, model selection and the final test score.

The tuning procedure, run on a training set and a validation set:
  random search over N_CONFIGS settings (hidden width, L2, learning rate, and
  how much and how the 8s are up-weighted). Each setting is trained with early
  stopping on validation PR-AUC; the best one is kept, and its decision
  threshold is set to the cutoff with the highest validation F1.

Nested cross-validation measures how well the whole procedure works: for each
of Part 1's 5 folds, tune with the next fold as validation and the other three
as training, then score on the fold itself, which tuning never saw. Finally the
procedure is run on all five folds (fold 1 as validation) to pick the final
model, which is scored once on the untouched MNIST test set, built with the
same share of 8s. Everything is done at 5% and at 1% 8s; Part 1's untuned MLP
is trained on the same data for comparison.

Run from the repo root:
    python -m assignment.run_part3
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from assignment.data import make_eight_vs_rest, make_folds
from assignment.metrics import pr_auc, scores
from assignment.models import forward, init_params, predict_scores, train
from diffautodiff import Tensor
from experiments.mnist.data import load_mnist
from experiments.utils import one_hot

OUT = Path(__file__).parent / "part3_results.png"

# The report prints this figure about 4 inches wide. Drawing it near that size,
# with small fonts, keeps the text readable in print.
PRINT_STYLE = {"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "legend.title_fontsize": 7}

RATIOS = [0.05, 0.01]
K = 5
SPACE = {
    "hidden": [16, 32, 64, 128],
    "l2": [0.0, 1e-4, 3e-4, 1e-3, 3e-3],
    "lr": [0.02, 0.05, 0.1],
    "balance": ["weight", "oversample"],
    "pos_weight": [1, 3, 10, 30],  # 1 = the 8s are not up-weighted at all
}
N_CONFIGS = 24
MAX_EPOCHS, PATIENCE, BATCH_SIZE = 30, 5, 32
N_BOOT = 2000


def sample_configs(n=N_CONFIGS, seed=0):
    rng = np.random.default_rng(seed)
    return [{k: v[rng.integers(len(v))] for k, v in SPACE.items()} for _ in range(n)]


def describe(c):
    how = "unweighted" if c["pos_weight"] == 1 else f"{c['balance']} x{c['pos_weight']}"
    return f"{c['hidden']} hidden, L2 {c['l2']:g}, lr {c['lr']:g}, {how}"


def weighted_cross_entropy(logits, y, w):
    """Cross-entropy where example i counts w[i] times; equals the plain mean when w is all ones."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
    return -(Tensor(one_hot(y, 2) * (w / w.sum())[:, None]) * log_probs).sum()


def fit(x, y, x_val, y_val, hidden, l2, lr, balance, pos_weight, seed=0):
    """Minibatch SGD with early stopping on validation PR-AUC.

    The 8s are up-weighted pos_weight times, either in the loss ("weight") or by
    repeating them in the training set ("oversample").
    Returns (best parameters, best epoch, best validation PR-AUC).
    """
    if balance == "oversample":
        keep = np.concatenate([np.arange(len(y)), np.repeat(np.flatnonzero(y), pos_weight - 1)])
        x, y, w = x[keep], y[keep], np.ones(len(keep))
    else:
        w = np.where(y == 1, float(pos_weight), 1.0)
    params = init_params((hidden,), seed)
    rng = np.random.default_rng(seed)
    best = (None, 0, -1.0)
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            for p in params:
                p.zero_grad()
            weighted_cross_entropy(forward(params, x[idx]), y[idx], w[idx]).backward()
            for p in params:
                p.data -= lr * (p.grad + (l2 * p.data if p.ndim == 2 else 0.0))
        score = pr_auc(y_val, predict_scores(params, x_val))
        if score > best[2]:
            best = ([Tensor(p.data.copy()) for p in params], epoch, score)
        elif epoch - best[1] >= PATIENCE:
            break
    return best


def best_threshold(y, s):
    """Cutoff with the highest F1 when an 8 is predicted for s > cutoff.

    Cutting after the k highest scores gives F1 = 2 TP / (k + number of 8s); the
    cutoff is put halfway to the next score, and never inside a run of ties.
    """
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    f1 = 2 * np.cumsum(y[order]) / (np.arange(1, len(y) + 1) + y.sum())
    f1[:-1][s_sorted[1:] == s_sorted[:-1]] = -1
    k = int(np.argmax(f1))
    return float((s_sorted[k] + np.append(s_sorted[1:], -1.0)[k]) / 2)


def tune(x, y, tr, va, configs):
    """The full procedure: random search, pick the best setting, set its threshold."""
    runs = [fit(x[tr], y[tr], x[va], y[va], seed=i, **c) for i, c in enumerate(configs)]
    best = int(np.argmax([r[2] for r in runs]))
    params = runs[best][0]
    return {"val_pr_auc": [r[2] for r in runs], "epochs": [r[1] for r in runs], "best": best,
            "params": params, "threshold": best_threshold(y[va], predict_scores(params, x[va]))}


def evaluate(y, s, threshold):
    return {"pr_auc": pr_auc(y, s), **scores(y, (s > threshold).astype(int))}


def run_job(ratio, outer):
    """Tune and score on one held-out set: Part 1 fold `outer`, or the MNIST test set if None."""
    X_train, y_train, X_test, y_test = load_mnist()
    x, y = make_eight_vs_rest(X_train, y_train, ratio)
    folds = make_folds(y, K)
    if outer is None:
        va, rest = 0, range(1, K)
        x_out, y_out = make_eight_vs_rest(X_test, y_test, ratio)
    else:
        va, rest = (outer + 1) % K, [j for j in range(K) if j not in (outer, (outer + 1) % K)]
        x_out, y_out = x[folds[outer]], y[folds[outer]]
    tr = np.concatenate([folds[j] for j in rest])

    t = tune(x, y, tr, folds[va], sample_configs())
    s_tuned = predict_scores(t.pop("params"), x_out)
    # Part 1's untuned MLP needs no validation data, so it trains on both
    both = np.concatenate([tr, folds[va]])
    s_default = predict_scores(train(x[both], y[both]), x_out)
    return {**t, "ratio": ratio, "outer": outer, "y": y_out, "s_tuned": s_tuned, "s_default": s_default,
            "tuned": evaluate(y_out, s_tuned, t["threshold"]),
            "tuned@0.5": evaluate(y_out, s_tuned, 0.5),
            "default": evaluate(y_out, s_default, 0.5)}


def bootstrap_pr_auc(y, s, n=N_BOOT, seed=0):
    """95% interval for PR-AUC, resampling 8s and non-8s separately so the share stays fixed."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    stats = [pr_auc(y[i], s[i]) for i in
             (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n))]
    return np.percentile(stats, [2.5, 97.5])


def pr_curve(y, s):
    order = np.argsort(-s, kind="stable")
    hits = np.cumsum(y[order])
    return hits / y.sum(), hits / np.arange(1, len(y) + 1)


def report(results):
    configs = sample_configs()
    for ratio in RATIOS:
        nested = [r for r in results if r["ratio"] == ratio and r["outer"] is not None]
        final = next(r for r in results if r["ratio"] == ratio and r["outer"] is None)
        print(f"\n===== {ratio:.0%} 8s =====")
        print("Nested CV, per outer fold: chosen setting, inner PR-AUC -> held-out PR-AUC, threshold "
              "(Part 1 MLP's held-out PR-AUC)")
        for r in nested:
            print(f"  fold {r['outer'] + 1}: {describe(configs[r['best']])}, {r['epochs'][r['best']]} epochs; "
                  f"{r['val_pr_auc'][r['best']]:.3f} -> {r['tuned']['pr_auc']:.3f}, t={r['threshold']:.3f} "
                  f"(Part 1 MLP {r['default']['pr_auc']:.3f})")
        print(f"  {'mean over folds':<22}{'PR-AUC':>8}{'precision':>10}{'recall':>8}{'F1':>7}")
        for key, label in [("default", "Part 1 MLP, t=0.5"), ("tuned@0.5", "tuned, t=0.5"),
                           ("tuned", "tuned, tuned t")]:
            m = {k: (np.mean([r[key][k] for r in nested]), np.std([r[key][k] for r in nested]))
                 for k in ["pr_auc", "precision", "recall", "f1"]}
            print(f"  {label:<22}" + "".join(f"{m[k][0]:>{w}.3f}" for k, w in
                                             [("pr_auc", 8), ("precision", 10), ("recall", 8), ("f1", 7)])
                  + f"   (PR-AUC std {m['pr_auc'][1]:.3f})")
        val = np.mean([r["val_pr_auc"] for r in nested], axis=0)
        for w in SPACE["pos_weight"]:
            group = [v for v, c in zip(val, configs) if c["pos_weight"] == w]
            print(f"  search, weight on 8s x{w:<2}: {len(group)} settings, inner PR-AUC "
                  f"mean {np.mean(group):.3f}, best {np.max(group):.3f}")
        inner = np.mean([r["val_pr_auc"][r["best"]] for r in nested])
        print(f"  best inner validation PR-AUC {inner:.3f} vs held-out {np.mean([r['tuned']['pr_auc'] for r in nested]):.3f}")

        print(f"Final model: {describe(configs[final['best']])}, {final['epochs'][final['best']]} epochs, "
              f"threshold {final['threshold']:.3f}; test set has {int(final['y'].sum())} 8s in {len(final['y'])}")
        for key, s in [("default", "s_default"), ("tuned@0.5", "s_tuned"), ("tuned", "s_tuned")]:
            lo, hi = bootstrap_pr_auc(final["y"], final[s])
            e = final[key]
            print(f"  test {key:<10} PR-AUC {e['pr_auc']:.3f} [{lo:.3f}, {hi:.3f}]  precision {e['precision']:.3f}  "
                  f"recall {e['recall']:.3f}  F1 {e['f1']:.3f}  accuracy {e['accuracy']:.4f}")


@plt.rc_context(PRINT_STYLE)
def plot(results, out):
    configs = sample_configs()
    fig, axes = plt.subplots(2, 2, figsize=(6, 5))
    styles = {"unweighted": ("C7", "o"), "weight": ("C0", "s"), "oversample": ("C3", "^")}

    for ax, ratio in zip(axes[0], RATIOS):
        nested = [r for r in results if r["ratio"] == ratio and r["outer"] is not None]
        val = np.mean([r["val_pr_auc"] for r in nested], axis=0)
        jitter = np.random.default_rng(0).uniform(-0.08, 0.08, len(configs))
        for name, (color, marker) in styles.items():
            pick = [i for i, c in enumerate(configs)
                    if (c["pos_weight"] == 1) == (name == "unweighted") and (name == "unweighted" or c["balance"] == name)]
            ax.scatter(np.log10([configs[i]["pos_weight"] for i in pick]) + jitter[pick], val[pick],
                       color=color, marker=marker, s=[configs[i]["hidden"] / 4 + 6 for i in pick],
                       alpha=0.8, label=name)
        ax.set_xticks(np.log10(SPACE["pos_weight"]), [str(w) for w in SPACE["pos_weight"]])
        ax.set(xlabel="weight on the 8s", ylabel="mean inner validation PR-AUC",
               title=f"{'12'[RATIOS.index(ratio)]}. Random search, {ratio:.0%} 8s ({N_CONFIGS} settings)")
        # Leave room above the points for the legend.
        lo, hi = val.min(), val.max()
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.45 * (hi - lo))
        legend = ax.legend(loc="upper center", ncol=3, title="marker size = hidden units", fontsize=6.5,
                           columnspacing=0.6, handletextpad=0.1)
        for handle in legend.legend_handles:
            handle.set_sizes([15])

    ax = axes[1, 0]
    keys = [("default", "Part 1 MLP, t = 0.5"), ("tuned@0.5", "tuned, t = 0.5"), ("tuned", "tuned, tuned t")]
    metrics = ["pr_auc", "precision", "recall", "f1"]
    width = 0.8 / (len(keys) * len(RATIOS))
    for g, ratio in enumerate(RATIOS):
        nested = [r for r in results if r["ratio"] == ratio and r["outer"] is not None]
        for j, (key, label) in enumerate(keys):
            vals = np.array([[r[key][m] for m in metrics] for r in nested])
            pos = np.arange(len(metrics)) - 0.4 + (g * len(keys) + j + 0.5) * width
            ax.bar(pos, vals.mean(0), width, yerr=vals.std(0), color=f"C{j}", alpha=1 if g == 0 else 0.5,
                   hatch=None if g == 0 else "//", label=f"{label}, {ratio:.0%}", capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(np.arange(len(metrics)), ["PR-AUC", "precision", "recall", "F1"], fontsize=7)
    ax.set(ylim=(0.6, 1.0), ylabel="held-out score (mean over 5 outer folds)", title="3. Nested CV: what tuning buys")
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1), columnspacing=0.8)

    ax = axes[1, 1]
    for ratio, ls in zip(RATIOS, ["-", "--"]):
        final = next(r for r in results if r["ratio"] == ratio and r["outer"] is None)
        y = final["y"]
        for key, s, color in [("default", "s_default", "C0"), ("tuned", "s_tuned", "C2")]:
            rec, prec = pr_curve(y, final[s])
            ax.plot(rec, prec, color=color, ls=ls, lw=1.2,
                    label=f"{'Part 1 MLP' if key == 'default' else 'final model'}, {ratio:.0%} (PR-AUC {final[key]['pr_auc']:.3f})")
            e = final[key]
            ax.plot(e["recall"], e["precision"], color=color, marker="o" if key == "default" else "*",
                    ms=7 if key == "default" else 11, mec="k", mew=0.6)
    ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1.01), ylim=(0, 1.02),
           title="4. Test set (dot: t = 0.5, star: tuned t)")
    ax.legend(fontsize=7, loc="lower left")

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(out=OUT):
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker process
    jobs = [(ratio, outer) for ratio in RATIOS for outer in [*range(K), None]]
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count())) as pool:
        results = list(pool.map(run_job, *zip(*jobs)))
    report(results)
    plot(results, out)
    print(f"\nSaved plot to {out}")
    return results


if __name__ == "__main__":
    main()
