import numpy as np

from experiments.mnist.data import load_mnist
from assignment.data import make_eight_vs_rest, make_folds
from assignment.metrics import scores, pr_auc


def always_not_8(images):
    return np.zeros(len(images), dtype=int)


def main():
    X_train, y_train, _, _ = load_mnist()
    X, y = make_eight_vs_rest(X_train, y_train, ratio=0.05)
    folds = make_folds(y)
    results = []
    for i in range(len(folds)):
        val = folds[i]  # positions in this fold
        pred = always_not_8(X[val])
        s = scores(y[val], pred)
        s["pr_auc"] = pr_auc(y[val], pred.astype(float))
        results.append(s)

    for name in results[0]:
        print(name, np.mean([r[name] for r in results]))


if __name__ == "__main__":
    main()
