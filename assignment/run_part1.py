import numpy as np

from experiments.mnist.data import load_mnist
from assignment.data import make_eight_vs_rest, make_folds
from assignment.metrics import scores, pr_auc
from diffautodiff import Tensor
from experiments.mnist.model import MLP
from experiments.mnist.loss import cross_entropy
from experiments.mnist.train import EPOCHS, BATCH_SIZE, LEARNING_RATE, SEED


def always_not_8(images):
    return np.zeros(len(images), dtype=int)


def make_model(seed=SEED):
    model = MLP(seed=seed)
    rng = np.random.default_rng(seed)
    model.W2 = Tensor(
        rng.standard_normal((64, 2)) * np.sqrt(2.0 / 64)
    )  # 64 hidden → 2 outputs
    model.b2 = Tensor(np.zeros(2))
    return model


def train_mlp(X, y, seed=SEED):
    model = make_model(seed)
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X))  # new shuffle every epoch
        for start in range(0, len(X), BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]  # one batch of 32
            for p in model.parameters():
                p.zero_grad()  # clear old gradients
            loss = cross_entropy(model.forward(Tensor(X[idx])), y[idx])
            loss.backward()  # diffautodiff computes gradients
            for p in model.parameters():
                p.data -= LEARNING_RATE * p.grad  # take a step downhill
    return model


def predict_mlp(model, X):
    logits = model.forward(Tensor(X)).data
    score = 1 / (1 + np.exp(logits[:, 0] - logits[:, 1]))  # chance it's an 8, 0 to 1
    pred = (score > 0.5).astype(int)  # yes/no with a 0.5 cutoff
    return pred, score


def run(X_train, y_train, ratio):
    X, y = make_eight_vs_rest(X_train, y_train, ratio=ratio)
    folds = make_folds(y)

    baseline_results = []
    mlp_results = []
    for i in range(len(folds)):
        val = folds[i]  # positions in this fold
        train = np.concatenate([folds[j] for j in range(len(folds)) if j != i])

        # baseline: always says "not 8"
        pred = always_not_8(X[val])
        s = scores(y[val], pred)
        s["pr_auc"] = pr_auc(y[val], pred.astype(float))
        baseline_results.append(s)

        # MLP: train on the other 4 folds, check on this one
        model = train_mlp(X[train], y[train])
        pred, score = predict_mlp(model, X[val])
        s = scores(y[val], pred)
        s["pr_auc"] = pr_auc(y[val], score)
        mlp_results.append(s)

        print(f"fold {i + 1}/{len(folds)} done")

    for label, results in [("always not 8", baseline_results), ("MLP", mlp_results)]:
        print(f"{label} (ratio {ratio})")
        for name in results[0]:
            print(f"  {name}: {np.mean([r[name] for r in results]):.4f}")


def main():
    X_train, y_train, _, _ = load_mnist()
    for ratio in [0.05, 0.01]:
        run(X_train, y_train, ratio)


if __name__ == "__main__":
    main()
