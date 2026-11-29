import numpy as np


def scores(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))  # said 8, was 8
    fp = np.sum((y_pred == 1) & (y_true == 0))  # said 8, wasn't
    fn = np.sum((y_pred == 0) & (y_true == 1))  # said not 8, was 8
    tn = np.sum((y_pred == 0) & (y_true == 0))  # said not 8, wasn't

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def pr_auc(y_true, y_score):
    if y_true.sum() == 0:
        return 0.0
    order = np.argsort(-y_score)  # sort by score, descending
    y_sorted = y_true[order]
    hits = np.cumsum(y_sorted)
    picked = np.arange(1, len(y_sorted) + 1)
    precision = hits / picked
    return float(
        precision[y_sorted == 1].mean()
    )  # average precision at the points where we picked an 8
