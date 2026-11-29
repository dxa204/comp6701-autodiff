import numpy as np


def make_eight_vs_rest(images, labels, ratio, seed=0):
    rng = np.random.default_rng(seed)
    y = (labels == 8).astype(int)  # 1 = it's an 8, 0 = not an 8

    eights = np.flatnonzero(y == 1)  # positions of all the 8s
    others = np.flatnonzero(y == 0)  # positions of everything else

    # how many 8s make up ratio of the total
    n_eights = int(ratio / (1 - ratio) * len(others))
    kept = rng.choice(eights, n_eights, replace=False)  # pick that many 8s at random
    keep = np.concatenate([others, kept])
    rng.shuffle(keep)  # mix them so the 8s aren't all at the end
    return images[keep], y[keep]

def make_folds(y, k=5, seed=0):
    rng = np.random.default_rng(seed)
    eights = np.flatnonzero(y == 1)
    rng.shuffle(eights)

    others = np.flatnonzero(y == 0)
    rng.shuffle(others)

    eight_chunks = np.array_split(eights, k)
    other_chunks = np.array_split(others, k)

    return [np.concatenate([eight_chunks[i], other_chunks[i]]) for i in range(k)]