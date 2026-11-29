# Assignment: tuning, selection, evaluation, fitting and imbalance

One experiment on one dataset, split into three parts that build on each other:
8-vs-rest MNIST with only a few 8s, scored mainly by PR-AUC. Run everything
from the repo root, with the project's environment (see the main README).

| Part | Topic | Run | Time |
|---|---|---|---|
| 1 | Evaluation setup: data, folds, metrics, baselines | `python -m assignment.run_part1` | ~1 min |
| 2 | Under-fitting and over-fitting | `python -m assignment.run_part2` | ~3 min |
| 3 | Hyperparameter tuning and model selection | to come | |

| File | Contents |
|---|---|
| `data.py` | 8-vs-rest relabelling at a chosen share of 8s, stratified k-fold split |
| `metrics.py` | Accuracy, precision, recall, F1, PR-AUC (NumPy only) |
| `models.py` | Logistic regression or MLP of any width, trained with diffautodiff; optional L2 |

The MNIST test set is not used by Parts 1 and 2. It is kept for the final model
in Part 3.

## Part 2: under-fitting and over-fitting

![Part 2 results](part2_results.png)

Every point is the mean over the first 3 of Part 1's folds (validation = that
fold, training images drawn from the other four, keeping the share of 8s);
shaded bands are one standard deviation. Experiments 2-4 use 2000 training
images at 5% 8s, i.e. only 100 eights, which is where over-fitting shows.

**1. Learning curves.** With 250 images the network scores a perfect 1.000 PR-AUC
on its training data but 0.493 on validation: it memorizes instead of learning.
The gap closes as data grows (0.965 on validation with 32000 images). At 1% 8s
the same number of images holds five times fewer 8s, and the curve is far
lower: 0.035 with 250 images (two 8s) and still only 0.831 with
32000. Accuracy stays at 0.99 or above the whole time, so it hides all of this.
With imbalance, what limits the model is the number of minority examples, not
the number of images.

**2. Training length.** Training loss keeps falling, by more than 100 times over 150 epochs.
Validation loss is lowest at epoch 35 (0.075) and then climbs back to 0.096:
over-fitting. Validation PR-AUC barely moves after that (0.825 to 0.835), so
the model keeps ranking 8s about as well but grows over-confident in its
probabilities. Over-fitting can show in one metric and not another, which is
why the metric used for stopping and tuning has to be chosen deliberately.

**3. Capacity.** Logistic regression reaches 0.655 on validation. One or two
hidden units do worse than that (0.40 and 0.51): the layer is a bottleneck and
the model under-fits, and on some folds it nearly stops predicting 8s at all
(recall around 0.35, with wide spread). From 4 units up the network fits the
training data perfectly, and validation PR-AUC rises to 0.844 at 128 units and
then levels off. Extra width did not cause extra over-fitting here; training
length and the amount of data mattered more.

**4. L2 weight decay.** Small amounts barely change PR-AUC but lower validation
loss from 0.082 to 0.070 at 0.003, by curbing the over-confidence from
experiment 2. Too much under-fits: at 0.1, training PR-AUC falls to 0.75 and
validation recall to 0.029, with accuracy 0.951, almost exactly the 0.95 of
the "always not 8" baseline from Part 1. Under imbalance, a model that is
pushed too hard towards simplicity drifts towards predicting the majority class.

**For Part 3.** Width 16 or more, L2 between 0.001 and 0.01, and the number of
epochs are the knobs worth tuning, with early stopping on validation loss.
Recall at the default 0.5 threshold stays around 0.69 even where PR-AUC is
0.83, so the decision threshold is worth tuning too.
