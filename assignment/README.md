# Assignment: tuning, selection, evaluation, fitting and imbalance

One experiment on one dataset, split into three parts that build on each other:
8-vs-rest MNIST with only a few 8s, scored mainly by PR-AUC. Run everything
from the repo root, with the project's environment (see the main README).

| Part | Topic | Run | Time |
|---|---|---|---|
| 1 | Evaluation setup: data, folds, metrics, baselines | `python -m assignment.run_part1` | ~1 min |
| 2 | Under-fitting and over-fitting | `python -m assignment.run_part2` | ~3 min |
| 3 | Hyperparameter tuning and model selection | `python -m assignment.run_part3` | ~9 min (12 processes) |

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
The gap narrows as data grows (0.989 on training against 0.965 on validation
with 32000 images). At 1% 8s the same number of images holds one fifth as many
8s, and the curve is far lower: 0.035 with 250 images (two 8s) and still only
0.831 with 32000. Accuracy at 1% stays between 0.990 and 0.996 the whole time,
so it hides all of this.
With fewer 8s the model generalizes worse, though the count of 8s is not the
whole story: at 1% with 160 8s (16000 images) validation PR-AUC is 0.726, below
the 0.830 reached at 5% with only 100 8s (2000 images).

**2. Training length.** Training loss keeps falling, by more than 100 times over 150 epochs.
Validation loss is lowest at epoch 35 (0.075) and then climbs back to 0.096:
over-fitting. Validation PR-AUC barely moves after that (0.825 to 0.835), so
the model keeps ranking 8s about as well but grows over-confident in its
probabilities. Over-fitting can show in one metric and not another, which is
why the metric used for stopping and tuning has to be chosen deliberately.

**3. Capacity.** Logistic regression reaches 0.655 on validation. One or two
hidden units do worse than that (0.40 and 0.51), on training data as well
(0.61 and 0.75 against 0.91). These means each include one failed fold, where a
hidden unit outputs zero for every training image and the network predicts no
8s, so networks this narrow under-fit partly because they are hard to train.
From 8 units up the network fits the training
data perfectly, and validation PR-AUC rises to 0.844 at 128 units and
then levels off. Extra width did not cause extra over-fitting here; training
length and the amount of data mattered more.

**4. L2 weight decay.** Small amounts barely change PR-AUC but lower validation
loss from 0.082 to 0.070 at 0.003, probably by curbing the over-confidence
from experiment 2. Too much under-fits: at 0.1, training PR-AUC falls to 0.75 and
validation recall to 0.029, with accuracy 0.951, almost exactly the 0.95 of
the "always not 8" baseline from Part 1. Under imbalance, a model that is
pushed too hard towards simplicity can drift towards predicting the majority
class.

**For Part 3.** Width 16 or more, L2 between 0.001 and 0.01, and the number of
epochs are the knobs worth tuning, with early stopping on validation PR-AUC
rather than loss, since experiment 2 shows the two can disagree.
Recall at the default 0.5 threshold stays around 0.69 even where PR-AUC is
0.83, so the decision threshold is worth tuning too.

## Part 3: hyperparameter tuning and model selection

![Part 3 results](part3_results.png)

**The procedure.** Random search over 24 of 480 settings: hidden units, L2,
learning rate, and a weight on the 8s (1, 3, 10 or 30), applied either in the
loss (class weights) or by repeating the 8s (oversampling). Epochs come from
early stopping on validation PR-AUC; after choosing a setting, the threshold is
set to the cutoff with the best validation F1. Nested CV scores this whole
procedure: each round tunes on three folds plus one validation fold and scores
on the fifth fold, which tuning never saw. The final model runs the same
procedure on all five folds (training on folds 2-5, validating on fold 1) and is
scored once on the MNIST test set built with the same share of 8s.

| Held-out PR-AUC | Part 1 MLP | Tuned (nested CV) | Final model on test (95% interval) |
|---|---|---|---|
| 5% 8s | 0.972 | 0.979 | 0.988 (0.982-0.993) |
| 1% 8s | 0.876 | 0.901 | 0.914 (0.865-0.956) |

**Findings.** Up-weighting the 8s helps, more as they get rarer: at 1% mean
validation PR-AUC rises from 0.861 unweighted to 0.898 at weight 30, and all 10
nested rounds chose weight 10 or 30. The comparison is not fully controlled,
since the three unweighted settings all drew the smallest learning rate. Class
weights and oversampling come out even (5 rounds each). At 5% three different
settings won the five rounds while the held-out PR-AUC barely moved (standard
deviation 0.002), so nested CV scores the procedure, not one setting. Tuned
beats the Part 1 MLP on held-out PR-AUC in all five rounds at both shares. On
average the winner's validation score is above its held-out score (0.981 vs
0.979 at 5%, 0.916 vs 0.901 at 1%), as selection bias predicts, but at 1% that
rests on one round (0.930 vs 0.845); in three of the five rounds the held-out
score was higher. With about 109 8s per fold, validation scores are too noisy
to measure the optimism. The tuned threshold lifts F1 at 5% (0.927 to 0.937)
but not at 1%, where it can't be set reliably. On the test set (91 8s at 1%)
the two models' intervals overlap, which says little because both are scored
on the same images, and F1 at the chosen threshold ties Part 1's MLP (0.851 vs
0.857).

`tests/test_part3.py` checks that class weight w gives exactly the loss and
gradients of repeating each 8 w times, and that the threshold maximizes F1.
