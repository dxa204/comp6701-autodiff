# MNIST classification: diffautodiff vs JAX

Classifies handwritten digits from MNIST using a two layer MLP with 784 (26x26) input features, 64 hidden neurons with ReLU activation, and 10 output classes.

The model is trained with cross entropy and batch SGD (10 epochs, batch size 32, learning rate 0.05). The 60,000 training images are split into 55,000 training and 5,000 validation images using a random seed 42.

The forward pass uses diffautodiff operations only:

```python
hidden = (x @ W1 + b1).relu()
logits = hidden @ W2 + b2
```

Cross entropy is calculated using log softmax:

```python
targets = Tensor(one_hot(labels, logits.shape[1]))
shifted = logits - logits.max(axis=1, keepdims=True)
log_probs = shifted - shifted.exp().sum(axis=1, keepdims=True).log()
loss = -(targets * log_probs).sum(axis=1).mean()
```


The model is trained twice using identical initial weights, training/validation splits, batch orders, and parameters:

| Method | Gradient from |
|---|---|
| diffautodiff | Our `backward()` |
| JAX | `jax.grad` with `jax.nn.log_softmax` and SGD updates |


## Run

```bash
python -m experiments.mnist.train
python -m experiments.mnist.plot
```

The MNIST dataset is downloaded automatically on the first run.

## Result

![Custom autodiff vs JAX](comparison.png)

| Method | Final train loss | Validation loss | Validation accuracy |
|---|---:|---:|---:|
| diffautodiff | 0.0729 | 0.1115 | 97.06% |
| JAX | 0.0729 | 0.1115 | 97.06% |

- Both implementations reach the same training loss and validation accuracy. 
- The training and validation curves overlap across all nine epochs.
- Validation accuracy increases from 91.98% to 97.06%.
- The matching learning curves provide proof of consistent SGD training. 
- JAX uses JIT compilation for training updates. 

The 10,000 images MNIST test dataset is kept separate and is not used for training or validation.
