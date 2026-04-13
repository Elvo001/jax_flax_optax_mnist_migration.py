import time
from typing import Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorflow as tf
import tensorflow_datasets as tfds
from flax import linen as nn
from flax.training import train_state


# -----------------------------
# 1. Model Definition (Flax)
# -----------------------------
class MLP(nn.Module):
    hidden_dims: Sequence[int]
    num_classes: int

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        x = x.reshape((x.shape[0], -1))  # flatten image
        for dim in self.hidden_dims:
            x = nn.Dense(dim)(x)
            x = nn.relu(x)
        x = nn.Dense(self.num_classes)(x)
        return x


# -----------------------------
# 2. Train State
# -----------------------------
class TrainState(train_state.TrainState):
    pass


# -----------------------------
# 3. Data Loading
# -----------------------------
def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads MNIST from tensorflow_datasets and returns NumPy arrays.
    This is common in migration projects: TF for data input, JAX for modeling/training.
    """
    ds_builder = tfds.builder("mnist")
    ds_builder.download_and_prepare()

    train_ds = tfds.as_numpy(ds_builder.as_dataset(split="train", batch_size=-1))
    test_ds = tfds.as_numpy(ds_builder.as_dataset(split="test", batch_size=-1))

    x_train = train_ds["image"].astype(np.float32) / 255.0
    y_train = train_ds["label"].astype(np.int32)

    x_test = test_ds["image"].astype(np.float32) / 255.0
    y_test = test_ds["label"].astype(np.int32)

    return x_train, y_train, x_test, y_test


def batch_iterator(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple NumPy batch iterator for JAX training loops.
    """
    num_samples = x.shape[0]
    indices = np.arange(num_samples)

    if shuffle:
        np.random.shuffle(indices)

    for start_idx in range(0, num_samples, batch_size):
        batch_idx = indices[start_idx : start_idx + batch_size]
        yield x[batch_idx], y[batch_idx]


# -----------------------------
# 4. Metrics + Loss
# -----------------------------
def compute_loss_and_accuracy(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Computes cross-entropy loss and classification accuracy.
    """
    one_hot = jax.nn.one_hot(labels, num_classes=logits.shape[-1])
    loss = optax.softmax_cross_entropy(logits=logits, labels=one_hot).mean()

    predictions = jnp.argmax(logits, axis=-1)
    accuracy = jnp.mean(predictions == labels)

    return loss, accuracy


# -----------------------------
# 5. Create Train State
# -----------------------------
def create_train_state(
    rng: jax.random.PRNGKey,
    learning_rate: float,
) -> TrainState:
    """
    Initializes model parameters and optimizer.
    """
    model = MLP(hidden_dims=[256, 128], num_classes=10)
    dummy_input = jnp.ones((1, 28, 28, 1), dtype=jnp.float32)

    params = model.init(rng, dummy_input)["params"]
    tx = optax.adam(learning_rate)

    return TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=tx,
    )


# -----------------------------
# 6. Training Step
# -----------------------------
@jax.jit
def train_step(
    state: TrainState,
    batch_x: jnp.ndarray,
    batch_y: jnp.ndarray,
) -> Tuple[TrainState, jnp.ndarray, jnp.ndarray]:
    """
    Single JAX training step.
    JIT compiles for speed.
    """

    def loss_fn(params):
        logits = state.apply_fn({"params": params}, batch_x, training=True)
        loss, accuracy = compute_loss_and_accuracy(logits, batch_y)
        return loss, (accuracy, logits)

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, (accuracy, _)), grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads)

    return state, loss, accuracy


# -----------------------------
# 7. Evaluation Step
# -----------------------------
@jax.jit
def eval_step(
    state: TrainState,
    batch_x: jnp.ndarray,
    batch_y: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Single JAX evaluation step.
    No gradient update.
    """
    logits = state.apply_fn({"params": state.params}, batch_x, training=False)
    loss, accuracy = compute_loss_and_accuracy(logits, batch_y)
    return loss, accuracy


# -----------------------------
# 8. Epoch Training
# -----------------------------
def train_one_epoch(
    state: TrainState,
    x_train: np.ndarray,
    y_train: np.ndarray,
    batch_size: int,
) -> Tuple[TrainState, float, float]:
    train_losses = []
    train_accuracies = []

    for batch_x, batch_y in batch_iterator(x_train, y_train, batch_size, shuffle=True):
        batch_x = jnp.array(batch_x)
        batch_y = jnp.array(batch_y)

        state, loss, accuracy = train_step(state, batch_x, batch_y)
        train_losses.append(float(loss))
        train_accuracies.append(float(accuracy))

    return state, float(np.mean(train_losses)), float(np.mean(train_accuracies))


def evaluate(
    state: TrainState,
    x_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int,
) -> Tuple[float, float]:
    eval_losses = []
    eval_accuracies = []

    for batch_x, batch_y in batch_iterator(x_test, y_test, batch_size, shuffle=False):
        batch_x = jnp.array(batch_x)
        batch_y = jnp.array(batch_y)

        loss, accuracy = eval_step(state, batch_x, batch_y)
        eval_losses.append(float(loss))
        eval_accuracies.append(float(accuracy))

    return float(np.mean(eval_losses)), float(np.mean(eval_accuracies))


# -----------------------------
# 9. Main Training Loop
# -----------------------------
def main():
    # Reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    rng = jax.random.PRNGKey(42)

    # Hyperparameters
    learning_rate = 1e-3
    batch_size = 128
    num_epochs = 5

    # Load data
    print("Loading MNIST...")
    x_train, y_train, x_test, y_test = load_mnist()
    print(f"Train shape: {x_train.shape}, Test shape: {x_test.shape}")

    # Create state
    state = create_train_state(rng, learning_rate)

    print("\nStarting training...\n")
    for epoch in range(1, num_epochs + 1):
        start_time = time.time()

        state, train_loss, train_acc = train_one_epoch(
            state, x_train, y_train, batch_size
        )
        test_loss, test_acc = evaluate(state, x_test, y_test, batch_size)

        epoch_time = time.time() - start_time

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | "
            f"Time: {epoch_time:.2f}s"
        )

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
