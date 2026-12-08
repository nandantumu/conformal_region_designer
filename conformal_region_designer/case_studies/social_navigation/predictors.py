import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training import train_state
from flax import serialization
import optax
import numpy as np
import pickle
from pathlib import Path
from typing import Tuple, Dict, Any
from .sim import collect_training_data


class SingleAgentLSTMPredictor(nn.Module):
    """Predict Agent 0's position given a sequence of agent states."""

    hidden_dim: int = 128
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, training: bool = False):
        # x shape: (batch, seq_len, 34)
        # 34 = 6 (ego) + 4*7 (others relative)

        # Use nn.RNN which properly handles scanning over sequences
        lstm = nn.RNN(nn.LSTMCell(features=self.hidden_dim))

        # Run LSTM over the sequence - returns (batch, seq_len, hidden_dim)
        outputs = lstm(x)

        # Take the last timestep output
        last = outputs[:, -1, :]

        last = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(last)
        last = nn.Dense(self.hidden_dim)(last)
        last = nn.relu(last)
        last = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(last)
        return nn.Dense(2)(last)


def create_train_state(
    rng: jax.random.PRNGKey,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    input_dim: int = 34,
    sequence_length: int = 1,
) -> train_state.TrainState:
    """Create initial training state"""
    model = SingleAgentLSTMPredictor()

    # Initialize with dummy input
    dummy_input = jnp.ones((1, sequence_length, input_dim))
    params = model.init(rng, dummy_input, training=False)

    # AdamW optimizer with weight decay
    tx = optax.adamw(learning_rate=learning_rate, weight_decay=weight_decay)

    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)


@jax.jit
def train_step(
    state: train_state.TrainState,
    batch: Dict[str, jnp.ndarray],
    dropout_rng: jax.random.PRNGKey,
) -> Tuple[train_state.TrainState, float]:
    """Single training step"""

    def loss_fn(params):
        predictions = state.apply_fn(
            params, batch["X"], training=True, rngs={"dropout": dropout_rng}
        )
        # MSE loss
        loss = jnp.mean((predictions - batch["Y"]) ** 2)
        return loss

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)

    return state, loss


def train_epoch(
    state: train_state.TrainState,
    X_batches: jnp.ndarray,
    Y_batches: jnp.ndarray,
    dropout_rng: jax.random.PRNGKey,
) -> Tuple[train_state.TrainState, float]:
    """Run one training epoch over pre-batched data."""
    n_batches = X_batches.shape[0]
    dropout_keys = jax.random.split(dropout_rng, n_batches)

    total_loss = 0.0
    for i in range(n_batches):
        batch = {"X": X_batches[i], "Y": Y_batches[i]}
        state, loss = train_step(state, batch, dropout_keys[i])
        total_loss += loss

    return state, total_loss / n_batches


@jax.jit
def eval_step(state: train_state.TrainState, batch: Dict[str, jnp.ndarray]) -> float:
    """Single evaluation step"""
    predictions = state.apply_fn(state.params, batch["X"], training=False)
    loss = jnp.mean((predictions - batch["Y"]) ** 2)
    return loss


def generate_training_data(
    n_episodes: int, steps_per_episode: int, cooperation_radius: float,
    tau: int, sequence_length: int, seed: int
) -> Dict[str, np.ndarray]:
    """Generate the paper's simulation data and deterministic training split."""
    X, Y = collect_training_data(
        n_episodes=n_episodes, steps_per_episode=steps_per_episode,
        cooperation_radius=cooperation_radius, tau=tau, sequence_length=sequence_length,
    )
    indices = np.random.RandomState(seed).permutation(len(X))
    split = int(0.8 * len(X))
    train_idx, val_idx = indices[:split], indices[split:]
    return {
        "X_train": X, "Y_train": Y,
        "X_train_split": X[train_idx], "Y_train_split": Y[train_idx],
        "X_val": X[val_idx], "Y_val": Y[val_idx],
        "train_idx": train_idx, "val_idx": val_idx,
    }


def train_predictor(
    save_dir: str = "navigation_predictor",
    n_episodes: int = 400,
    steps_per_episode: int = 200,
    cooperation_radius: float = 2.0,
    tau: int = 5,
    sequence_length: int = 10,
    n_epochs: int = 200,
    batch_size: int = 512,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-5,
    seed: int = 42,
) -> Tuple[train_state.TrainState, Dict[str, Any]]:
    """
    Train predictor and save model + training data

    Returns:
        state: Trained model state
        metadata: Dictionary with training info and data
    """

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # ========================================================================
    # 1. Collect Training Data
    # ========================================================================
    print("=" * 70)
    print("COLLECTING TRAINING DATA")
    print("=" * 70)
    print(f"Episodes: {n_episodes}")
    print(f"Steps per episode: {steps_per_episode}")
    print(f"Cooperation radius: {cooperation_radius}m")
    print(f"Prediction horizon (tau): {tau} steps")

    training_data = generate_training_data(
        n_episodes, steps_per_episode, cooperation_radius, tau, sequence_length, seed
    )
    X_train = training_data["X_train"]
    Y_train = training_data["Y_train"]
    X_train_split = training_data["X_train_split"]
    Y_train_split = training_data["Y_train_split"]
    X_val = training_data["X_val"]
    Y_val = training_data["Y_val"]

    print(f"\nTrain samples: {len(X_train_split)}")
    print(f"Val samples: {len(X_val)}")

    # Convert to JAX arrays
    X_train_jax = jnp.array(X_train_split)
    Y_train_jax = jnp.array(Y_train_split)
    X_val_jax = jnp.array(X_val)
    Y_val_jax = jnp.array(Y_val)

    # ========================================================================
    # 3. Initialize Model
    # ========================================================================
    print("\n" + "=" * 70)
    print("INITIALIZING MODEL")
    print("=" * 70)

    rng = jax.random.PRNGKey(seed)
    rng, init_rng = jax.random.split(rng)

    state = create_train_state(
        init_rng,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        input_dim=X_train.shape[-1],
        sequence_length=X_train.shape[1] if X_train.ndim == 3 else 1,
    )

    # Count parameters
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    print(f"Model parameters: {n_params:,}")

    # ========================================================================
    # 4. Training Loop
    # ========================================================================
    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    n_batches = len(X_train_split) // batch_size
    best_val_loss = float("inf")
    best_state = None
    train_losses = []
    val_losses = []

    for epoch in range(n_epochs):
        rng, dropout_rng = jax.random.split(rng)

        # Shuffle training data
        rng, shuffle_rng = jax.random.split(rng)
        perm = jax.random.permutation(shuffle_rng, len(X_train_split))
        X_train_shuffled = X_train_jax[perm]
        Y_train_shuffled = Y_train_jax[perm]

        # Drop tail if not divisible, reshape to (n_batches, batch_size, ...)
        X_batches = X_train_shuffled[: n_batches * batch_size].reshape(
            n_batches, batch_size, *X_train.shape[1:]
        )
        Y_batches = Y_train_shuffled[: n_batches * batch_size].reshape(
            n_batches, batch_size, *Y_train.shape[1:]
        )

        # Training epoch (single jitted scan)
        rng, epoch_dropout_rng = jax.random.split(rng)
        state, avg_train_loss = train_epoch(
            state, X_batches, Y_batches, epoch_dropout_rng
        )
        train_losses.append(float(avg_train_loss))

        # Validation
        val_batch = {"X": X_val_jax, "Y": Y_val_jax}
        val_loss = float(eval_step(state, val_batch))
        val_losses.append(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = state

        # Print progress
        if epoch % 20 == 0 or epoch == n_epochs - 1:
            print(
                f"Epoch {epoch:3d} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Best Val: {best_val_loss:.4f}"
            )

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best validation loss: {best_val_loss:.4f}")

    # ========================================================================
    # 5. Save Everything
    # ========================================================================
    print("\n" + "=" * 70)
    print("SAVING MODEL AND DATA")
    print("=" * 70)

    # Save model checkpoint using msgpack
    params_bytes = serialization.to_bytes(best_state.params)
    with open(save_path / "model_params.msgpack", "wb") as f:
        f.write(params_bytes)
    print(f"✓ Model checkpoint saved to {save_path / 'model_params.msgpack'}")

    # Save training data
    with open(save_path / "training_data.pkl", "wb") as f:
        pickle.dump(training_data, f)
    print(f"✓ Training data saved to {save_path / 'training_data.pkl'}")

    # Save metadata
    metadata = {
        "n_episodes": n_episodes,
        "steps_per_episode": steps_per_episode,
        "cooperation_radius": cooperation_radius,
        "tau": tau,
        "sequence_length": sequence_length,
        "n_epochs": n_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "seed": seed,
        "n_params": n_params,
        "best_val_loss": best_val_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "input_dim": X_train.shape[-1],
        "output_dim": Y_train.shape[1],
    }

    with open(save_path / "metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)
    print(f"✓ Metadata saved to {save_path / 'metadata.pkl'}")

    # Save model architecture info
    model_info = {
        "model_class": "SingleAgentLSTMPredictor",
        "hidden_dim": 128,
        "dropout_rate": 0.1,
        "sequence_length": sequence_length,
        "input_features": {
            "ego_state": ["pos_x", "pos_y", "vel_x", "vel_y", "goal_x", "goal_y"],
            "other_agents": ["rel_pos_x", "rel_pos_y", "rel_vel_x", "rel_vel_y"] * 7,
        },
    }

    with open(save_path / "model_info.pkl", "wb") as f:
        pickle.dump(model_info, f)
    print(f"✓ Model info saved to {save_path / 'model_info.pkl'}")

    print("\n" + "=" * 70)
    print(f"All files saved to: {save_path.absolute()}")
    print("=" * 70)

    return best_state, metadata


def load_predictor(
    save_dir: str = "navigation_predictor", input_dim: int = None
) -> Tuple[train_state.TrainState, Dict]:
    """
    Load trained predictor and metadata. If metadata.pkl is missing, falls
    back to defaults (input_dim=34) and still restores weights.

    Returns:
        state: Trained model state
        metadata: Training metadata dict (may be minimal if file missing)
    """
    save_path = Path(save_dir)

    metadata_path = save_path / "metadata.pkl"
    metadata = {}

    sequence_length = None
    if metadata_path.exists():
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        input_dim = metadata.get("input_dim", input_dim)
        sequence_length = metadata.get("sequence_length", None)
    else:
        print(
            f"! metadata.pkl not found in {save_path}. Using defaults (input_dim=34)."
        )
        if input_dim is None:
            input_dim = 34
        if sequence_length is None:
            sequence_length = 1

    # Recreate model state
    rng = jax.random.PRNGKey(0)
    state = create_train_state(
        rng, input_dim=input_dim, sequence_length=sequence_length or 1
    )

    # Load checkpoint from msgpack
    with open(save_path / "model_params.msgpack", "rb") as f:
        params_bytes = f.read()
    params = serialization.from_bytes(state.params, params_bytes)
    state = state.replace(params=params)

    # Augment minimal metadata with parameter count if available
    if state and state.params:
        n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
        metadata.setdefault("n_params", n_params)

    print(f"✓ Loaded model from {save_path}")
    if "best_val_loss" in metadata:
        print(f"  - Best val loss: {metadata['best_val_loss']:.4f}")
    print(f"  - Parameters: {metadata.get('n_params', 'unknown')}")

    return state, metadata


def load_training_data(save_dir: str = "navigation_predictor") -> Dict[str, np.ndarray]:
    """Load saved training data"""
    save_path = Path(save_dir)

    if not (save_path / "training_data.pkl").is_file():
        raise FileNotFoundError(
            f"Missing {save_path / 'training_data.pkl'}. From the repository root run "
            "python notebooks/case-studies/social_navigation/train_predictor.py "
            f"--prepare-data-only --checkpoint-dir {save_path}"
        )
    with open(save_path / "training_data.pkl", "rb") as f:
        training_data = pickle.load(f)

    print(f"✓ Loaded training data from {save_path}")
    print(f"  - Total samples: {len(training_data['X_train'])}")
    print(f"  - Train samples: {len(training_data['X_train_split'])}")
    print(f"  - Val samples: {len(training_data['X_val'])}")

    return training_data


def predict_agent_position(
    state: train_state.TrainState, features: np.ndarray
) -> np.ndarray:
    """
    Predict agent position using trained model

    Args:
        state: Trained model state
        features: Input features (batch, seq_len, 34), (seq_len, 34), or (34,)

    Returns:
        predictions: Predicted positions (batch, 2) or (2,)
    """
    # Normalize input shape to (batch, seq_len, 34)
    single_sample = features.ndim in (1, 2)
    if features.ndim == 1:
        features = features[None, None, :]
    elif features.ndim == 2:
        features = features[None, :, :]

    # Convert to JAX array
    features_jax = jnp.array(features)

    # Predict
    predictions = state.apply_fn(state.params, features_jax, training=False)

    # Convert back to numpy
    predictions_np = np.array(predictions)

    if single_sample:
        predictions_np = predictions_np[0]

    return predictions_np
