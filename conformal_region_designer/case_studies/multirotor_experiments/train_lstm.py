# train_lstm_residual_xy.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------
# PHYSICS PRIOR FOR BASE PREDICTION
# ------------------------------------------------------------
def physics_prior(last_state, dt=0.1):
    """
    Simple constant velocity physics prior
    last_state: (12,) or (batch, 12) - full state
    Returns: (batch, 2) predicted (x, y) from physics
    """
    if last_state.ndim == 1:
        last_state = last_state[np.newaxis, :]

    # Extract positions and velocities
    # Assuming indices: 0=x, 1=vx, 2=y, 3=vy, ...
    physics_x = last_state[:, 0] + last_state[:, 1] * dt
    physics_y = last_state[:, 2] + last_state[:, 3] * dt

    return np.stack([physics_x, physics_y], axis=-1)  # (batch, 2)


# ------------------------------------------------------------
# SIMPLE LSTM FOR (x, y) RESIDUAL PREDICTION
# ------------------------------------------------------------
class ResidualLSTM(nn.Module):
    """LSTM that predicts RESIDUALS for (x, y) positions"""

    def __init__(self, input_dim=12, hidden_dim=128):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        # Output: (x_residual, y_residual)
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        """
        x: (batch, 50, 12) - history of full 12D states
        Returns: (batch, 2) - predicted (x, y) RESIDUALS
        """
        out, _ = self.lstm(x)  # (batch, 50, hidden_dim)
        last = out[:, -1]  # (batch, hidden_dim)
        residuals = self.fc(last)  # (batch, 2) - x_residual, y_residual
        return residuals


# ------------------------------------------------------------
# TRAINING FUNCTION (PREDICTS RESIDUALS)
# ------------------------------------------------------------
def train_residual_lstm(train_X, train_Y, num_epochs=50, batch_size=64, lr=1e-3):
    """
    Train LSTM to predict RESIDUALS for (x, y) positions

    train_X: (n, 50, 12) - history of 12D states
    train_Y: (n, 1, 12) - next 12D state
    """
    model = ResidualLSTM().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    N = train_X.shape[0]

    for epoch in range(num_epochs):
        perm = np.random.permutation(N)
        epoch_loss = 0

        for k in range(0, N, batch_size):
            idx = perm[k : k + batch_size]

            # Get batch
            xb = torch.tensor(train_X[idx], dtype=torch.float32, device=DEVICE)
            yb = torch.tensor(
                train_Y[idx][:, 0, :], dtype=torch.float32, device=DEVICE
            )  # (batch, 12)

            # Get last state from history for physics prediction
            last_states = xb[:, -1, :]  # (batch, 12)

            # Physics prediction (constant velocity)
            dt = 0.1
            physics_x = last_states[:, 0] + last_states[:, 1] * dt
            physics_y = last_states[:, 2] + last_states[:, 3] * dt
            physics_pred = torch.stack([physics_x, physics_y], dim=1)  # (batch, 2)

            # True next (x, y)
            true_x = yb[:, 0]  # x position
            true_y = yb[:, 2]  # y position
            true_xy = torch.stack([true_x, true_y], dim=1)  # (batch, 2)

            # TRUE RESIDUAL: true - physics
            true_residual = true_xy - physics_pred  # (batch, 2)

            # Model predicts the RESIDUAL
            pred_residual = model(xb)  # (batch, 2) - predicted residuals

            # Loss: how well we predict the residual
            loss = loss_fn(pred_residual, true_residual)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if epoch % 5 == 0:
            avg_loss = epoch_loss / (N / batch_size)
            print(f"Epoch {epoch} | Loss = {avg_loss:.6f}")

    return model


# ------------------------------------------------------------
# PREDICTION FUNCTION (RETURNS FINAL x, y)
# ------------------------------------------------------------
def predict_final_xy(model, history, dt=0.1, denormalize=True):
    """
    Predict final (x, y) using physics + learned residual

    Args:
        model: trained ResidualLSTM
        history: (50, 12) or (batch, 50, 12)
        dt: timestep for physics prior
        denormalize: if True, apply inverse normalization

    Returns:
        dict with keys:
            'physics_xy': (batch, 2) physics prediction
            'residual_xy': (batch, 2) learned residual
            'final_xy': (batch, 2) physics + residual
    """
    # Ensure correct shape
    if history.ndim == 2:
        history = history[np.newaxis, ...]  # (1, 50, 12)

    model.eval()
    with torch.no_grad():
        x_tensor = torch.FloatTensor(history).to(DEVICE)

        # Get last state for physics prediction
        last_state = x_tensor[:, -1, :]  # (batch, 12)

        # Physics prediction (constant velocity)
        physics_x = last_state[:, 0] + last_state[:, 1] * dt
        physics_y = last_state[:, 2] + last_state[:, 3] * dt
        physics_xy = torch.stack([physics_x, physics_y], dim=1)  # (batch, 2)

        # Model predicts RESIDUAL
        residual_xy = model(x_tensor)  # (batch, 2)

        # Final prediction: physics + residual
        final_xy = physics_xy + residual_xy  # (batch, 2)

        # Convert to numpy
        physics_xy = physics_xy.cpu().numpy()
        residual_xy = residual_xy.cpu().numpy()
        final_xy = final_xy.cpu().numpy()

        return {
            "physics_xy": physics_xy,
            "residual_xy": residual_xy,
            "final_xy": final_xy,
        }


# ------------------------------------------------------------
# MAIN SCRIPT
# ------------------------------------------------------------
if __name__ == "__main__":
    from conformal_region_designer.case_studies.multirotor_experiments.data_generation import (
        generate_train_dataset,
        PREFIX_SIZE,
        SUFFIX_SIZE,
    )

    print("Generating training data...")
    X, Y = generate_train_dataset(num_rollouts=20000, noise=False)
    print(f"Data shapes: X{X.shape}, Y{Y.shape}")

    # Normalize (same as before)
    mean = X.mean(axis=(0, 1), keepdims=True)
    std = X.std(axis=(0, 1), keepdims=True) + 1e-6

    Xn = (X - mean) / std
    Yn = (Y - mean) / std

    # Train model to predict RESIDUALS
    print("\nTraining Residual LSTM...")
    model = train_residual_lstm(Xn, Yn, num_epochs=50)

    # Save model
    save_path = "./trained_models/lstm_residual_xy_predictor.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "mean": mean,
            "std": std,
            "prefix_len": PREFIX_SIZE,
            "suffix_len": SUFFIX_SIZE,
            "predicts_residuals": True,  # Important flag!
            "output_dim": 2,  # x_residual, y_residual
        },
        save_path,
    )

    print(f"Saved to: {save_path}")

    # Quick test
    test_history = Xn[0:1]
    predictions = predict_final_xy(model, test_history)

    print("\nTest prediction:")
    print(f"Physics (x, y): {predictions['physics_xy'][0]}")
    print(f"Residual (x, y): {predictions['residual_xy'][0]}")
    print(f"Final (x, y): {predictions['final_xy'][0]}")

    # True value (denormalized for comparison)
    true_xy = Yn[0, 0, [0, 2]]
    print(f"True next (x, y): {true_xy}")
    print(f"Error: {predictions['final_xy'][0] - true_xy}")
