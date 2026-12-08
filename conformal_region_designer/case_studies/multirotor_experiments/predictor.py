# predictor.py
import torch
import torch.nn as nn
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ResidualLSTM(nn.Module):
    def __init__(self, input_dim=12, hidden_dim=128, output_dim=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        # CHANGE: Use "fc" instead of "head" to match training
        self.fc = nn.Linear(hidden_dim, output_dim)  # CHANGED: head → fc

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])  # CHANGED: head → fc


class TrajectoryPredictor:
    def __init__(self, dt, params_file):
        self.dt = dt
        self.load(params_file)

    def load(self, params_file):
        ckpt = torch.load(params_file, map_location=DEVICE, weights_only=False)

        # CHANGED: Create ResidualLSTM with output_dim=2
        self.model = ResidualLSTM(output_dim=2).to(DEVICE)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.mean = torch.tensor(ckpt["mean"], dtype=torch.float32, device=DEVICE)
        self.std = torch.tensor(ckpt["std"], dtype=torch.float32, device=DEVICE)

        self.prefix_len = int(ckpt["prefix_len"])
        self.suffix_len = int(ckpt["suffix_len"])

    def predict_trajectory(self, states_np):
        """
        states_np: (prefix_len, 12)
        returns: (suffix_len, 2)  (suffix_len = 1, only x, y positions)
        """
        x = torch.tensor(states_np, dtype=torch.float32, device=DEVICE)
        x = (x - self.mean.squeeze()) / self.std.squeeze()
        x = x.unsqueeze(0)  # (1, prefix_len, 12)

        with torch.no_grad():
            # Model predicts RESIDUALS (x_residual, y_residual)
            residuals = self.model(x)[0]  # (2,)

            # Get last state for physics prediction (denormalized)
            last_state = x[0, -1] * self.std.squeeze() + self.mean.squeeze()

            # Physics prediction: constant velocity
            physics_x = last_state[0] + last_state[1] * self.dt
            physics_y = last_state[2] + last_state[3] * self.dt

            # Final prediction: physics + residual
            final_x = physics_x + residuals[0]
            final_y = physics_y + residuals[1]

        # Return as (1, 2) - only x, y positions
        return np.array([[final_x.item(), final_y.item()]])

    def predict_batched_trajectories(self, batch_np):
        """
        batch_np: (batch, prefix_len, 12)
        returns: (batch, suffix_len, 2)  (only x, y positions)
        """
        X = torch.tensor(batch_np, dtype=torch.float32, device=DEVICE)
        X_norm = (X - self.mean) / self.std

        with torch.no_grad():
            # Model predicts residuals (batch, 2)
            residuals = self.model(X_norm)  # (batch, 2)

            # Get last states (denormalized)
            last_states = X[:, -1, :]  # (batch, 12)

            # Physics predictions
            physics_x = last_states[:, 0] + last_states[:, 1] * self.dt
            physics_y = last_states[:, 2] + last_states[:, 3] * self.dt

            # Final predictions: physics + residuals
            final_x = physics_x + residuals[:, 0]
            final_y = physics_y + residuals[:, 1]

            # Stack into (batch, 2)
            predictions = torch.stack([final_x, final_y], dim=1)  # (batch, 2)

        # Return as (batch, 1, 2) to maintain similar shape
        return predictions.cpu().numpy().reshape(len(batch_np), 1, -1)
