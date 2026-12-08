import copy
import numpy as np

from .predictors import predict_agent_position
from .sim import NavigationSimulator, extract_features_for_agent_0


def generate_conformal_dataset(predictor_state, n_steps: int = 6000, tau: int = 5):
    """
    Generate online dataset with INCREASING cooperation radius

    At each timestep:
    - Observe Agent 0 + other agents
    - Predict Agent 0's position tau steps ahead (using FIXED predictor)
    - Simulate tau steps with CHANGING cooperation radius
    - Record residual = true position - predicted position

    Returns: dataset dict with X, Y_pred, Y_true for Agent 0
    """

    def cooperation_schedule(t):
        """Gradually increase cooperation radius"""
        if t < 2000:
            return 2.0  # Same as training (LOCAL)
        elif t < 4000:
            return 2.0 + 3.0 * (t - 2000) / 2000  # Transition: 2.0 → 5.0
        else:
            return 5.0  # GLOBAL cooperation

    # Initialize simulator
    sim = NavigationSimulator(n_agents=8, cooperation_radius=2.0, seed=999)

    dataset = {
        "X": [],  # Input features for Agent 0
        "Y_pred": [],  # Predictor outputs (Agent 0 position prediction)
        "Y_true": [],  # Ground truth (Agent 0 actual position)
        "residual": [],  # Y_true - Y_pred
        "cooperation": [],  # For analysis
        "timestep": [],  # For plotting
    }

    for t in range(n_steps):
        # Update cooperation radius for ALL agents
        current_radius = cooperation_schedule(t)
        for agent in sim.agents:
            agent.cooperation_radius = current_radius

        # Extract features for Agent 0
        X_t = extract_features_for_agent_0(sim)

        # Prediction (FIXED predictor trained on radius=2.0)
        Y_pred = predict_agent_position(predictor_state, X_t)

        # Simulate tau steps to get ground truth for Agent 0
        sim_copy = copy.deepcopy(sim)
        for _ in range(tau):
            sim_copy.step()
        Y_true = sim_copy.agents[0].state.position

        # Compute residual
        residual = Y_true - Y_pred

        # Store
        dataset["X"].append(X_t)
        dataset["Y_pred"].append(Y_pred)
        dataset["Y_true"].append(Y_true)
        dataset["residual"].append(residual)
        dataset["cooperation"].append(current_radius)
        dataset["timestep"].append(t)

        # Continue simulation
        sim.step()

        if t % 1000 == 0:
            print(
                f"t={t}, radius={current_radius:.2f}, "
                f"residual_norm={np.linalg.norm(residual):.3f}"
            )

    # Convert to numpy
    for key in ["X", "Y_pred", "Y_true", "residual"]:
        dataset[key] = np.array(dataset[key])

    return dataset
