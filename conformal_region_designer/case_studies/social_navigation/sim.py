import copy
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class AgentState:
    position: np.ndarray  # (2,)
    velocity: np.ndarray  # (2,) actual velocity v
    goal: np.ndarray  # (2,)
    preferred_velocity: np.ndarray  # (2,) preferred velocity w


class SocialForceAgent:
    """Based on Helbing & Molnar 1995"""

    def __init__(
        self,
        initial_pos: np.ndarray,
        goal: np.ndarray,
        desired_speed: float = 1.34,
        max_speed: float | None = None,
        cooperation_radius: float = 2.0,
        relaxation_time: float = 0.5,
        repulsion_strength: float = 5.0,
        repulsion_range: float | None = None,
        anticipation_time: float = 2.0,
        anisotropy_lambda: float = 0.5,
        anisotropy_c: float = 0.5,
        boundary_repulsion_strength: float = 10.0,
        boundary_repulsion_range: float = 0.2,
    ):
        self.state = AgentState(
            position=initial_pos,
            velocity=np.zeros(2),
            goal=goal,
            preferred_velocity=np.zeros(2),
        )
        self.desired_speed = desired_speed
        self.max_speed = max_speed if max_speed is not None else 1.3 * desired_speed
        self.cooperation_radius = cooperation_radius

        # Social force parameters (Helbing & Molnar)
        self.tau = relaxation_time  # Relaxation time
        self.A = repulsion_strength  # Repulsion strength
        self.B = (
            cooperation_radius if repulsion_range is None else repulsion_range
        )  # Repulsion range
        self.anticipation_time = anticipation_time
        self.anisotropy_lambda = anisotropy_lambda
        self.anisotropy_c = anisotropy_c
        self.boundary_strength = boundary_repulsion_strength
        self.boundary_range = boundary_repulsion_range

    def compute_desired_velocity(self) -> np.ndarray:
        """Goal attraction"""
        direction = self.state.goal - self.state.position
        dist = np.linalg.norm(direction)
        if dist < 0.1:
            return np.zeros(2)
        return (direction / dist) * self.desired_speed

    def _anisotropic_weight(
        self, desired_dir: np.ndarray, force_dir: np.ndarray
    ) -> float:
        if np.linalg.norm(force_dir) < 1e-8 or np.linalg.norm(desired_dir) < 1e-8:
            return 1.0
        cos_phi = np.dot(desired_dir, force_dir) / (
            np.linalg.norm(desired_dir) * np.linalg.norm(force_dir)
        )
        if cos_phi >= 0:
            return (
                self.anisotropy_lambda
                + (1 - self.anisotropy_lambda) * (1 + cos_phi) / 2
            )
        return self.anisotropy_c

    def compute_social_force(
        self, other_agents: List["SocialForceAgent"]
    ) -> np.ndarray:
        """Repulsion from other agents (elliptical interaction)."""
        force = np.zeros(2)
        desired_dir = self.compute_desired_velocity()

        for other in other_agents:
            if other is self:
                continue

            diff = self.state.position - other.state.position
            dist = np.linalg.norm(diff)

            # Only consider agents within cooperation radius
            if dist < self.cooperation_radius and dist > 0.01:
                # Elliptical distance metric (approximate scalar anticipation)
                s_ab = np.linalg.norm(other.state.velocity) * self.anticipation_time
                b = np.sqrt((dist**2 + (dist - s_ab) ** 2) / 2.0)
                if b < 1e-6:
                    continue

                direction = diff / dist
                magnitude = (
                    (self.A / self.B)
                    * np.exp(-b / self.B)
                    * ((2.0 * dist - s_ab) / (2.0 * b))
                )
                f_vec = magnitude * direction
                weight = self._anisotropic_weight(desired_dir, f_vec)
                force += weight * f_vec

        return force

    def compute_boundary_force(self, bounds: Tuple[float, float]) -> np.ndarray:
        """Repulsion from workspace boundaries."""
        lower, upper = bounds
        x, y = self.state.position
        desired_dir = self.compute_desired_velocity()
        force = np.zeros(2)

        distances = [
            (x - lower, np.array([1.0, 0.0])),  # left wall
            (upper - x, np.array([-1.0, 0.0])),  # right wall
            (y - lower, np.array([0.0, 1.0])),  # bottom wall
            (upper - y, np.array([0.0, -1.0])),  # top wall
        ]

        for dist, normal in distances:
            if dist <= 0:
                continue
            magnitude = (self.boundary_strength / self.boundary_range) * np.exp(
                -dist / self.boundary_range
            )
            f_vec = magnitude * normal
            weight = self._anisotropic_weight(desired_dir, f_vec)
            force += weight * f_vec

        return force

    def update(
        self,
        other_agents: List["SocialForceAgent"],
        dt: float = 0.1,
        noise: np.ndarray | None = None,
        bounds: Tuple[float, float] | None = None,
    ):
        """Social force model dynamics"""
        # Desired velocity (goal attraction)
        v_desired = self.compute_desired_velocity()

        # Social repulsion
        f_social = self.compute_social_force(other_agents)
        f_boundary = (
            self.compute_boundary_force(bounds) if bounds is not None else np.zeros(2)
        )

        # Acceleration: relaxation toward desired + social forces
        total_force = (v_desired - self.state.velocity) / self.tau
        total_force += f_social + f_boundary
        if noise is not None:
            total_force = total_force + noise

        # Update preferred velocity and clip to max speed
        self.state.preferred_velocity += total_force * dt
        speed = np.linalg.norm(self.state.preferred_velocity)
        if speed > self.max_speed:
            self.state.velocity = self.state.preferred_velocity / speed * self.max_speed
        else:
            self.state.velocity = self.state.preferred_velocity

        self.state.position += self.state.velocity * dt


class NavigationSimulator:
    """Multi-agent navigation in bounded space"""

    def __init__(
        self,
        n_agents: int = 8,
        workspace_size: float = 50.0,
        cooperation_radius: float = 2.0,
        dynamics_noise_std: float = 0.0,
        desired_speed_mean: float = 1.34,
        desired_speed_std: float = 0.26,
        seed: int = 42,
    ):
        self.workspace_size = workspace_size
        self.bounds = (-workspace_size / 2, workspace_size / 2)
        self.rng = np.random.default_rng(seed)
        self.dynamics_noise_std = dynamics_noise_std
        self.desired_speed_mean = desired_speed_mean
        self.desired_speed_std = desired_speed_std

        # Initialize agents with random start/goal
        self.agents = []
        for _ in range(n_agents):
            start = self.rng.uniform(*self.bounds, size=2)
            # Goal on opposite side
            goal = -start + self.rng.uniform(-2, 2, size=2)
            goal = np.clip(goal, *self.bounds)

            desired_speed = max(
                0.1, self.rng.normal(self.desired_speed_mean, self.desired_speed_std)
            )
            agent = SocialForceAgent(
                start,
                goal,
                desired_speed=desired_speed,
                cooperation_radius=cooperation_radius,
            )
            self.agents.append(agent)

    def step(self, dt: float = 0.1):
        """Update all agents"""
        for agent in self.agents:
            if self.dynamics_noise_std > 0.0:
                noise = self.rng.normal(scale=self.dynamics_noise_std, size=2)
            else:
                noise = None
            agent.update(self.agents, dt, noise=noise, bounds=self.bounds)

        # Respawn agents that reached goal
        for agent in self.agents:
            if np.linalg.norm(agent.state.position - agent.state.goal) < 0.5:
                # New random goal
                agent.state.goal = self.rng.uniform(*self.bounds, size=2)

    def get_observation(self) -> np.ndarray:
        """State for all agents: [pos, vel, goal] × n_agents"""
        obs = []
        for agent in self.agents:
            obs.extend(
                [
                    agent.state.position[0],
                    agent.state.position[1],
                    agent.state.velocity[0],
                    agent.state.velocity[1],
                    agent.state.goal[0],
                    agent.state.goal[1],
                ]
            )
        return np.array(obs)

    def get_positions(self) -> np.ndarray:
        """Just positions for prediction task"""
        return np.array([agent.state.position for agent in self.agents])


def collect_training_data(
    n_episodes: int = 200,
    steps_per_episode: int = 200,
    cooperation_radius: float = 2.0,
    tau: int = 5,  # Prediction horizon
    sequence_length: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collect training data with LOCAL cooperation (small radius)

    PREDICTION TASK: Predict Agent 0's position tau steps ahead

    Returns: (X_train, Y_train)
    - X: features for agent 0 + nearby agents
    - Y: agent 0's position after tau steps
    """
    if sequence_length < 1:
        raise ValueError("sequence_length must be >= 1")

    X_train: List[np.ndarray] = []
    Y_train: List[np.ndarray] = []

    for ep in range(n_episodes):
        sim = NavigationSimulator(
            n_agents=8, cooperation_radius=cooperation_radius, seed=ep
        )
        history: List[np.ndarray] = []

        for t in range(steps_per_episode):
            # Feature extraction for Agent 0
            X = extract_features_for_agent_0(sim)
            history.append(X)

            # Simulate tau steps forward
            sim_copy = copy.deepcopy(sim)
            for _ in range(tau):
                sim_copy.step()

            # Future position of Agent 0 only
            Y = sim_copy.agents[0].state.position

            if sequence_length == 1:
                X_train.append(X)
                Y_train.append(Y)
            elif len(history) >= sequence_length:
                X_seq = np.stack(history[-sequence_length:], axis=0)
                X_train.append(X_seq)
                Y_train.append(Y)

            # Continue original simulation
            sim.step()

    return np.array(X_train), np.array(Y_train)


def extract_features_for_agent_0(sim: NavigationSimulator) -> np.ndarray:
    """
    Extract features relevant for predicting Agent 0

    Features:
    - Agent 0: [pos_x, pos_y, vel_x, vel_y, goal_x, goal_y] (6 features)
    - Other agents (relative): [rel_pos_x, rel_pos_y, rel_vel_x, rel_vel_y] × 7 agents (28 features)

    Total: 34 features
    """
    ego = sim.agents[0]

    # Ego agent features
    features = [
        ego.state.position[0],
        ego.state.position[1],
        ego.state.velocity[0],
        ego.state.velocity[1],
        ego.state.goal[0],
        ego.state.goal[1],
    ]

    # Other agents (relative to ego)
    for other in sim.agents[1:]:
        rel_pos = other.state.position - ego.state.position
        rel_vel = other.state.velocity - ego.state.velocity
        features.extend([rel_pos[0], rel_pos[1], rel_vel[0], rel_vel[1]])

    return np.array(features)
