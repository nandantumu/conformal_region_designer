# data_generation.py
import random
import numpy as np

from .multirotor_env_degrade import MultirotorEnvironmentDegradation
from functools import partial
import jax
import jax.numpy as jnp

# ------------------------------------------------------------
# Constants
# ------------------------------------------------------------

DT = 0.1
PREFIX_SIZE = 50
SUFFIX_SIZE = 1  # one-step prediction
SEED = 42

STATE_DIM = 12

# Control limits
U1 = 9.81
MAX_TORQUE = 0.1

# Placeholder controls (only used for length specification)
HOVER = np.array([U1, 0.0, 0.0, 0.0])
FORWARD = np.array([U1, 0.0, 0.05, 0.0])
ROLL_LEFT = np.array([U1, 0.05, 0.0, 0.0])
ROLL_RIGHT = np.array([U1, -0.05, 0.0, 0.0])
YAW_CW = np.array([U1, 0.0, 0.0, 0.05])
YAW_CCW = np.array([U1, 0.0, 0.0, -0.05])

STD_DEVS = [0.05, 0.01, 0.01, 0.01]


class ActionPolicy:
    """
    MPPI-based action policy using MultirotorEnvironmentDegradation.step()
    as the ONLY dynamics model.
    """

    def __init__(self, controls, std_dev):
        self.controls = controls
        self.std_dev = std_dev

        # MPPI parameters
        self.H = 35
        self.N = 30
        self.lambda_ = 400.0
        self.noise_std = 0.06

        self.max_torque = MAX_TORQUE
        self.U1 = U1

        # Figure-8 parameters
        self.A = 3.0
        self.omega = 0.25
        self.z_goal = 2.0

        # Altitude PD
        self.Kp_z = 5.0
        self.Kd_z = 2.5

        # Cost weights
        self.W_POS = 35.0
        self.W_VEL = 6.0
        self.W_ANG = 1.0
        self.W_U = 0.1

        # Nominal control sequence (H × 2)
        self.U_nom = np.zeros((self.H, 2))

        # Time tracking (since env might not have it)
        self.current_time = 0.0

    def reset(self):
        """Reset for new rollout"""
        self.U_nom = np.zeros((self.H, 2))
        self.current_time = 0.0

    # --------------------------------------------------
    # Figure-8 reference
    # --------------------------------------------------
    def figure8_reference(self, t):
        xr = self.A * np.sin(self.omega * t)
        yr = self.A * np.sin(2.0 * self.omega * t)
        vxr = self.A * self.omega * np.cos(self.omega * t)
        vyr = 2.0 * self.A * self.omega * np.cos(2.0 * self.omega * t)
        return xr, yr, vxr, vyr


@partial(jax.jit, static_argnames=("horizon",))
def _compute_reference_jit(current_time, horizon, dt, A, omega):
    t = current_time + dt * jnp.arange(horizon)
    xr = A * jnp.sin(omega * t)
    yr = A * jnp.sin(2.0 * omega * t)
    vxr = A * omega * jnp.cos(omega * t)
    vyr = 2.0 * A * omega * jnp.cos(2.0 * omega * t)
    return xr, yr, vxr, vyr


@partial(jax.jit, static_argnames=("horizon", "num_rollouts"))
def _compute_mppi_control_jit(
    state,
    motor_health,
    ref_x,
    ref_y,
    ref_vx,
    ref_vy,
    u_nom,
    rng_key,
    horizon,
    num_rollouts,
    lambda_,
    noise_std,
    max_torque,
    u1_hover,
    kp_z,
    kd_z,
    z_goal,
    w_pos,
    w_vel,
    w_ang,
    w_u,
    dt,
    noisy,
    alpha,
    sigma,
):
    state = jnp.asarray(state, dtype=jnp.float32)
    motor_health = jnp.asarray(motor_health, dtype=jnp.float32)
    ref_x = jnp.asarray(ref_x, dtype=jnp.float32)
    ref_y = jnp.asarray(ref_y, dtype=jnp.float32)
    ref_vx = jnp.asarray(ref_vx, dtype=jnp.float32)
    ref_vy = jnp.asarray(ref_vy, dtype=jnp.float32)
    u_nom = jnp.asarray(u_nom, dtype=jnp.float32)

    rng_key, u_key, w_key = jax.random.split(rng_key, 3)
    noisy_mask = jnp.asarray(noisy, dtype=jnp.float32)

    # Sample control noise
    U = u_nom[None, :, :] + noise_std * jax.random.normal(
        u_key, (num_rollouts, horizon, 2)
    )

    dw = jax.random.normal(w_key, (num_rollouts, horizon, 4)) * jnp.sqrt(dt)

    def rollout_step(carry, inputs):
        state_roll, motor_health_roll, cost = carry
        u2_in, u3_in, rx, ry, rvx, rvy, dw_k = inputs

        u2 = jnp.clip(u2_in, -max_torque, max_torque)
        u3 = jnp.clip(u3_in, -max_torque, max_torque)

        u1 = u1_hover + kp_z * (z_goal - state_roll[4]) + kd_z * (-state_roll[5])

        d_gamma = noisy_mask * ((-alpha * dt) + sigma * dw_k)
        motor_health_roll = jnp.clip(motor_health_roll + d_gamma, 0.0, 1.0)

        u_eff = jnp.array([u1, u2, u3, 0.0]) * motor_health_roll
        u1_eff, u2_eff, u3_eff, u4_eff = u_eff

        (
            x,
            x_dot,
            y,
            y_dot,
            z,
            z_dot,
            psi,
            psi_dot,
            theta,
            theta_dot,
            delta,
            delta_dot,
        ) = state_roll

        # Translational dynamics
        x_ddot = 9.81 * theta
        y_ddot = -9.81 * delta
        z_ddot = u1_eff - 9.81

        # Rotational dynamics
        psi_ddot = u4_eff
        theta_ddot = u2_eff
        delta_ddot = u3_eff

        # Euler integration
        x_dot = x_dot + dt * x_ddot
        y_dot = y_dot + dt * y_ddot
        z_dot = z_dot + dt * z_ddot
        psi_dot = psi_dot + dt * psi_ddot
        theta_dot = theta_dot + dt * theta_ddot
        delta_dot = delta_dot + dt * delta_ddot

        x = x + dt * x_dot
        y = y + dt * y_dot
        z = z + dt * z_dot
        psi = psi + dt * psi_dot
        theta = theta + dt * theta_dot
        delta = delta + dt * delta_dot

        state_roll = jnp.array(
            [
                x,
                x_dot,
                y,
                y_dot,
                z,
                z_dot,
                psi,
                psi_dot,
                theta,
                theta_dot,
                delta,
                delta_dot,
            ],
            dtype=jnp.float32,
        )

        cost = cost + (
            w_pos * ((state_roll[0] - rx) ** 2 + (state_roll[2] - ry) ** 2)
            + w_vel * ((state_roll[1] - rvx) ** 2 + (state_roll[3] - rvy) ** 2)
            + w_ang * (state_roll[8] ** 2 + state_roll[10] ** 2)
            + w_u * (u2**2 + u3**2)
        )

        return (state_roll, motor_health_roll, cost), u1

    def rollout_cost(u_seq, dw_seq):
        carry = (state, motor_health, jnp.array(0.0, dtype=jnp.float32))
        inputs = (u_seq[:, 0], u_seq[:, 1], ref_x, ref_y, ref_vx, ref_vy, dw_seq)
        (_, _, cost), u1_hist = jax.lax.scan(rollout_step, carry, inputs)
        return cost, u1_hist[-1]

    costs, u1_last = jax.vmap(rollout_cost)(U, dw)

    # MPPI weighting
    beta = jnp.min(costs)
    weights = jnp.exp(-(costs - beta) / lambda_)
    weights = weights / jnp.sum(weights)

    # Update nominal sequence
    u_nom = jnp.sum(weights[:, None, None] * U, axis=0)

    # Extract first control
    u2, u3 = jnp.clip(u_nom[0], -max_torque, max_torque)

    # Shift nominal sequence for next step (CRITICAL!)
    u_nom = u_nom.at[:-1].set(u_nom[1:])
    u_nom = u_nom.at[-1].set(0.0)

    u = jnp.array([u1_last[-1], u2, u3, 0.0], dtype=jnp.float32)
    return u, u_nom, rng_key


@jax.jit
def _env_step_jit(state, motor_health, control, rng_key, dt, noisy, alpha, sigma):
    rng_key, w_key = jax.random.split(rng_key)
    noisy_mask = jnp.asarray(noisy, dtype=jnp.float32)
    dw = jax.random.normal(w_key, (4,)) * jnp.sqrt(dt)
    d_gamma = noisy_mask * ((-alpha * dt) + sigma * dw)
    motor_health = jnp.clip(motor_health + d_gamma, 0.70, 1.0)

    u_eff = control * motor_health
    u1_eff, u2_eff, u3_eff, u4_eff = u_eff

    (
        x,
        x_dot,
        y,
        y_dot,
        z,
        z_dot,
        psi,
        psi_dot,
        theta,
        theta_dot,
        delta,
        delta_dot,
    ) = state

    # Translational dynamics
    x_ddot = 9.81 * theta
    y_ddot = -9.81 * delta
    z_ddot = u1_eff - 9.81

    # Rotational dynamics
    psi_ddot = u4_eff
    theta_ddot = u2_eff
    delta_ddot = u3_eff

    # Euler integration
    x_dot = x_dot + dt * x_ddot
    y_dot = y_dot + dt * y_ddot
    z_dot = z_dot + dt * z_ddot
    psi_dot = psi_dot + dt * psi_ddot
    theta_dot = theta_dot + dt * theta_ddot
    delta_dot = delta_dot + dt * delta_ddot

    x = x + dt * x_dot
    y = y + dt * y_dot
    z = z + dt * z_dot
    psi = psi + dt * psi_dot
    theta = theta + dt * theta_dot
    delta = delta + dt * delta_dot
    psi = (psi + jnp.pi) % (2 * jnp.pi) - jnp.pi
    theta = jnp.clip(theta, -0.3, 0.3)
    delta = jnp.clip(delta, -0.3, 0.3)

    state = jnp.array(
        [
            x,
            x_dot,
            y,
            y_dot,
            z,
            z_dot,
            psi,
            psi_dot,
            theta,
            theta_dot,
            delta,
            delta_dot,
        ],
        dtype=jnp.float32,
    )

    return state, motor_health, rng_key


@partial(jax.jit, static_argnames=("num_steps", "horizon", "num_rollouts"))
def _rollout_jit(
    initial_state,
    initial_motor_health,
    u_nom,
    current_time,
    rng_key,
    num_steps,
    horizon,
    num_rollouts,
    lambda_,
    noise_std,
    max_torque,
    u1_hover,
    kp_z,
    kd_z,
    z_goal,
    w_pos,
    w_vel,
    w_ang,
    w_u,
    dt,
    noisy,
    alpha,
    sigma,
    ref_A,
    ref_omega,
):
    def step(carry, _):
        state, motor_health, u_nom, t, rng_key = carry

        ref_x, ref_y, ref_vx, ref_vy = _compute_reference_jit(
            t, horizon, dt, ref_A, ref_omega
        )

        rng_key, mppi_key = jax.random.split(rng_key)
        u, u_nom, mppi_key = _compute_mppi_control_jit(
            state,
            motor_health,
            ref_x,
            ref_y,
            ref_vx,
            ref_vy,
            u_nom,
            mppi_key,
            horizon,
            num_rollouts,
            lambda_,
            noise_std,
            max_torque,
            u1_hover,
            kp_z,
            kd_z,
            z_goal,
            w_pos,
            w_vel,
            w_ang,
            w_u,
            dt,
            noisy,
            alpha,
            sigma,
        )

        state, motor_health, rng_key = _env_step_jit(
            state, motor_health, u, rng_key, dt, noisy, alpha, sigma
        )
        t = t + dt
        carry = (state, motor_health, u_nom, t, rng_key)
        return carry, state

    carry = (
        jnp.asarray(initial_state, dtype=jnp.float32),
        jnp.asarray(initial_motor_health, dtype=jnp.float32),
        jnp.asarray(u_nom, dtype=jnp.float32),
        jnp.asarray(current_time, dtype=jnp.float32),
        rng_key,
    )
    (state, motor_health, u_nom, t, rng_key), trajectory = jax.lax.scan(
        step, carry, xs=None, length=num_steps
    )
    return trajectory, u_nom, t, rng_key


@partial(jax.jit, static_argnames=("num_steps", "horizon", "num_rollouts"))
def _rollout_vmap_jit(
    initial_states,
    initial_motor_healths,
    u_nom_batch,
    current_time_batch,
    rng_keys,
    num_steps,
    horizon,
    num_rollouts,
    lambda_,
    noise_std,
    max_torque,
    u1_hover,
    kp_z,
    kd_z,
    z_goal,
    w_pos,
    w_vel,
    w_ang,
    w_u,
    dt,
    noisy,
    alpha,
    sigma,
    ref_A,
    ref_omega,
):
    rollout_vmapped = jax.vmap(
        _rollout_jit,
        in_axes=(
            0,
            0,
            0,
            0,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ),
    )
    return rollout_vmapped(
        initial_states,
        initial_motor_healths,
        u_nom_batch,
        current_time_batch,
        rng_keys,
        num_steps,
        horizon,
        num_rollouts,
        lambda_,
        noise_std,
        max_torque,
        u1_hover,
        kp_z,
        kd_z,
        z_goal,
        w_pos,
        w_vel,
        w_ang,
        w_u,
        dt,
        noisy,
        alpha,
        sigma,
        ref_A,
        ref_omega,
    )


def compute_mppi_control(
    state,
    motor_health,
    ref_x,
    ref_y,
    ref_vx,
    ref_vy,
    u_nom,
    rng_key,
    horizon,
    num_rollouts,
    lambda_,
    noise_std,
    max_torque,
    u1_hover,
    kp_z,
    kd_z,
    z_goal,
    w_pos,
    w_vel,
    w_ang,
    w_u,
    dt,
    noisy,
    alpha,
    sigma,
):
    u, u_nom, rng_key = _compute_mppi_control_jit(
        state,
        motor_health,
        ref_x,
        ref_y,
        ref_vx,
        ref_vy,
        u_nom,
        rng_key,
        horizon,
        num_rollouts,
        lambda_,
        noise_std,
        max_torque,
        u1_hover,
        kp_z,
        kd_z,
        z_goal,
        w_pos,
        w_vel,
        w_ang,
        w_u,
        dt,
        noisy,
        alpha,
        sigma,
    )
    return np.array(u), np.array(u_nom), rng_key


# ------------------------------------------------------------
# Improved Initial Condition Randomization
# ------------------------------------------------------------


def random_initial_conditions():
    """
    Moderate randomization of initial state for stable but diverse trajectories.
    """

    state = np.zeros(STATE_DIM)

    # Position: moderate spread around origin
    state[0] = np.random.uniform(-1.5, 1.5)  # x
    state[2] = np.random.uniform(-1.5, 1.5)  # y
    state[4] = np.random.uniform(1.0, 3.0)  # z (safe altitude)

    # Velocities: small non-zero values
    state[1] = np.random.uniform(-0.4, 0.4)  # x_dot
    state[3] = np.random.uniform(-0.4, 0.4)  # y_dot
    state[5] = np.random.uniform(-0.3, 0.3)  # z_dot

    # Orientation: small angles
    state[6] = np.random.uniform(-0.1, 0.1)  # yaw
    state[8] = np.random.uniform(-0.1, 0.1)  # pitch
    state[10] = np.random.uniform(-0.1, 0.1)  # roll

    # Angular velocities
    state[7] = np.random.uniform(-0.2, 0.2)  # yaw_dot
    state[9] = np.random.uniform(-0.2, 0.2)  # pitch_dot
    state[11] = np.random.uniform(-0.2, 0.2)  # roll_dot

    return state


# ------------------------------------------------------------
# Dataset Generator
# ------------------------------------------------------------


def create_dataset(
    action_policy: ActionPolicy,
    initial_conditions: np.ndarray,
    num_rollouts: int,
    noise: bool,
    seed: int,
) -> np.ndarray:
    random.seed(seed)
    rng_key = jax.random.PRNGKey(seed)
    env = MultirotorEnvironmentDegradation(initial_conditions, noise)
    num_steps = len(action_policy.controls)

    init_states = np.zeros((num_rollouts, STATE_DIM))
    init_states[:, 0] = 3.0
    init_states[:, 4] = 2.0
    init_motor_health = np.ones((num_rollouts, 4), dtype=float)
    u_nom_batch = np.repeat(action_policy.U_nom[None, :, :], num_rollouts, axis=0)
    current_time_batch = np.full(num_rollouts, action_policy.current_time, dtype=float)

    keys = jax.random.split(rng_key, num_rollouts + 1)
    rng_key = keys[0]
    rollout_keys = keys[1:]

    (
        trajectory,
        u_nom_batch,
        current_time_batch,
        rng_key,
    ) = _rollout_vmap_jit(
        init_states,
        init_motor_health,
        u_nom_batch,
        current_time_batch,
        rollout_keys,
        num_steps,
        action_policy.H,
        action_policy.N,
        action_policy.lambda_,
        action_policy.noise_std,
        action_policy.max_torque,
        action_policy.U1,
        action_policy.Kp_z,
        action_policy.Kd_z,
        action_policy.z_goal,
        action_policy.W_POS,
        action_policy.W_VEL,
        action_policy.W_ANG,
        action_policy.W_U,
        DT,
        env.noisy,
        env.alpha,
        env.sigma,
        action_policy.A,
        action_policy.omega,
    )
    dataset = np.asarray(trajectory)
    action_policy.U_nom = np.array(u_nom_batch[0])
    action_policy.current_time = float(current_time_batch[0])

    return np.asarray(dataset)


# ------------------------------------------------------------
# Calibration Dataset
# ------------------------------------------------------------


def generate_calibration_dataset(num_rollouts: int, noise: bool, seed: int = 42):
    ap = ActionPolicy([HOVER] * (PREFIX_SIZE + SUFFIX_SIZE), STD_DEVS)
    dataset = create_dataset(ap, np.zeros(12), num_rollouts, noise, seed)
    return dataset[:, :PREFIX_SIZE], dataset[:, PREFIX_SIZE:]


def generate_calibration_dataset_dtaci(
    num_rollouts: int = 1,
    noise: bool = True,
    trajectory_length: int = 1050,  # Total steps per rollout
    seed: int = 42,
):
    """
    Generate test stream preserving rollout structure.

    Args:
        trajectory_length: TOTAL steps generated per rollout
        num_rollouts: Number of independent rollouts
        noise: Enable time-increasing noise
        seed: Random seed

    Returns:
        x_stream: (num_rollouts, trajectory_length-PREFIX_SIZE, PREFIX_SIZE, 12)
        y_stream: (num_rollouts, trajectory_length-PREFIX_SIZE, 12)
    """
    np.random.seed(seed)

    ap = ActionPolicy([HOVER] * trajectory_length, STD_DEVS)

    x_stream_list = []
    y_stream_list = []

    for rollout_idx in range(num_rollouts):
        dataset = create_dataset(
            ap, random_initial_conditions(), num_rollouts=1, noise=noise, seed=seed
        )

        trajectory = dataset[0]  # (trajectory_length, 12)

        # Number of usable stream points
        stream_points = trajectory_length - PREFIX_SIZE

        x_rollout = np.zeros((stream_points, PREFIX_SIZE, 12))
        y_rollout = np.zeros((stream_points, 12))

        for i in range(PREFIX_SIZE, trajectory_length):
            idx = i - PREFIX_SIZE  # Position in output array
            x_rollout[idx] = trajectory[i - PREFIX_SIZE : i]  # History
            y_rollout[idx] = trajectory[i]  # Next state

        x_stream_list.append(x_rollout)
        y_stream_list.append(y_rollout)

    # Stack rollouts
    x_stream = np.stack(x_stream_list, axis=0)  # (R, N-P, P, 12)
    y_stream = np.stack(y_stream_list, axis=0)  # (R, N-P, 12)

    return x_stream, y_stream


# ------------------------------------------------------------
# Training Dataset
# ------------------------------------------------------------


def generate_train_dataset(num_rollouts: int, noise: bool):
    ap = ActionPolicy([HOVER] * PREFIX_SIZE + [FORWARD] * SUFFIX_SIZE, STD_DEVS)
    dataset = create_dataset(ap, np.zeros(12), num_rollouts, noise)
    return dataset[:, :PREFIX_SIZE], dataset[:, PREFIX_SIZE:]
