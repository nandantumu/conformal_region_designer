import numpy as np

DT = 0.1  # integration step


class MultirotorEnvironment:
    """
    Multirotor environment with *correct* process noise.

    - noisy=False → deterministic nominal dynamics (training)
    - noisy=True  → process noise injected into accelerations only (calibration)

    State vector (12D):
        [x, x_dot, y, y_dot, z, z_dot,
         psi, psi_dot, theta, theta_dot, delta, delta_dot]
    """

    def __init__(self, initial_state, noisy=False):
        self.state = np.array(initial_state, dtype=float)
        self.noisy = noisy
        self.t = 0

        # --- Noise magnitudes ---
        # Translational acceleration noise (m/s^2)
        self.trans_noise_std = 0.05

        # Angular acceleration noise (rad/s^2)
        self.rot_noise_std = 0.005

    # ---------------------------------------------------------
    # Reset state
    # ---------------------------------------------------------
    def reset(self, init_state):
        self.state = np.array(init_state, dtype=float)
        self.t = 0
        return self.state

    # ---------------------------------------------------------
    # Sample process noise (acts on accelerations only)
    # ---------------------------------------------------------
    def _sample_process_noise(self):
        """
        Time-varying Gaussian process noise.
        Produces distribution shift between nominal and real world.
        """

        if not self.noisy:
            return np.zeros(3), np.zeros(3)

        # Drift and variance increasing with time t
        drift = 0.000025 * self.t
        std = 0.0001 + 0.000025 * self.t

        # Translational noise (x,y,z accelerations)
        noise_trans = np.random.normal(drift, std, size=3)

        # Rotational noise (psi, theta, delta accelerations)
        noise_rot = np.random.normal(drift, std, size=3)

        return noise_trans, noise_rot

    # ---------------------------------------------------------
    # Step dynamics
    # ---------------------------------------------------------
    def step(self, control):
        """
        Applies one step of multirotor dynamics with Euler integration.
        Process noise affects accelerations only.
        """

        # unpack state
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
        ) = self.state
        u1, u2, u3, u4 = control

        # --- Get process noise ---
        noise_trans, noise_rot = self._sample_process_noise()

        # ---------------------------------------------------------
        # Translational dynamics  (placeholder model)
        # ---------------------------------------------------------
        x_ddot = u1 * np.sin(theta) + noise_trans[0]
        y_ddot = u1 * np.sin(delta) + noise_trans[1]
        z_ddot = (u1 - 9.81) + noise_trans[2]

        # ---------------------------------------------------------
        # Rotational dynamics
        # ---------------------------------------------------------
        psi_ddot = u4 + noise_rot[0]
        theta_ddot = u2 + noise_rot[1]
        delta_ddot = u3 + noise_rot[2]

        # ---------------------------------------------------------
        # Euler integration
        # ---------------------------------------------------------
        x_new = x + DT * x_dot
        x_dot_new = x_dot + DT * x_ddot

        y_new = y + DT * y_dot
        y_dot_new = y_dot + DT * y_ddot

        z_new = z + DT * z_dot
        z_dot_new = z_dot + DT * z_ddot

        psi_new = psi + DT * psi_dot
        psi_dot_new = psi_dot + DT * psi_ddot

        theta_new = theta + DT * theta_dot
        theta_dot_new = theta_dot + DT * theta_ddot

        delta_new = delta + DT * delta_dot
        delta_dot_new = delta_dot + DT * delta_ddot

        # updated state
        next_state = np.array(
            [
                x_new,
                x_dot_new,
                y_new,
                y_dot_new,
                z_new,
                z_dot_new,
                psi_new,
                psi_dot_new,
                theta_new,
                theta_dot_new,
                delta_new,
                delta_dot_new,
            ],
            dtype=float,
        )

        self.state = next_state
        self.t += 1
        return self.state
